"""Why do weather features not improve the model? Writes reports/weather_analysis.json (run after `dvc repro`).

The rainiest days are the ones chosen in reports/robustness.json.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from smarteta.config import TARGET  # noqa: E402
from smarteta.context import CONTEXT, log_ratio  # noqa: E402
from smarteta.features import load_stats, usual_minutes  # noqa: E402
from smarteta.train import CANDIDATES  # noqa: E402

splits = {s: pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("train", "val", "test")}
df = pd.concat(splits.values(), ignore_index=True)
df["slowness"] = log_ratio(df, usual_minutes(load_stats()))


def percent(log_mean: float) -> float:
    return round(float(np.expm1(log_mean) * 100), 1)


def weather_effect(plain: str, with_weather: str) -> dict:
    """Change in MAE from adding weather on the rainiest replay days; 95% range from resampling whole days."""
    pairs = json.loads((ROOT / "reports" / "robustness.json").read_text())["rainy_days_nov_dec"]["pairs"]
    replay = pd.read_parquet(CONTEXT / "replay.parquet")
    day = replay["pickup_datetime"].dt.strftime("%Y-%m-%d")
    wet = day.isin([p["wet"] for p in pairs])
    replay, day = replay[wet].reset_index(drop=True), day[wet].reset_index(drop=True)
    a, b = (np.abs(joblib.load(CANDIDATES / f"{m}.joblib").predict(replay) - replay[TARGET]) for m in (plain, with_weather))
    per_day = (b - a).groupby(day).agg(["sum", "size"]).to_numpy()
    s = per_day[np.random.default_rng(0).integers(0, len(per_day), (4000, len(per_day)))].sum(axis=1)
    return {"mae_change": round(float((b - a).mean()), 3), "range_95_by_day": np.quantile(s[:, 0] / s[:, 1], [.025, .975]).round(3).tolist()}


rain = pd.cut(df["precip_mm"].fillna(0), [-1, 0, 0.5, 2.5, 1000], labels=["dry", "light", "moderate", "heavy"])
train, hot = splits["train"], splits["train"]["temp_c"].quantile(0.95)
out = {
    "by_rain": {str(k): {"share_of_trips_pct": round(100 * len(g) / len(df), 2),
                         "slower_than_usual_pct": percent(g["slowness"].mean()),
                         "slowdown_already_in_traffic_feature_pct": percent(g["traffic_30"].mean())}
                for k, g in df.groupby(rain, observed=True)},
    "weather_effect_on_8_rainiest_days": {"with_traffic": weather_effect("lightgbm_traffic", "lightgbm_weather_traffic"),
                                          "without_traffic": weather_effect("lightgbm", "lightgbm_weather")},
    "spread_of_single_trips_pct": round(float(df["slowness"].std() * 100), 1),
    "wet_trips_pct": {s: round(float((d["precip_mm"] > 0).mean() * 100), 2) for s, d in splits.items()},
    "temperature_month_correlation_in_train": round(float(train["temp_c"].corr(train["pickup_datetime"].dt.month)), 2),
    "trips_hotter_than_train_p95_pct": {s: round(float((d["temp_c"] > hot).mean() * 100), 1) for s, d in splits.items()},
}
(ROOT / "reports" / "weather_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
