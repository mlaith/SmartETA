"""Why do weather features not improve the model? Writes reports/weather_analysis.json (run after `dvc repro`)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from smarteta.context import CONTEXT, log_ratio  # noqa: E402
from smarteta.features import load_stats, usual_minutes  # noqa: E402

splits = {s: pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("train", "val", "test")}
df = pd.concat(splits.values(), ignore_index=True)
df["slowness"] = log_ratio(df, usual_minutes(load_stats()))


def percent(log_mean: float) -> float:
    return round(float(np.expm1(log_mean) * 100), 1)


rain = pd.cut(df["precip_mm"].fillna(0), [-1, 0, 0.5, 2.5, 1000], labels=["dry", "light", "moderate", "heavy"])
train, hot = splits["train"], splits["train"]["temp_c"].quantile(0.95)
out = {
    "by_rain": {str(k): {"share_of_trips_pct": round(100 * len(g) / len(df), 2),
                         "slower_than_usual_pct": percent(g["slowness"].mean()),
                         "slowdown_already_in_traffic_feature_pct": percent(g["traffic_30"].mean())}
                for k, g in df.groupby(rain, observed=True)},
    "spread_of_single_trips_pct": round(float(df["slowness"].std() * 100), 1),
    "wet_trips_pct": {s: round(float((d["precip_mm"] > 0).mean() * 100), 2) for s, d in splits.items()},
    "temperature_month_correlation_in_train": round(float(train["temp_c"].corr(train["pickup_datetime"].dt.month)), 2),
    "trips_hotter_than_train_p95_pct": {s: round(float((d["temp_c"] > hot).mean() * 100), 1) for s, d in splits.items()},
}
(ROOT / "reports" / "weather_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
