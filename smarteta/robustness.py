"""Two experiments on trips the models never saw: a traffic feed that falls behind, and rainy days -> reports/robustness.json"""
import json

import joblib
import numpy as np
import pandas as pd

from smarteta.config import REPORTS, TARGET
from smarteta.context import CONTEXT, LEVELS, TRAFFIC, TRIPS, TrafficGrid
from smarteta.features import usual_minutes
from smarteta.interval import SERVING
from smarteta.train import CANDIDATES, VARIANTS


HOLIDAYS = pd.DatetimeIndex(["2024-11-11", "2024-11-28", "2024-12-24", "2024-12-25", "2024-12-31"])   # and the two eves


def mae(df, pred) -> float:
    return round(float(np.abs(df[TARGET] - pred).mean()), 3)


def stale_feed() -> list[dict]:
    """What the API does when no trips have arrived for `lag` minutes: thinner windows, then the plain model."""
    m, test = joblib.load(SERVING / "model.joblib"), pd.read_parquet(CONTEXT / "test.parquet")
    grid = TrafficGrid("2024-08-31", "2024-11-01", m.zones)
    for month in (8, 9, 10):
        grid.add(pd.read_parquet(TRIPS / f"{month:02d}.parquet"), usual_minutes(m.stats))
    plain, rows = m.fallback.predict(test), []
    for lag in (0, 5, 10, 15, 20, 25, 30):
        req = test.drop(columns=TRAFFIC)
        req[TRAFFIC] = grid.lookup(req, lag_buckets=lag // 5).to_numpy()
        none = (req["traffic_level"] == len(LEVELS)).to_numpy()
        with_model = m.predict(req)
        rows.append({"lag_min": lag, "mae": mae(test, np.where(none, plain, with_model)), "mae_without_fallback": mae(test, with_model),
                     "share_plain_model": round(float(none.mean()), 4)})
    return rows


def rainy_days(n: int = 8) -> dict:
    """The n wettest replay days (chosen by rain, not by error), each paired with the nearest unused dry day of the
    same weekday that is not a holiday."""
    df = pd.read_parquet(CONTEXT / "replay.parquet")
    day = df["pickup_datetime"].dt.normalize()
    rain = df["precip_mm"].groupby(day).mean()
    dry = rain[rain == 0].index.difference(HOLIDAYS)
    pairs = {}
    for w in rain.nlargest(n).index:
        same = dry[dry.day_of_week == w.day_of_week]
        pairs[w] = same[np.abs(same - w).argmin()]
        dry = dry.drop(pairs[w])
    wet_hours, out = df["precip_mm"].fillna(0) > 0, {}
    for name in VARIANTS:
        err = np.abs(joblib.load(CANDIDATES / f"{name}.joblib").predict(df) - df[TARGET])
        out[name] = {"wet_days": round(float(err[day.isin(list(pairs))].mean()), 3), "paired_dry_days": round(float(err[day.isin(list(pairs.values()))].mean()), 3),
                     "rainy_hours": round(float(err[wet_hours].mean()), 3), "dry_hours": round(float(err[~wet_hours].mean()), 3)}
    return {"pairs": [{"wet": str(w.date()), "mean_mm_per_h": round(float(rain[w]), 2), "dry": str(d.date())} for w, d in pairs.items()],
            "rainy_trip_share": round(float(wet_hours.mean()), 4), "mae": out}


def main() -> None:
    report = {"stale_feed_test_months": stale_feed(), "rainy_days_nov_dec": rainy_days()}
    (REPORTS / "robustness.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
