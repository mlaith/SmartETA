"""Add calibrated 80% prediction intervals to the best model -> models/serving (what the API loads).

The plain model travels along as `fallback`: when live traffic is missing it is more accurate than the best model.

The margin is set on validation months; coverage is then reported on the untouched test months.
"""
import json

import joblib
import numpy as np
import pandas as pd

from smarteta.config import MODELS, REPORTS, TARGET
from smarteta.context import CONTEXT, TRAFFIC
from smarteta.evaluate import BEST
from smarteta.metrics import regression_metrics, slices
from smarteta.train import CANDIDATES

SERVING = MODELS / "serving"


def coverage(df: pd.DataFrame, low, high) -> dict:
    inside = (df[TARGET] >= low) & (df[TARGET] <= high)
    return {"coverage": round(float(inside.mean()), 4), "mean_width_min": round(float(np.mean(high - low)), 2)}


def main() -> None:
    train, val, test = (pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("train", "val", "test"))
    model = joblib.load(BEST / "model.joblib").fit_interval(train, val)
    low, _, high = model.predict_interval(test)
    by = {}
    for name, g in slices(test, model.zones).items():
        by[name] = {str(v): {"n": int((g == v).sum()), **coverage(test[g == v], low[g == v], high[g == v])}
                    for v in np.unique(g)}
    # Same intervals without the calibration margins, to show what calibration buys.
    margins, model.margins = model.margins, np.zeros(266)
    raw_low, _, raw_high = model.predict_interval(test)
    model.margins = margins
    runs = json.loads((CANDIDATES / "runs.json").read_text())
    model.version = runs[model.name][:8]
    model.fallback = joblib.load(CANDIDATES / "lightgbm.joblib").fit_interval(train, val)
    model.fallback.version = runs["lightgbm"][:8]
    y, no_traffic = test[TARGET], test.drop(columns=TRAFFIC)
    outage = {"with_live_traffic": regression_metrics(y, model.predict(test))["mae"],
              "traffic_missing_same_model": regression_metrics(y, model.predict(no_traffic))["mae"],
              "traffic_missing_fallback_model": regression_metrics(y, model.fallback.predict(no_traffic))["mae"]}
    borough = model.zones.drop_duplicates("Borough").set_index("Borough")["LocationID"].dropna()
    report = {"target": 0.8, "margin_min_by_borough": {str(b): round(float(margins[z]), 2) for b, z in borough.items()},
              "test_mae_during_outage": {k: round(v, 3) for k, v in outage.items()}, "test": coverage(test, low, high),
              "test_uncalibrated": coverage(test, raw_low, raw_high), "test_by_slice": by}
    (REPORTS / "intervals.json").write_text(json.dumps(report, indent=2) + "\n")
    SERVING.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, SERVING / "model.joblib")
    meta = json.loads((BEST / "model.json").read_text())
    (SERVING / "model.json").write_text(json.dumps(meta | {"version": model.version}, indent=2) + "\n")
    print({k: report[k] for k in ("margin_min_by_borough", "test_mae_during_outage", "test", "test_uncalibrated")})


if __name__ == "__main__":
    main()
