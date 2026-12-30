"""Retrain on newer months and decide whether the new model may replace the serving one.

Four separate windows (params.yaml: retrain): train, calibrate the 80% range, gate, report. The gate months decide;
the report months are only looked at afterwards, so they show honestly what the decision was worth.

Only the trees and margins are retrained. The route medians stay the ones of the serving model, because the traffic
sums in Redis are measured against them: with new medians, promoting or rolling back would silently change the inputs.
"""
import json

import joblib
import mlflow
import numpy as np
import pandas as pd

from smarteta import tracking
from smarteta.config import MODELS, REPORTS, TARGET, load_params
from smarteta.context import CONTEXT
from smarteta.interval import SERVING, coverage
from smarteta.metrics import gate, mae_by_group, slices
from smarteta.models import LightGBMETA

CHALLENGER = MODELS / "challenger"


def fit(like: LightGBMETA, train: pd.DataFrame, calibration: pd.DataFrame, params: dict) -> LightGBMETA:
    m = LightGBMETA(like.zones, like.stats, params, like.name, like.extra)
    with mlflow.start_run(run_name=f"retrain-{m.name}") as run:
        m.fit(train).fit_interval(train, calibration)
        mlflow.log_params({"model": m.name, "train_rows": len(train), "extra_features": ",".join(m.extra) or "none"})
        m.version = run.info.run_id[:8]
    return m


def compare(df: pd.DataFrame, models: dict) -> dict:
    out, groups = {}, slices(df, models["champion"].zones)
    for role, m in models.items():
        low, eta, high = m.predict_interval(df)
        out[role] = {"mae": round(float(np.abs(df[TARGET] - eta).mean()), 3), "bias": round(float((eta - df[TARGET]).mean()), 3),
                     **coverage(df, low, high), **{f"mae_by_{k}": mae_by_group(df[TARGET], eta, groups[k])
                                                   for k in ("pickup_borough", "rain", "airport_trip")}}
    return out


def main() -> None:
    params = load_params()
    r = params["retrain"]
    data = pd.concat([pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("train", "val", "test", "replay")], ignore_index=True)
    month = data["pickup_datetime"].dt.month
    part = {k: data[month.isin(r[f"{k}_months"])].reset_index(drop=True) for k in ("train", "calibrate", "gate", "report")}
    del data

    champion = joblib.load(SERVING / "model.joblib")
    tracking.setup()
    new = fit(champion, part["train"], part["calibrate"], params["train"]["lgbm"])
    new.fallback = fit(champion.fallback, part["train"], part["calibrate"], params["train"]["lgbm"])
    models = {"champion": champion, "challenger": new}

    g = part["gate"]
    decision = gate(g[TARGET], champion.predict(g), new.predict(g), slices(g, champion.zones)["pickup_borough"],
                    r["max_borough_regression"], r["min_borough_trips"])
    report = {"months": {k: r[f"{k}_months"] for k in part}, "gate": decision,
              "gate_window": compare(g, models), "report_window": compare(part["report"], models)}
    CHALLENGER.mkdir(parents=True, exist_ok=True)
    joblib.dump(new, CHALLENGER / "model.joblib")
    (CHALLENGER / "model.json").write_text(json.dumps({"model": new.name, "version": new.version, "train_months": r["train_months"],
                                                       "gate_passed": decision["passed"]}, indent=2) + "\n")
    (REPORTS / "retrain.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(decision), {k: v["mae"] for k, v in report["report_window"].items()})


if __name__ == "__main__":
    main()
