"""Retrain on newer months and decide whether the new model may replace the current champion.

Four separate windows (params.yaml: retrain): train, calibrate the 80% range, gate, report. The gate months decide;
the report months are only looked at afterwards, so they show honestly what the decision was worth.

Only the trees and margins are retrained. The route medians stay the ones of the champion, because the traffic
sums in Redis are measured against them: with new medians, promoting or rolling back would silently change the inputs.

The fallback model (used when live traffic is missing) ships with the main one, so it has to pass the same gate.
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
from smarteta.registry import DEPLOY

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


def daily_interval(df: pd.DataFrame, old, new) -> list[float]:
    """95% range of the MAE difference, resampling whole days: trips of one day share its traffic, so they are not independent."""
    diff = np.abs(df[TARGET] - new) - np.abs(df[TARGET] - old)
    day = diff.groupby(df["pickup_datetime"].dt.date).agg(["sum", "size"]).to_numpy()
    s = day[np.random.default_rng(0).integers(0, len(day), (4000, len(day)))].sum(axis=1)
    return np.quantile(s[:, 0] / s[:, 1], [.025, .975]).round(4).tolist()


def main() -> None:
    params = load_params()
    r = params["retrain"]
    data = pd.concat([pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("train", "val", "test", "replay")], ignore_index=True)
    month = data["pickup_datetime"].dt.month
    part = {k: data[month.isin(r[f"{k}_months"])].reset_index(drop=True) for k in ("train", "calibrate", "gate", "report")}
    del data

    # models/deploy holds the registry champion; before anything is registered, the first model is the one to beat.
    champion = joblib.load((DEPLOY if (DEPLOY / "model.joblib").exists() else SERVING) / "model.joblib")
    tracking.setup()
    new = fit(champion, part["train"], part["calibrate"], params["train"]["lgbm"])
    new.fallback = fit(champion.fallback, part["train"], part["calibrate"], params["train"]["lgbm"])
    models = {"champion": champion, "challenger": new}

    g, decision = part["gate"], {}
    for role, a, b in (("main", champion, new), ("fallback", champion.fallback, new.fallback)):
        old_pred, new_pred = a.predict(g), b.predict(g)
        decision[role] = gate(g[TARGET], old_pred, new_pred, slices(g, champion.zones)["pickup_borough"],
                              r["max_borough_regression"], r["min_borough_trips"])
        del decision[role]["difference_std_error"]       # treats trips as independent; the daily range is the honest one
        decision[role]["difference_95_by_day"] = daily_interval(g, old_pred, new_pred)
    passed, last = all(d["passed"] for d in decision.values()), part["report"]
    report = {"months": {k: r[f"{k}_months"] for k in part}, "passed": passed, "compared_with": champion.version, "gate": decision,
              "report_difference_95_by_day": daily_interval(last, champion.predict(last), new.predict(last)),
              "gate_window": compare(g, models), "report_window": compare(last, models)}
    CHALLENGER.mkdir(parents=True, exist_ok=True)
    joblib.dump(new, CHALLENGER / "model.joblib")
    (CHALLENGER / "model.json").write_text(json.dumps({"model": new.name, "version": new.version, "train_months": r["train_months"],
                                                       "gate_passed": passed, "compared_with": champion.version}, indent=2) + "\n")
    (REPORTS / "retrain.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(decision), {k: v["mae"] for k, v in report["report_window"].items()})


if __name__ == "__main__":
    main()
