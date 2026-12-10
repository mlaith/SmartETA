"""Stage 5 - evaluate every candidate on val and test, pick the best by VAL MAE.

The test split is only reported, never used for choosing, so the test numbers
stay an honest estimate of performance on unseen future months.
"""
import json
import shutil

import joblib
import mlflow
import pandas as pd

from smarteta import tracking
from smarteta.config import MODELS, PROCESSED, REPORTS, TARGET
from smarteta.metrics import mae_by_group, regression_metrics
from smarteta.train import CANDIDATES

BEST = MODELS / "best"


def main() -> None:
    runs = json.loads((CANDIDATES / "runs.json").read_text())
    splits = {s: pd.read_parquet(PROCESSED / f"{s}.parquet") for s in ("val", "test")}
    tracking.setup()
    rows, borough_rows = [], []
    for name, run_id in runs.items():
        model = joblib.load(CANDIDATES / f"{name}.joblib")
        row = {"model": name}
        with mlflow.start_run(run_id=run_id):
            for split, df in splits.items():
                pred = model.predict(df)
                met = regression_metrics(df[TARGET], pred)
                mlflow.log_metrics({f"{split}_{k}": v for k, v in met.items()})
                row.update({f"{split}_{k}": round(v, 3) for k, v in met.items()})
                boro = df["PULocationID"].map(model.zones.set_index("LocationID")["Borough"]).fillna("Unknown")
                for b, v in mae_by_group(df[TARGET], pred, boro).items():
                    borough_rows.append({"model": name, "split": split, "pickup_borough": b, "mae": v})
                    mlflow.log_metric(f"{split}_mae_{b.replace(' ', '_')}", v)
        rows.append(row)
        print(f"  {name}: val MAE {row['val_mae']:.3f}, test MAE {row['test_mae']:.3f}")

    res = pd.DataFrame(rows).sort_values("val_mae")
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "results.csv", index=False)
    (REPORTS / "results.md").write_text(res.to_markdown(index=False) + "\n", encoding="utf-8")
    bt = pd.DataFrame(borough_rows)
    bt["n"] = 0
    counts = {s: splits[s]["PULocationID"].map(
        joblib.load(CANDIDATES / "global_median.joblib").zones.set_index("LocationID")["Borough"]
    ).fillna("Unknown").value_counts() for s in splits}
    bt["n"] = [int(counts[s].get(b, 0)) for s, b in zip(bt["split"], bt["pickup_borough"])]
    bt.to_csv(REPORTS / "results_by_borough.csv", index=False)

    best = res.iloc[0]["model"]
    BEST.mkdir(parents=True, exist_ok=True)
    shutil.copy(CANDIDATES / f"{best}.joblib", BEST / "model.joblib")
    (BEST / "model.json").write_text(json.dumps({"model": best, "mlflow_run_id": runs[best],
                                                 **res.iloc[0].drop("model").to_dict()}, indent=2))
    (REPORTS / "metrics.json").write_text(json.dumps(
        {r["model"]: {k: v for k, v in r.items() if k != "model"} for r in rows}, indent=2))
    print("best model (by val MAE):", best)


if __name__ == "__main__":
    main()
