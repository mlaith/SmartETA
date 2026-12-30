"""Evaluate every candidate on val and test, pick the best by VAL MAE.

The test split is only reported, never used for choosing, so the test numbers
stay an honest estimate of performance on unseen future months.
"""
import json
import shutil

import joblib
import mlflow
import pandas as pd

from smarteta import tracking
from smarteta.config import MODELS, REPORTS, TARGET
from smarteta.context import CONTEXT
from smarteta.metrics import mae_by_group, regression_metrics, slices
from smarteta.train import CANDIDATES

BEST = MODELS / "best"


def main() -> None:
    runs = json.loads((CANDIDATES / "runs.json").read_text())
    splits = {s: pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("val", "test")}
    tracking.setup()
    rows, slice_rows, groups = [], [], {}
    for name, run_id in runs.items():
        model = joblib.load(CANDIDATES / f"{name}.joblib")
        row = {"model": name}
        with mlflow.start_run(run_id=run_id):
            for split, df in splits.items():
                groups.setdefault(split, slices(df, model.zones))
                pred = model.predict(df)
                met = regression_metrics(df[TARGET], pred)
                mlflow.log_metrics({f"{split}_{k}": v for k, v in met.items()})
                row.update({f"{split}_{k}": round(v, 3) for k, v in met.items()})
                for by, g in groups[split].items():
                    sizes = pd.Series(g).value_counts()
                    for value, mae in mae_by_group(df[TARGET], pred, g).items():
                        slice_rows.append({"model": name, "split": split, "slice": by, "value": value,
                                           "n": int(sizes[value]), "mae": round(float(mae), 3)})
                        if by == "pickup_borough":
                            mlflow.log_metric(f"{split}_mae_{value.replace(' ', '_')}", mae)
        rows.append(row)
        print(f"  {name}: val MAE {row['val_mae']:.3f}, test MAE {row['test_mae']:.3f}", flush=True)

    res = pd.DataFrame(rows).sort_values("val_mae")
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "results.csv", index=False)
    (REPORTS / "results.md").write_text(res.to_markdown(index=False) + "\n", encoding="utf-8")
    pd.DataFrame(slice_rows).to_csv(REPORTS / "results_by_slice.csv", index=False)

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
