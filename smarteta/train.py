"""Stage 4 - train all candidate models on the train split and log them to MLflow."""
import json
import time

import joblib
import mlflow
import pandas as pd

from smarteta import tracking
from smarteta.config import MODELS, load_params
from smarteta.context import CONTEXT, TRAFFIC, WEATHER
from smarteta.features import load_stats, load_zones
from smarteta.models import GlobalMedian, LightGBMETA, PairHourMedian, RidgeETA

CANDIDATES = MODELS / "candidates"
# The feature-value experiment: same model and settings, only the inputs differ.
VARIANTS = {"lightgbm": [], "lightgbm_weather": WEATHER, "lightgbm_traffic": TRAFFIC,
            "lightgbm_weather_traffic": WEATHER + TRAFFIC}


def main() -> None:
    params = load_params()
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(CONTEXT / "train.parquet")
    zones, stats = load_zones(), load_stats()
    models = [GlobalMedian(zones, stats), PairHourMedian(zones, stats),
              RidgeETA(zones, stats, alpha=params["train"]["ridge_alpha"]),
              *(LightGBMETA(zones, stats, params["train"]["lgbm"], name, extra) for name, extra in VARIANTS.items())]

    tracking.setup()
    runs = {}
    for m in models:
        with mlflow.start_run(run_name=m.name) as run:
            t0 = time.perf_counter()
            m.fit(train)
            fit_s = time.perf_counter() - t0
            path = CANDIDATES / f"{m.name}.joblib"
            joblib.dump(m, path)
            mlflow.log_params({"model": m.name, "train_rows": len(train),
                               "sample_per_month": params["data"]["sample_per_month"],
                               "seed": params["data"]["seed"]})
            if m.name == "ridge":
                mlflow.log_param("alpha", m.alpha)
            if m.name in VARIANTS:
                mlflow.log_param("extra_features", ",".join(m.extra) or "none")
                mlflow.log_params({f"lgbm_{k}": v for k, v in params["train"]["lgbm"].items()})
            mlflow.log_metric("fit_seconds", fit_s)
            mlflow.log_artifact(str(path))
            runs[m.name] = run.info.run_id
            print(f"  {m.name}: fitted in {fit_s:.1f}s")
    (CANDIDATES / "runs.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
