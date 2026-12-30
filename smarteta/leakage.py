"""How misleading is a realistic leakage bug? (Experiment only: this model is never deployed.)

The bug: selecting "recent" trips by PICK-UP time. Trips still on the road, including the one being
predicted, then reveal durations that nobody could know yet.
"""
import json

import joblib
import pandas as pd

from smarteta.config import REPORTS, TARGET, load_params
from smarteta.context import CONTEXT, TRAFFIC, build_grid
from smarteta.metrics import regression_metrics
from smarteta.models import LightGBMETA
from smarteta.train import CANDIDATES


def main() -> None:
    grid = build_grid(at="pickup")
    train, test = (pd.read_parquet(CONTEXT / f"{s}.parquet") for s in ("train", "test"))
    leaky = {n: d.drop(columns=TRAFFIC).join(grid.lookup(d, include_current=True))
             for n, d in (("train", train), ("test", test))}
    del grid
    good = joblib.load(CANDIDATES / "lightgbm_traffic.joblib")
    bad = LightGBMETA(good.zones, good.stats, load_params()["train"]["lgbm"], "leaky", TRAFFIC).fit(leaky["train"])
    y = test[TARGET]
    report = {"correct_model": regression_metrics(y, good.predict(test)),
              "leaky_model_offline_claim": regression_metrics(y, bad.predict(leaky["test"])),
              "leaky_model_in_production": regression_metrics(y, bad.predict(test))}
    report = {k: {m: round(v, 3) for m, v in d.items()} for k, d in report.items()}
    (REPORTS / "leakage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
