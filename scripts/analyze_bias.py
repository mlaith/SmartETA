"""Does the served model predict too short or too long, and for whom? Also: which inputs matter most -> reports/bias.json

Also scores the trips of the outage test (reports/replay_outage.json) as if the traffic feed had not stopped.

Run after `dvc repro`. Bias is predicted minus real minutes, so a negative number means the trip took longer than we said.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from smarteta.config import REPORTS, TARGET  # noqa: E402
from smarteta.context import CONTEXT  # noqa: E402

model = joblib.load(ROOT / "models" / "serving" / "model.joblib")
borough = model.zones.set_index("LocationID")["Borough"]


def summary(d: pd.DataFrame) -> dict:
    error, real = d["eta"] - d[TARGET], d[TARGET].mean()
    return {"n": len(d), "mean_duration_min": round(float(real), 2), "mae": round(float(error.abs().mean()), 3),
            "bias": round(float(error.mean()), 3), "median_error": round(float(error.median()), 3),
            "mae_share_of_duration": round(float(error.abs().mean() / real), 3)}


report = {"model_version": model.version}
for split in ("test", "replay"):
    df = pd.read_parquet(CONTEXT / f"{split}.parquet")
    df["eta"] = model.predict(df)
    report[split] = {"all": summary(df), **{b: summary(g) for b, g in df.groupby(df["PULocationID"].map(borough))}}

# The same 3,500 trips as the outage test, chosen the same way as in smarteta/replay.py.
req = pd.read_parquet(ROOT / "data" / "replay" / "requests.parquet")
t = req["pickup_datetime"]
req = req[(t >= "2024-11-21 14:00") & (t < "2024-11-21 21:00")].sample(3500, random_state=0).reset_index(drop=True)
low, req["eta"], high = model.predict_interval(req)
req["inside"] = (req[TARGET] >= low) & (req[TARGET] <= high)
where = req["PULocationID"].map(borough)
report["outage_hours_without_outage"] = {b: {**summary(g), "coverage": round(float(g["inside"].mean()), 3)}
                                         for b, g in [("all", req), *req.groupby(where)]}

gain = pd.Series(model.model.booster_.feature_importance("gain"), model.model.booster_.feature_name())
report["gain_share"] = (gain / gain.sum()).sort_values(ascending=False).round(4).to_dict()
(REPORTS / "bias.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
