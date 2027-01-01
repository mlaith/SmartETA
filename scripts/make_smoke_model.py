"""Write a tiny model trained on invented trips to models/deploy, so CI can build and start the API image.

Refuses to run when a model is already there: this one must never replace the registry champion.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from smarteta.features import fit_pair_stats  # noqa: E402
from smarteta.models import LightGBMETA  # noqa: E402

out = ROOT / "models" / "deploy"
if (out / "model.joblib").exists():
    raise SystemExit(f"{out} already holds a model; not overwritten")
places = json.loads((ROOT / "smarteta" / "api" / "static" / "zones.json").read_text(encoding="utf-8"))["zones"]
zones = pd.DataFrame({"LocationID": [z["id"] for z in places], "Borough": [z["borough"] for z in places], "Zone": [z["name"] for z in places]})
rng, n = np.random.default_rng(0), 2000
trips = pd.DataFrame({"pickup_datetime": pd.date_range("2024-01-01", periods=n, freq="37min"), "PULocationID": rng.choice([161, 132], n),
                      "DOLocationID": rng.choice([161, 132], n), "duration_min": rng.uniform(5, 60, n)})
model = LightGBMETA(zones, fit_pair_stats(trips), {"n_estimators": 5, "num_leaves": 4}).fit(trips).fit_interval(trips, trips)
model.version = "smoke"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "model.joblib")
print("tiny model ->", out)
