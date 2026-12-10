"""Paths and parameter loading shared by every pipeline stage."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FEATURES = DATA / "features"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MLRUNS = ROOT / "mlruns"
ZONE_FILE = RAW / "taxi_zone_lookup.csv"

# The only inputs we allow at booking time. Distance, fare, dropoff time etc.
# are only known after the trip, so using them would be cheating (leakage).
REQUEST_COLUMNS = ["PULocationID", "DOLocationID", "pickup_datetime"]
TARGET = "duration_min"


def load_params(path: Path | None = None) -> dict:
    with open(path or ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def raw_trip_file(year: int, month: int) -> Path:
    return RAW / f"yellow_tripdata_{year}-{month:02d}.parquet"
