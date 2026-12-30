"""Pack what the replay needs (Nov-Dec events plus the training reference) -> data/replay."""
import json

import pandas as pd

from smarteta.config import DATA, REPORTS
from smarteta.context import CONTEXT, TRIPS
from smarteta.features import load_zones
from smarteta.monitoring import make_reference
from smarteta.weather import EXTERNAL

OUT = DATA / "replay"


def add_columns(df: pd.DataFrame, borough: pd.Series) -> pd.DataFrame:
    return df.assign(hour=df["pickup_datetime"].dt.hour, pickup_borough=df["PULocationID"].map(borough).fillna("Unknown"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    borough = load_zones().set_index("LocationID")["Borough"]
    trips = pd.concat([pd.read_parquet(TRIPS / f"{m:02d}.parquet") for m in (10, 11, 12)], ignore_index=True)
    trips["ended"] = trips["pickup_datetime"] + pd.to_timedelta((trips["duration_min"].astype(float) * 60).round(), unit="s")
    trips = trips[trips["ended"] >= "2024-10-31 22:00"].drop(columns="sampled").sort_values("ended")
    trips.to_parquet(OUT / "trips.parquet", index=False)
    add_columns(pd.read_parquet(CONTEXT / "replay.parquet"), borough).to_parquet(OUT / "requests.parquet", index=False)
    weather = pd.read_parquet(EXTERNAL / "weather.parquet")
    weather[weather["available_at"] >= "2024-10-31 18:00"].to_parquet(OUT / "weather.parquet", index=False)
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    reference = {"test_mae": min(metrics.values(), key=lambda m: m["val_mae"])["test_mae"],
                 "columns": make_reference(add_columns(pd.read_parquet(CONTEXT / "train.parquet"), borough))}
    (OUT / "reference.json").write_text(json.dumps(reference))
    print(f"{len(trips):,} trip-end events; reference test MAE {reference['test_mae']}")


if __name__ == "__main__":
    main()
