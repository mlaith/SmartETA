"""Booking-time features.

Everything here is computable from (pickup zone, dropoff zone, pickup time) only.
Zone-pair statistics are fitted on the TRAIN split and then reused unchanged for
val/test/serving, so no information from the future leaks into the features.
"""
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from smarteta.config import DATA, FEATURES, TARGET, ZONE_FILE, load_params

CATEGORICAL = ["PULocationID", "DOLocationID", "pu_borough", "do_borough"]
NUMERIC = ["hour", "minute_of_day", "dow", "month", "is_weekend", "is_holiday",
           "same_zone", "pair_median", "pair_count", "pair_hour_median",
           "pu_median", "do_median"]
FEATURE_COLUMNS = CATEGORICAL + NUMERIC


def load_zones(path=ZONE_FILE) -> pd.DataFrame:
    z = pd.read_csv(path)
    return z[["LocationID", "Borough", "Zone"]]


@lru_cache(maxsize=4)
def _holiday_dates(years: tuple) -> set:
    return {pd.Timestamp(d) for d in holidays.US(subdiv="NY", years=list(years))}


def time_features(ts: pd.Series) -> pd.DataFrame:
    ts = pd.to_datetime(ts)
    days = ts.dt.normalize()
    hol = _holiday_dates(tuple(sorted(ts.dt.year.unique().tolist())))
    return pd.DataFrame({
        "hour": ts.dt.hour.astype("int8"),
        "minute_of_day": (ts.dt.hour * 60 + ts.dt.minute).astype("int16"),
        "dow": ts.dt.day_of_week.astype("int8"),
        "month": ts.dt.month.astype("int8"),
        "is_weekend": (ts.dt.day_of_week >= 5).astype("int8"),
        "is_holiday": days.isin(hol).astype("int8"),
    }, index=ts.index)


def fit_pair_stats(train: pd.DataFrame, min_count: int = 5) -> dict[str, pd.DataFrame]:
    """Median durations per zone pair, per (zone pair, hour) and per zone, from train only."""
    hour = pd.to_datetime(train["pickup_datetime"]).dt.hour.rename("hour")
    g = train.groupby(["PULocationID", "DOLocationID"])[TARGET].agg(["median", "size"])
    g = g[g["size"] >= min_count].rename(columns={"median": "pair_median", "size": "pair_count"})
    gh = train.assign(hour=hour).groupby(["PULocationID", "DOLocationID", "hour"])[TARGET].agg(["median", "size"])
    gh = gh[gh["size"] >= min_count][["median"]].rename(columns={"median": "pair_hour_median"})
    pu = train.groupby("PULocationID")[TARGET].median().rename("pu_median")
    do = train.groupby("DOLocationID")[TARGET].median().rename("do_median")
    return {"pair": g.reset_index(), "pair_hour": gh.reset_index(),
            "pu": pu.reset_index(), "do": do.reset_index(),
            "global_median": float(train[TARGET].median())}


def usual_minutes(stats: dict) -> np.ndarray:
    """Usual duration as an array [pickup zone, dropoff zone, hour]; NaN where the route is unknown."""
    a = np.full((266, 266, 24), np.nan, dtype="float32")
    p, h = stats["pair"], stats["pair_hour"]
    a[p["PULocationID"], p["DOLocationID"]] = p["pair_median"].to_numpy()[:, None]
    a[h["PULocationID"], h["DOLocationID"], h["hour"]] = h["pair_hour_median"]
    return a


def build_features(req: pd.DataFrame, zones: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Turn raw booking requests into the model feature table (row order preserved)."""
    df = req[["PULocationID", "DOLocationID"]].astype("int16").reset_index(drop=True)
    tf = time_features(req["pickup_datetime"].reset_index(drop=True))
    df = pd.concat([df, tf], axis=1)
    boro = zones.set_index("LocationID")["Borough"]
    df["pu_borough"] = df["PULocationID"].map(boro).fillna("Unknown")
    df["do_borough"] = df["DOLocationID"].map(boro).fillna("Unknown")
    df["same_zone"] = (df["PULocationID"] == df["DOLocationID"]).astype("int8")
    df = df.merge(stats["pair"], on=["PULocationID", "DOLocationID"], how="left")
    df = df.merge(stats["pair_hour"], on=["PULocationID", "DOLocationID", "hour"], how="left")
    df = df.merge(stats["pu"], on="PULocationID", how="left")
    df = df.merge(stats["do"], on="DOLocationID", how="left")
    df["pair_count"] = df["pair_count"].fillna(0)
    return df[FEATURE_COLUMNS]


def main() -> None:
    """DVC 'features' stage: fit training-period statistics and save them for inspection/training."""
    params = load_params()
    FEATURES.mkdir(parents=True, exist_ok=True)
    # Fit on training-period trips that are NOT in the training sample: otherwise each training row
    # would help compute its own feature, making the model trust these medians too much.
    train = pd.concat([pd.read_parquet(DATA / "trips" / f"{m:02d}.parquet", filters=[("sampled", "==", False)])
                       for m in params["split"]["train_months"]], ignore_index=True)
    stats = fit_pair_stats(train, params["features"]["min_pair_count"])
    for k in ("pair", "pair_hour", "pu", "do"):
        stats[k].to_parquet(FEATURES / f"{k}_stats.parquet", index=False)
    (FEATURES / "global_median.txt").write_text(f"{stats['global_median']}\n")
    print(f"pairs with stats: {len(stats['pair']):,}; pair-hour cells: {len(stats['pair_hour']):,}; "
          f"global median {stats['global_median']:.2f} min")


def load_stats() -> dict:
    s = {k: pd.read_parquet(FEATURES / f"{k}_stats.parquet") for k in ("pair", "pair_hour", "pu", "do")}
    s["global_median"] = float((FEATURES / "global_median.txt").read_text())
    return s


if __name__ == "__main__":
    main()
