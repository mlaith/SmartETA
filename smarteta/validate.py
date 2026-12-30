"""Data-quality rules. Each rule removes rows and we record how many."""
import pandas as pd

KEEP = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID"]
VALID_ZONES = set(range(1, 264))  # 264 = "Unknown", 265 = "Outside of NYC" in the lookup


def apply_rules(df: pd.DataFrame, year: int, month: int,
                min_minutes: float = 1, max_minutes: float = 180) -> tuple[pd.DataFrame, list[dict]]:
    """Return (clean dataframe, list of {rule, removed, remaining})."""
    log = [{"rule": "raw rows", "removed": 0, "remaining": len(df)}]

    def step(name: str, mask: pd.Series) -> None:
        nonlocal df
        before = len(df)
        df = df[mask]
        log.append({"rule": name, "removed": before - len(df), "remaining": len(df)})

    df = df[KEEP]
    step("missing pickup/dropoff time or zone", df.notna().all(axis=1))
    step("unknown zone (264/265 or not 1-263)",
         df["PULocationID"].isin(VALID_ZONES) & df["DOLocationID"].isin(VALID_ZONES))
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    step("pickup outside the file's month",
         (df["tpep_pickup_datetime"] >= start) & (df["tpep_pickup_datetime"] < end))
    dur = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    step(f"duration outside {min_minutes}-{max_minutes} min",
         (dur >= min_minutes) & (dur <= max_minutes))
    # Mostly refunds, which TLC records as a second row. Two real trips with equal seconds and zones are very unlikely.
    step("repeated record of the same trip", ~df.duplicated())

    out = pd.DataFrame({
        "pickup_datetime": df["tpep_pickup_datetime"].values,
        "PULocationID": df["PULocationID"].astype("int16").values,
        "DOLocationID": df["DOLocationID"].astype("int16").values,
        "duration_min": dur.loc[df.index].astype("float32").values,
    })
    return out, log
