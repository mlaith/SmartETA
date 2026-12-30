"""Weather: download 2024 METAR observations for the four NYC-area stations and clean them.

Source: NOAA Global Hourly (ISD), public S3 bucket. It archives the same airport METAR
reports as the Iowa Environmental Mesonet named in the proposal.
"""
from pathlib import Path

import pandas as pd

from smarteta.config import DATA, load_params
from smarteta.ingest import download

EXTERNAL = DATA / "external"
# Nearest station per zone, made once by scripts/make_zone_stations.py
ZONE_STATION = pd.read_csv(Path(__file__).with_name("zone_station.csv"), index_col="LocationID")["station"]
URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station_id}.csv"
STATIONS = {"NYC": "72505394728", "LGA": "72503014732", "JFK": "74486094789", "EWR": "72502014734"}
PUBLISH_DELAY = pd.Timedelta(minutes=10)  # a report may be used only this long after its observation time
WEATHER_COLUMNS = ["temp_c", "wind_ms", "visibility_km", "precip_mm"]


def _field(col: pd.Series, part: int, missing: int, scale: float) -> pd.Series:
    """ISD packs 'value,quality,...' into one string; all-nines means missing."""
    v = pd.to_numeric(col.str.split(",").str[part], errors="coerce")
    return v.where(v != missing) / scale


def parse_isd(raw: pd.DataFrame, station: str) -> pd.DataFrame:
    """Routine hourly METARs -> one tidy row each, with times in naive NYC local time like the TLC data."""
    df = raw[raw["REPORT_TYPE"].str.strip() == "FM-15"]
    # ponytail: naive local time repeats 01:00-02:00 on 3 Nov, as TLC pickup times do; use UTC if that hour matters
    observed = (pd.to_datetime(df["DATE"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None))
    one_hour = df["AA1"].str.split(",").str[0] == "01"
    return pd.DataFrame({
        "station": station,
        "observed_at": observed,
        "available_at": observed + PUBLISH_DELAY,
        "temp_c": _field(df["TMP"], 0, 9999, 10),
        "wind_ms": _field(df["WND"], 3, 9999, 10),
        "visibility_km": _field(df["VIS"], 0, 999999, 1000),
        "precip_mm": _field(df["AA1"], 1, 9999, 10).where(one_hour),
    }).drop_duplicates("observed_at", keep="last").sort_values("available_at", ignore_index=True)


def main() -> None:
    year = load_params()["data"]["year"]
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, station_id in STATIONS.items():
        path = EXTERNAL / f"isd_{name}_{year}.csv"
        download(URL.format(year=year, station_id=station_id), path)
        raw = pd.read_csv(path, usecols=["DATE", "REPORT_TYPE", "WND", "VIS", "TMP", "AA1"], dtype=str)
        parts.append(parse_isd(raw, name))
        print(f"  {name}: {len(parts[-1]):,} hourly reports")
    out = pd.concat(parts, ignore_index=True).sort_values("available_at", ignore_index=True)
    out.to_parquet(EXTERNAL / "weather.parquet", index=False)


if __name__ == "__main__":
    main()
