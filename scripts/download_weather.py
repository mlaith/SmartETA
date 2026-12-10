"""STAGE 2 (not yet part of the pipeline): download hourly weather (METAR/ASOS)
for the NYC-area stations from the Iowa Environmental Mesonet.

Stations: NYC (Central Park), LGA, JFK, EWR.
Usage:  python scripts/download_weather.py --start 2024-01-01 --end 2024-11-01
Output: data/external/weather_asos_<start>_<end>.csv
"""
import argparse
import urllib.parse
import urllib.request
from pathlib import Path

STATIONS = ["NYC", "LGA", "JFK", "EWR"]
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2024-11-01")
    ap.add_argument("--out-dir", default="data/external")
    a = ap.parse_args()
    y1, m1, d1 = a.start.split("-")
    y2, m2, d2 = a.end.split("-")
    q = [("station", s) for s in STATIONS] + [
        ("data", "tmpf"), ("data", "p01i"), ("data", "vsby"), ("data", "sknt"), ("data", "wxcodes"),
        ("year1", y1), ("month1", m1), ("day1", d1), ("year2", y2), ("month2", m2), ("day2", d2),
        ("tz", "America/New_York"), ("format", "onlycomma"), ("latlon", "no"),
        ("missing", "empty"), ("trace", "0.0001"), ("report_type", "3")]
    out = Path(a.out_dir) / f"weather_asos_{a.start}_{a.end}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", URL)
    urllib.request.urlretrieve(URL + "?" + urllib.parse.urlencode(q), out)
    print("saved", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
