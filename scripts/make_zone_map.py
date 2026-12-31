"""One-off: outlines of the taxi zones for the demo page -> smarteta/api/static/zones.json (committed).

Uses the TLC zone shapefile and DuckDB's spatial extension, so the serving image needs no geo libraries.
"""
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).parent.parent
URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
UNIT = 100          # one map unit = 100 feet; the shapefile is in EPSG:2263 (New York, feet)
TOLERANCE = 120     # feet; finer detail is invisible at the size of the page

with tempfile.TemporaryDirectory() as tmp:
    urllib.request.urlretrieve(URL, f"{tmp}/zones.zip")
    zipfile.ZipFile(f"{tmp}/zones.zip").extractall(tmp)
    shp = next(Path(tmp).rglob("*.shp")).as_posix()
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    rows = con.execute(f"""
        SELECT LocationID::INT, ST_AsGeoJSON(ST_SimplifyPreserveTopology(ST_Union_Agg(geom), {TOLERANCE}))
        FROM ST_Read('{shp}') GROUP BY 1""").fetchall()
    con.close()

shapes = {i: json.loads(g) for i, g in rows}
polygons = {i: [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] for i, g in shapes.items()}
points = [p for zone in polygons.values() for poly in zone for ring in poly for p in ring]
left, top = min(p[0] for p in points), max(p[1] for p in points)
size = [round((max(p[0] for p in points) - left) / UNIT), round((top - min(p[1] for p in points)) / UNIT)]


def path(zone: list) -> str:
    return "".join("M" + "L".join(f"{(x - left) / UNIT:.0f} {(top - y) / UNIT:.0f}" for x, y, *_ in ring) + "Z"
                   for poly in zone for ring in poly)


# Names come from the lookup, which also has the few zones without a shape of their own.
names = pd.read_csv(ROOT / "data" / "raw" / "taxi_zone_lookup.csv", keep_default_na=False)
zones = [{"id": i, "name": n, "borough": b, "path": path(polygons.get(i, []))}
         for i, b, n in names[["LocationID", "Borough", "Zone"]].itertuples(index=False) if i <= 263]
out = ROOT / "smarteta" / "api" / "static" / "zones.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"size": size, "zones": zones}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
print(len(zones), "zones; without a shape:", [z["id"] for z in zones if not z["path"]], "size", size, f"{out.stat().st_size / 1024:.0f} KB")
