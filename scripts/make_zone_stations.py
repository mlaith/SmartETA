"""One-off: map every taxi zone to its nearest weather station -> smarteta/zone_station.csv (committed).

Uses the TLC zone shapefile and DuckDB's spatial extension, so the serving image needs no geo libraries.
"""
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import duckdb

URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
STATIONS = [("NYC", -73.96925, 40.77898), ("LGA", -73.88027, 40.77944),
            ("JFK", -73.76401, 40.63915), ("EWR", -74.16942, 40.68275)]

with tempfile.TemporaryDirectory() as tmp:
    urllib.request.urlretrieve(URL, f"{tmp}/zones.zip")
    zipfile.ZipFile(f"{tmp}/zones.zip").extractall(tmp)
    shp = next(Path(tmp).rglob("*.shp")).as_posix()
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; CREATE TABLE s(station TEXT, lon DOUBLE, lat DOUBLE)")
    con.executemany("INSERT INTO s VALUES (?, ?, ?)", STATIONS)
    # Distances in EPSG:2263 (New York, feet), the shapefile's own projection.
    out = con.execute(f"""
        WITH z AS (SELECT LocationID::INT AS id, ST_Centroid(ST_Union_Agg(geom)) AS c FROM ST_Read('{shp}') GROUP BY 1),
             p AS (SELECT station, ST_Transform(ST_Point(lon, lat), 'EPSG:4326', 'EPSG:2263', always_xy := true) AS g FROM s)
        SELECT id AS LocationID, arg_min(station, ST_Distance(c, g)) AS station,
               round(min(ST_Distance(c, g)) * 0.0003048, 1) AS km
        FROM z, p GROUP BY 1 ORDER BY 1""").df()
    con.close()
out.to_csv(Path(__file__).parent.parent / "smarteta" / "zone_station.csv", index=False, lineterminator="\n")
print(len(out), out["station"].value_counts().to_dict(), "max km", out["km"].max())
