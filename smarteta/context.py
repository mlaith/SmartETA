"""Weather and recent-traffic features, joined point-in-time correctly to booking requests.

The one time rule: a request at time t may use
  * trips whose DROP-OFF is before g = t rounded down to 5 minutes, and
  * the newest weather report with observed_at + 10 min <= t.
Offline (this stage) and online (Redis) both go through `traffic_features`, so they cannot drift apart.

Traffic signal: mean of log(actual duration / usual duration for that route and hour). 0 = normal,
+0.2 = about 22% slower. Sums and counts per 5 minutes are stored because, unlike medians, they can be added up.
"""
import numpy as np
import pandas as pd

from smarteta.config import DATA, PROCESSED, load_params
from smarteta.features import load_stats, load_zones, usual_minutes
from smarteta.weather import EXTERNAL, WEATHER_COLUMNS, ZONE_STATION

CONTEXT = DATA / "context"
TRIPS = DATA / "trips"
BUCKET = np.timedelta64(300, "s")
WINDOWS = {30: 6, 60: 12}      # minutes -> number of 5-minute buckets
MIN_COUNT = 10                 # a level with fewer trips in the window falls back to the next one
MAX_LOG = np.log(4)            # one odd trip may count as at most 4x slower or faster than usual
MAX_WEATHER_AGE = pd.Timedelta("3h")
LEVELS = ["zone", "borough_pair", "city"]
TRAFFIC = ["traffic_30", "traffic_60", "traffic_pair_30", "traffic_city_30", "traffic_count_60", "traffic_level"]
WEATHER = WEATHER_COLUMNS + ["weather_age_min"]


def key_columns(pu, do, zones: pd.DataFrame) -> np.ndarray:
    """Column number of the pickup zone, the borough pair and the whole city, one row per trip."""
    names = zones["Borough"].fillna("Unknown")
    order = {b: i for i, b in enumerate(sorted(set(names)))}
    code = np.full(266, order.get("Unknown", 0))
    code[zones["LocationID"]] = names.map(order)
    pu, do = np.asarray(pu, dtype=int), np.asarray(do, dtype=int)
    n = len(order)
    return np.stack([pu, 266 + code[pu] * n + code[do], np.full(len(pu), 266 + n * n)], axis=1)


def n_columns(zones: pd.DataFrame) -> int:
    return 266 + zones["Borough"].fillna("Unknown").nunique() ** 2 + 1


def log_ratio(trips: pd.DataFrame, usual: np.ndarray) -> np.ndarray:
    """log(actual / usual) per trip; NaN for routes with no known usual duration."""
    expected = usual[trips["PULocationID"], trips["DOLocationID"], trips["pickup_datetime"].dt.hour]
    return np.clip(np.log(trips["duration_min"].to_numpy() / expected), -MAX_LOG, MAX_LOG)


def traffic_features(sums: dict, counts: dict) -> pd.DataFrame:
    """Window sums/counts {minutes: array[rows, level]} -> features, falling back zone -> borough pair -> city -> 0."""
    mean, chosen, level = {}, {}, None
    for w in WINDOWS:
        ok = counts[w] >= MIN_COUNT
        mean[w] = np.where(ok, sums[w] / np.maximum(counts[w], 1), np.nan)
        level = np.where(ok.any(axis=1), ok.argmax(axis=1), len(LEVELS))
        padded = np.column_stack([mean[w], np.zeros(len(ok))])
        chosen[w] = padded[np.arange(len(ok)), level]
        if w == 30:
            level_30 = level
    return pd.DataFrame({
        "traffic_30": chosen[30], "traffic_60": chosen[60],
        "traffic_pair_30": mean[30][:, 1], "traffic_city_30": mean[30][:, 2],
        "traffic_count_60": counts[60][:, 0], "traffic_level": level_30,
    }).astype("float32")[TRAFFIC]


class TrafficGrid:
    """Every 5-minute bucket of the year x every key: sum of log ratios and number of trips."""

    def __init__(self, start, end, zones: pd.DataFrame):
        self.start = np.datetime64(start, "s")
        self.zones = zones
        shape = (int((np.datetime64(end, "s") - self.start) / BUCKET) + 1, n_columns(zones))
        self.sum, self.count = np.zeros(shape), np.zeros(shape, dtype="int32")

    def bucket(self, times) -> np.ndarray:
        return np.floor((np.asarray(times, dtype="datetime64[us]") - self.start) / BUCKET).astype(int)

    def add(self, trips: pd.DataFrame, usual: np.ndarray, at: str = "dropoff") -> None:
        """at='dropoff' is correct: a trip's duration is unknown until it ends. at='pickup' is the leaky version."""
        when = trips["pickup_datetime"].to_numpy()
        if at == "dropoff":
            # TLC times are whole seconds; rounding keeps a trip ending exactly at g out of the window before g
            when = when + (trips["duration_min"].to_numpy(dtype=float) * 60).round().astype("timedelta64[s]")
        y, b = log_ratio(trips, usual), self.bucket(when)
        keep = np.isfinite(y) & (b >= 0) & (b < len(self.sum))
        cols = key_columns(trips["PULocationID"], trips["DOLocationID"], self.zones)[keep]
        y, b = y[keep], b[keep]
        if not len(b):
            return
        lo, n, k = b.min(), b.max() - b.min() + 1, self.sum.shape[1]
        for c in cols.T:
            flat = (b - lo) * k + c
            self.sum[lo:lo + n] += np.bincount(flat, y, n * k).reshape(n, k)
            self.count[lo:lo + n] += np.bincount(flat, minlength=n * k).reshape(n, k).astype("int32")

    def lookup(self, req: pd.DataFrame, include_current: bool = False, lag_buckets: int = 0) -> pd.DataFrame:
        """Features for each request. include_current=True also reads the unfinished bucket (leaky).
        lag_buckets: the newest buckets have not arrived yet (feed is behind); the window still starts at the same time."""
        if not hasattr(self, "_cum"):
            self._cum = [np.concatenate([np.zeros((1, a.shape[1]), a.dtype), a.cumsum(axis=0, dtype=a.dtype)])
                         for a in (self.sum, self.count)]
        end = self.bucket(req["pickup_datetime"]) + int(include_current)   # buckets before `end` are complete
        cols = key_columns(req["PULocationID"], req["DOLocationID"], self.zones)
        s, n = ({w: c[np.maximum(end - min(lag_buckets, k), 0)[:, None], cols] - c[np.maximum(end - k, 0)[:, None], cols] for w, k in WINDOWS.items()}
                for c in self._cum)
        return traffic_features(s, n)


def weather_features(req: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Newest already-published report of the zone's nearest station; missing if older than 3 hours."""
    left = pd.DataFrame({"t": req["pickup_datetime"].to_numpy().astype("datetime64[us]"),
                         "station": ZONE_STATION.reindex(req["PULocationID"]).to_numpy(),
                         "row": np.arange(len(req))}).sort_values("t")
    right = weather.assign(available_at=weather["available_at"].astype("datetime64[us]")).sort_values("available_at")
    m = pd.merge_asof(left, right, left_on="t", right_on="available_at", by="station",
                      tolerance=MAX_WEATHER_AGE).sort_values("row")
    m["weather_age_min"] = (m["t"] - m["observed_at"]).dt.total_seconds() / 60
    return m[WEATHER].astype("float32").reset_index(drop=True)


def build_grid(at: str = "dropoff") -> TrafficGrid:
    p, zones = load_params()["data"], load_zones()
    usual = usual_minutes(load_stats())
    grid = TrafficGrid(f"{p['year']}-01-01", f"{p['year'] + 1}-01-01", zones)
    for m in p["months"]:
        grid.add(pd.read_parquet(TRIPS / f"{m:02d}.parquet"), usual, at)
    return grid


def main() -> None:
    CONTEXT.mkdir(parents=True, exist_ok=True)
    grid, weather = build_grid(), pd.read_parquet(EXTERNAL / "weather.parquet")
    for split in ("train", "val", "test", "replay"):
        req = pd.read_parquet(PROCESSED / f"{split}.parquet")
        out = pd.concat([req, weather_features(req, weather), grid.lookup(req)], axis=1)
        out.to_parquet(CONTEXT / f"{split}.parquet", index=False)
        levels = out["traffic_level"].value_counts(normalize=True).sort_index().round(3).to_dict()
        print(f"  {split}: {len(out):,} rows; weather missing {out['temp_c'].isna().mean():.2%}; traffic level used {levels}")


if __name__ == "__main__":
    main()
