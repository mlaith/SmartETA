"""Live features in Redis. Same 5-minute sums and the same `traffic_features` function as offline.

traffic:<bucket>    hash, per key column: s<col> = sum of log ratios, n<col> = trips that ended in that bucket
weather:<station>   sorted set of reports, scored by the time they became available
Times are naive NYC local time, as in the TLC data.
"""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import redis

from smarteta.context import MAX_LOG, MAX_WEATHER_AGE, WEATHER, WINDOWS, key_columns, traffic_features
from smarteta.features import usual_minutes
from smarteta.weather import WEATHER_COLUMNS, ZONE_STATION

N_BUCKETS = max(WINDOWS.values())
TTL = 6 * 3600   # wall-clock seconds; old buckets clean themselves up


def seconds(t: datetime) -> int:
    return int(np.datetime64(t, "s").astype("int64"))


class OnlineStore:
    def __init__(self, client: redis.Redis, zones: pd.DataFrame, stats: dict):
        self.r = client
        self.usual = usual_minutes(stats)
        pu, do = np.divmod(np.arange(266 * 266), 266)
        cols = key_columns(pu, do, zones)
        self.pair_col, self.city_col = cols[:, 1].reshape(266, 266), int(cols[0, 2])
        self.station = ZONE_STATION.to_dict()

    def _columns(self, pu: int, do: int) -> list[int]:
        return [pu, int(self.pair_col[pu, do]), self.city_col]

    def add_trip(self, pu: int, do: int, pickup: datetime, dropoff: datetime, pipe=None) -> None:
        """Call when a trip ENDS."""
        usual, actual = self.usual[pu, do, pickup.hour], (dropoff - pickup).total_seconds() / 60
        if not (usual > 0 and 1 <= actual <= 180):      # same validity rule as the offline data
            return
        y, key = float(min(max(math.log(actual / usual), -MAX_LOG), MAX_LOG)), f"traffic:{seconds(dropoff) // 300}"
        p = pipe if pipe is not None else self.r.pipeline(transaction=False)
        for c in self._columns(pu, do):
            p.hincrbyfloat(key, f"s{c}", y)
            p.hincrby(key, f"n{c}", 1)
        p.expire(key, TTL)
        if pipe is None:
            p.execute()

    def add_weather(self, station: str, observed_at: datetime, available_at: datetime, values: dict) -> None:
        report = {"observed": seconds(observed_at), **{c: values[c] for c in WEATHER_COLUMNS if pd.notna(values[c])}}
        self.r.zadd(f"weather:{station}", {json.dumps(report): seconds(available_at)})

    def features(self, pu: int, do: int, t: datetime) -> dict:
        now, cols = seconds(t), self._columns(pu, do)
        g = now // 300                                  # only buckets before this one are complete
        p = self.r.pipeline(transaction=False)
        for b in range(g - N_BUCKETS, g):
            p.hmget(f"traffic:{b}", [f"s{c}" for c in cols] + [f"n{c}" for c in cols])
        p.zrevrangebyscore(f"weather:{self.station[pu]}", now, now - MAX_WEATHER_AGE.total_seconds(), start=0, num=1)
        *buckets, reports = p.execute()
        a = np.array([[float(v or 0) for v in b] for b in buckets])
        live = traffic_features({w: a[-k:, :3].sum(axis=0)[None] for w, k in WINDOWS.items()},
                                {w: a[-k:, 3:].sum(axis=0)[None] for w, k in WINDOWS.items()}).iloc[0].to_dict()
        if reports:
            w = json.loads(reports[0])
            live |= {c: w.get(c, math.nan) for c in WEATHER_COLUMNS}
            live["weather_age_min"] = (now - w["observed"]) / 60
        else:
            live |= dict.fromkeys(WEATHER, math.nan)
        return live
