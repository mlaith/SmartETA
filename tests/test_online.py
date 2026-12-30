"""Training-serving skew check: Redis features must equal the offline ones for the same request."""
import fakeredis
import numpy as np
import pandas as pd

from smarteta.context import TRAFFIC, WEATHER, TrafficGrid, weather_features
from smarteta.features import fit_pair_stats, usual_minutes
from smarteta.online import OnlineStore


def test_online_equals_offline(zones):
    rng, n = np.random.default_rng(1), 3000
    trips = pd.DataFrame({"pickup_datetime": pd.Timestamp("2024-03-01") + pd.to_timedelta(rng.integers(0, 43200, n), unit="s"),
                          "PULocationID": rng.choice([2, 3, 4], n, p=[.02, .95, .03]), "DOLocationID": rng.integers(2, 5, n),
                          "duration_min": rng.integers(120, 3000, n) / 60})
    weather = pd.DataFrame({"station": "NYC", "observed_at": pd.date_range("2024-02-29 23:51", periods=6, freq="h"),
                            "temp_c": [1., 2, np.nan, 4, 5, 6], "wind_ms": 3.0, "visibility_km": 16.0, "precip_mm": 0.2})
    weather["available_at"] = weather["observed_at"] + pd.Timedelta("10min")
    stats = fit_pair_stats(trips)
    grid = TrafficGrid("2024-02-29", "2024-03-03", zones)
    grid.add(trips, usual_minutes(stats))
    store = OnlineStore(fakeredis.FakeRedis(), zones, stats)
    store.station = dict.fromkeys(range(1, 264), "NYC")
    ended = trips["pickup_datetime"] + pd.to_timedelta((trips["duration_min"] * 60).round(), unit="s")
    for start, group in trips.groupby(ended.dt.floor("5min")):
        store.put_bucket(start, group)
        store.put_bucket(start, group)          # a retry must not count trips twice
    for w in weather.to_dict("records"):
        store.add_weather(w["station"], w["observed_at"], w["available_at"], w)

    req = trips.sample(200, random_state=2).reset_index(drop=True)
    traffic = grid.lookup(req)
    import smarteta.context as context
    original, context.ZONE_STATION = context.ZONE_STATION, pd.Series("NYC", index=range(1, 264))
    try:
        wx = weather_features(req, weather)
    finally:
        context.ZONE_STATION = original
    online = pd.DataFrame([store.features(r.PULocationID, r.DOLocationID, r.pickup_datetime) for r in req.itertuples()])
    pd.testing.assert_frame_equal(online[TRAFFIC].astype("float32"), traffic, atol=1e-5)
    pd.testing.assert_frame_equal(online[WEATHER].astype("float32"), wx, atol=1e-4)
    assert set(traffic["traffic_level"]) >= {0.0, 1.0} and wx["temp_c"].isna().any() and wx["temp_c"].notna().any()
