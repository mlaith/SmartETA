"""The replay must feed features identical to offline ones and score each prediction with its true duration."""
import fakeredis
import numpy as np
import pandas as pd
import pytest

from smarteta.context import WEATHER, TrafficGrid
from smarteta.features import fit_pair_stats, usual_minutes
from smarteta.monitoring import make_reference, psi
from smarteta.online import OnlineStore
from smarteta.replay import run
from smarteta.replay_data import add_columns


def test_replay_scores_every_trip_without_skew(zones):
    rng, n = np.random.default_rng(3), 4000
    trips = pd.DataFrame({"pickup_datetime": pd.Timestamp("2024-11-10") + pd.to_timedelta(rng.integers(0, 14400, n), unit="s"),
                          "PULocationID": rng.choice([2, 3, 4], n), "DOLocationID": rng.integers(2, 5, n),
                          "duration_min": rng.integers(120, 3000, n) / 60})
    trips["ended"] = trips["pickup_datetime"] + pd.to_timedelta((trips["duration_min"] * 60).round(), unit="s")
    stats = fit_pair_stats(trips)
    grid = TrafficGrid("2024-11-09", "2024-11-12", zones)
    grid.add(trips, usual_minutes(stats))
    req = add_columns(pd.concat([trips, grid.lookup(trips)], axis=1), zones.set_index("LocationID")["Borough"])
    req[WEATHER] = np.nan
    weather = pd.DataFrame({"station": [], "observed_at": pd.to_datetime([]), "available_at": pd.to_datetime([])})
    data = {"trips": trips.sort_values("ended"), "weather": weather, "requests": req,
            "reference": {"test_mae": 4.0, "columns": make_reference(req.assign(temp_c=np.arange(n)))}}
    store = OnlineStore(fakeredis.FakeRedis(), zones, stats)
    answer = {"eta_minutes": 20.0, "low_minutes": 10.0, "high_minutes": 30.0, "traffic_source": "zone"}
    out = run(store, lambda r: answer, data, "2024-11-10 01:00", "2024-11-10 03:00", per_day=10**6)
    want = req[req["pickup_datetime"].between("2024-11-10 01:00", "2024-11-10 02:59:59")]["duration_min"]
    assert out["predictions"] == len(want) and out["failed"] == 0
    assert out["max_live_vs_offline_feature_gap"] < 1e-5
    assert out["overall"]["mae"] == pytest.approx((want - 20).abs().mean(), abs=1e-3)
    assert out["overall"]["coverage"] == pytest.approx(want.between(10, 30).mean(), abs=1e-3)
    # Second run on the same Redis with the feed down: the first run's traffic must not hide the outage.
    seen = []
    def predict(r):
        seen.append(store.features(r.PULocationID, r.DOLocationID, r.pickup_datetime)["traffic_count_60"])
        return answer
    down = (pd.Timestamp("2024-11-10"), pd.Timestamp("2024-11-11"))
    run(store, predict, data, "2024-11-10 01:00", "2024-11-10 02:00", per_day=2400, outage=down)
    assert seen and max(seen) == 0


def test_psi_flags_only_the_shifted_column():
    rng = np.random.default_rng(0)
    def make(shift): return pd.DataFrame({"traffic_30": rng.normal(shift, 1, 5000), "temp_c": rng.normal(0, 1, 5000),
        "hour": rng.integers(0, 24, 5000), "duration_min": rng.exponential(9, 5000), "pickup_borough": rng.choice(["A", "B"], 5000)})
    out = psi(make(1.0), make_reference(make(0.0)))
    assert out["traffic_30"] > 0.2 and max(v for c, v in out.items() if c != "traffic_30") < 0.05
