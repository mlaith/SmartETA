"""The replay must feed features identical to offline ones and score each prediction with its true duration."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import fakeredis
import numpy as np
import pandas as pd
import pytest
from prometheus_client import REGISTRY

from smarteta.context import WEATHER, TrafficGrid
from smarteta.features import fit_pair_stats, usual_minutes
from smarteta.monitoring import make_reference, psi
from smarteta.online import OnlineStore
from smarteta.replay import FAILED, Api, run, update_gauges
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
    assert out["missing_live_data"] == 0

    # Redis restarts empty at 01:30: predictions are counted as missing live data, not as training-serving skew.
    late = []
    def restart(r):
        if r.pickup_datetime >= pd.Timestamp("2024-11-10 01:30") and not late:
            late.append(r)
            store.r.flushall()
        return answer
    out = run(store, restart, data, "2024-11-10 01:00", "2024-11-10 03:00", per_day=10**6)
    assert late and out["missing_live_data"] > 0 and out["max_live_vs_offline_feature_gap"] < 1e-5

    # Second run on the same Redis with the feed down: the first run's traffic must not hide the outage.
    seen = []
    def predict(r):
        seen.append(store.features(r.PULocationID, r.DOLocationID, r.pickup_datetime)["traffic_count_60"])
        return answer
    down = (pd.Timestamp("2024-11-10"), pd.Timestamp("2024-11-11"))
    out = run(store, predict, data, "2024-11-10 01:00", "2024-11-10 02:00", per_day=2400, outage=down)
    assert seen and max(seen) == 0
    assert out["max_live_vs_offline_feature_gap"] == 0          # an outage is not skew


def test_idle_connection_closed_by_the_server_is_not_a_failed_prediction():
    class Handler(BaseHTTPRequestHandler):
        protocol_version, timeout = "HTTP/1.1", 0.2        # closes connections that are idle for 0.2 s

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args): pass

    trip = SimpleNamespace(PULocationID=3, DOLocationID=4, pickup_datetime=pd.Timestamp("2024-11-10"))
    before = FAILED._value.get()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        api = Api(f"http://127.0.0.1:{server.server_port}")
        assert api.predict(trip) == {}
        time.sleep(0.6)
        assert api.predict(trip) == {} and FAILED._value.get() == before
        server.shutdown()
    api.local.conn = None
    assert api.predict(trip) is None and FAILED._value.get() == before + 1      # a server that is down still counts


def test_drift_waits_for_a_full_window():
    start, n = pd.Timestamp("2024-11-01"), 300
    def make(ended): return pd.DataFrame({"ended": ended, "pickup_borough": "A", "hour": 3, "traffic_30": 0.0, "temp_c": 5.0,
                                          "duration_min": 10.0, "eta": 11.0, "low": 5.0, "high": 15.0}, index=range(n))
    reference = {"columns": make_reference(make(start))}
    def drift(): return REGISTRY.get_sample_value("smarteta_drift_psi", {"column": "hour"})
    before = drift()
    update_gauges(make(start + pd.Timedelta("1D")).to_dict("records"), start, start + pd.Timedelta("1D"), reference)
    assert drift() == before and REGISTRY.get_sample_value("smarteta_live_mae_minutes", {"borough": "all"}) == 1.0
    update_gauges(make(start + pd.Timedelta("7D")).to_dict("records"), start, start + pd.Timedelta("7D"), reference)
    assert drift() is not None


def test_psi_flags_only_the_shifted_column():
    rng = np.random.default_rng(0)
    def make(shift): return pd.DataFrame({"traffic_30": rng.normal(shift, 1, 5000), "temp_c": rng.normal(0, 1, 5000),
        "hour": rng.integers(0, 24, 5000), "duration_min": rng.exponential(9, 5000), "pickup_borough": rng.choice(["A", "B"], 5000)})
    out = psi(make(1.0), make_reference(make(0.0)))
    assert out["traffic_30"] > 0.2 and max(v for c, v in out.items() if c != "traffic_30") < 0.05
