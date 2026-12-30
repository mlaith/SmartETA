"""Simulated production: replay Nov-Dec 2024 through the live system in time order.

Every 5 simulated minutes: (1) trips that just ended update the traffic in Redis, (2) new weather reports are
published, (3) trips starting now are sent to the API, (4) earlier predictions whose trip has ended get their
true duration, which gives the live error. Metrics are served on :8001 for Prometheus.
"""
import argparse
import http.client
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import redis
from prometheus_client import Counter, Gauge, start_http_server
from redis.backoff import ConstantBackoff
from redis.retry import Retry

from smarteta.config import DATA, MODELS
from smarteta.context import TRAFFIC, WEATHER
from smarteta.monitoring import labelled, psi
from smarteta.online import OnlineStore

TICK = pd.Timedelta("5min")
WINDOW = pd.Timedelta("24h")
TRAFFIC_WINDOW = pd.Timedelta("1h")    # the longest traffic window; after a gap, features match offline again once it has passed
DRIFT_WINDOW = pd.Timedelta("7D")      # one day is never distributed like half a year, so it would always alarm
CLOCK = Gauge("smarteta_replay_clock_seconds", "Simulated time (NYC local, as epoch seconds)")
MAE = Gauge("smarteta_live_mae_minutes", "MAE of trips that ended in the last 24 simulated hours", ["borough"])
COVERAGE = Gauge("smarteta_live_interval_coverage", "Share of those trips inside the 80% interval")
REFERENCE = Gauge("smarteta_reference_mae_minutes", "Test MAE the live MAE is compared with")
DRIFT = Gauge("smarteta_drift_psi", "PSI against training data, last 7 simulated days", ["column"])
SKEW = Gauge("smarteta_feature_skew_max", "Largest live-vs-offline feature difference seen so far")
AGE = Gauge("smarteta_traffic_age_seconds", "Simulated time since the newest finished trip")
MISSING = Counter("smarteta_replay_missing_live_data", "Predictions whose live inputs were absent although they exist offline")
FAILED = Counter("smarteta_replay_failed_requests", "Predictions the API did not answer")


class Api:
    def __init__(self, url: str):
        self.host, self.local = urlsplit(url).netloc, threading.local()

    def predict(self, r) -> dict | None:
        body = json.dumps({"pickup_zone": int(r.PULocationID), "dropoff_zone": int(r.DOLocationID),
                           "pickup_datetime": r.pickup_datetime.isoformat()})
        while True:
            conn = getattr(self.local, "conn", None)
            reused = conn is not None
            if not reused:
                conn = self.local.conn = http.client.HTTPConnection(self.host, timeout=10)
            try:
                conn.request("POST", "/predict", body, {"Content-Type": "application/json"})
                response = conn.getresponse()
                data = response.read()
                if response.status == 200:
                    return json.loads(data)
            except (OSError, http.client.HTTPException) as e:
                conn.close()
                self.local.conn = None
                # The server closes idle connections (uvicorn: after 5 s). That is no API failure: resend once on a new one.
                if reused and isinstance(e, ConnectionError):
                    continue
            FAILED.inc()
            return None


def feature_gap(live: dict, r) -> float | None:
    """Largest difference; None if live data is absent, which is an outage and not skew."""
    a = np.array([live[c] for c in TRAFFIC + WEATHER], dtype=float)
    b = np.array([getattr(r, c) for c in TRAFFIC + WEATHER], dtype=float)
    if (np.isnan(a) & ~np.isnan(b)).any():
        return None
    if (~np.isnan(a) & np.isnan(b)).any():
        return float("inf")
    return float(np.nanmax(np.abs(a - b)))


def update_gauges(done: list, start: pd.Timestamp, now: pd.Timestamp, reference: dict) -> None:
    week = pd.DataFrame([d for d in done if d["ended"] >= now - DRIFT_WINDOW])
    recent = week[week["ended"] >= now - WINDOW] if len(week) else week
    if len(recent) < 200:
        return
    score = labelled(recent)
    MAE.labels("all").set(score["mae"])
    COVERAGE.set(score["coverage"])
    for b, g in recent.groupby("pickup_borough"):
        if len(g) >= 20:
            MAE.labels(b).set(labelled(g)["mae"])
    if now - start < DRIFT_WINDOW:
        return
    for c, v in psi(week, reference["columns"]).items():
        DRIFT.labels(c).set(v)


def by_period(done: list, freq: str, reference: dict | None = None) -> list[dict]:
    df, out = pd.DataFrame(done), []
    for start, g in df.groupby(pd.Grouper(key="pickup_datetime", freq=freq, origin="start_day")):
        if len(g):
            out.append({"from": str(start.date()), "n": len(g), **{k: round(v, 3) for k, v in labelled(g).items()}})
            if reference:
                out[-1]["psi"] = {c: round(v, 3) for c, v in psi(g, reference["columns"]).items()}
    return out


def run(store: OnlineStore, predict, data: dict, start, end, per_day: int, tick_seconds: float = 0,
        outage: tuple | None = None) -> dict:
    trips, weather, req, reference = data["trips"], data["weather"], data["requests"], data["reference"]
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    t = req["pickup_datetime"]
    # 01:00-02:00 on 3 Nov happens twice in local time, so "before" is undefined there.
    req = req[(t >= start) & (t < end) & ~t.between("2024-11-03 01:00", "2024-11-03 01:59:59")]
    days = max((end - start) / pd.Timedelta("1D"), 1 / 24)
    req = req.sample(min(len(req), int(per_day * days)), random_state=0).sort_values("pickup_datetime")
    REFERENCE.set(reference["test_mae"])
    ended, avail, picked = (np.asarray(x, dtype="datetime64[us]") for x in
                            (trips["ended"], weather["available_at"], req["pickup_datetime"]))
    rows, reports = list(req.itertuples(index=False)), weather.to_dict("records")

    def between(times, a, b):
        return slice(*np.searchsorted(times, [np.datetime64(a, "us"), np.datetime64(b, "us")]))

    pending, done, worst, failed, missing = [], [], 0.0, 0, 0
    compare_from = start
    store.r.set("replay:marker", 1)       # gone if Redis restarts, which also loses the last hour of traffic
    # Redis may still hold this period from an earlier replay, which would hide an outage.
    first, last = (int(x.timestamp()) // 300 for x in (start - pd.Timedelta("2h"), end))
    store.r.delete(*(f"traffic:{b}" for b in range(first, last + 1)))
    for w in reports[between(avail, start - pd.Timedelta("4h"), start)]:
        store.add_weather(w["station"], w["observed_at"], w["available_at"], w)
    with ThreadPoolExecutor(4) as pool:
        for i, now in enumerate(pd.date_range(start - pd.Timedelta("1h"), end, freq=TICK, inclusive="left")):
            began = time.perf_counter()
            finished = trips.iloc[between(ended, now - TICK, now)]
            down = outage is not None and outage[0] <= now < outage[1]
            if not down:
                store.put_bucket(now - TICK, finished)
            else:
                compare_from = now + TRAFFIC_WINDOW      # live features differ on purpose until the gap has left the window
            if len(finished) and not down:
                AGE.set((now - finished["ended"].iloc[-1]).total_seconds())
            else:
                AGE.inc(TICK.total_seconds())
            for w in reports[between(avail, now, now + TICK)]:
                store.add_weather(w["station"], w["observed_at"], w["available_at"], w)
            done += [p for p in pending if p["ended"] < now]
            pending = [p for p in pending if p["ended"] >= now]
            starting = rows[between(picked, now, now + TICK)]
            for r, answer in zip(starting, pool.map(predict, starting)):
                if answer is None:
                    failed += 1
                    continue
                live = store.features(r.PULocationID, r.DOLocationID, r.pickup_datetime)
                if store.r.set("replay:marker", 1, get=True) is None:
                    compare_from = now + TRAFFIC_WINDOW
                gap = feature_gap(live, r)
                if gap is None:
                    missing += 1
                    MISSING.inc()
                elif now >= compare_from:
                    worst = max(worst, gap)
                pending.append({"pickup_datetime": r.pickup_datetime, "pickup_borough": r.pickup_borough, "hour": r.hour,
                                "ended": r.pickup_datetime + pd.Timedelta(seconds=round(r.duration_min * 60)),
                                "duration_min": r.duration_min, "traffic_30": live["traffic_30"], "temp_c": live["temp_c"],
                                "eta": answer["eta_minutes"], "low": answer["low_minutes"], "high": answer["high_minutes"],
                                "source": answer["traffic_source"]})
            CLOCK.set(now.timestamp())
            SKEW.set(worst)
            if i % 12 == 0:
                update_gauges(done, start, now, reference)
            time.sleep(max(0, tick_seconds - (time.perf_counter() - began)))
    done += pending       # trips still on the road at the end: their labels arrive after the last tick
    all_rows = pd.DataFrame(done)
    return {"start": str(start), "end": str(end), "predictions": len(done), "failed": failed, "missing_live_data": missing,
            "max_live_vs_offline_feature_gap": worst if np.isfinite(worst) else None,   # infinity is not valid JSON
            "reference_test_mae": reference["test_mae"],
            "overall": {k: round(v, 3) for k, v in labelled(all_rows).items()},
            "by_borough": {b: {"n": len(g), **{k: round(v, 3) for k, v in labelled(g).items()}}
                           for b, g in all_rows.groupby("pickup_borough")},
            "traffic_source": all_rows["source"].value_counts().to_dict(), "weeks": by_period(done, "7D", reference), "days": by_period(done, "1D")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-11-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--per-day", type=int, default=1500, help="predictions per simulated day; traffic always uses all trips")
    ap.add_argument("--tick-seconds", type=float, default=0, help="real seconds per 5 simulated minutes; 0 = full speed")
    ap.add_argument("--outage-start", type=pd.Timestamp, help="simulated time at which the traffic feed stops")
    ap.add_argument("--outage-minutes", type=int, default=60)
    a = ap.parse_args()
    outage = (a.outage_start, a.outage_start + pd.Timedelta(minutes=a.outage_minutes)) if a.outage_start else None
    folder = DATA / "replay"
    data = {n: pd.read_parquet(folder / f"{n}.parquet") for n in ("trips", "weather", "requests")}
    data["reference"] = json.loads((folder / "reference.json").read_text())
    model = joblib.load(MODELS / "serving" / "model.joblib")
    # Every write overwrites, so repeating one is safe. Two minutes is enough for a Redis pod to restart.
    client = redis.Redis.from_url(os.environ["REDIS_URL"], socket_timeout=5, socket_connect_timeout=5, retry=Retry(ConstantBackoff(2), 60))
    store = OnlineStore(client, model.zones, model.stats)
    start_http_server(8001)
    print("REPORT " + json.dumps(run(store, Api(os.environ["API_URL"]).predict, data, a.start, a.end, a.per_day, a.tick_seconds, outage)), flush=True)
    time.sleep(15)        # let Prometheus read the final values


if __name__ == "__main__":
    main()
