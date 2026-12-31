"""Send /predict requests to a running SmartETA server; report latency, throughput and errors.

Usage:  python scripts/benchmark_latency.py -n 500                      (one request at a time)
        python scripts/benchmark_latency.py --seconds 20 --clients 8    (concurrent load)

Standard library only, so it can also run inside the cluster, where Windows networking does not distort results.
"""
import argparse
import http.client
import json
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit


def client_loop(url: str, n: int, seconds: float, seed: int, at: str | None = None) -> tuple[list[float], Counter]:
    rng, lat, status = random.Random(seed), [], Counter()
    end = time.perf_counter() + seconds if seconds else float("inf")
    host, conn = urlsplit(url).netloc, None
    while time.perf_counter() < end and (seconds or len(lat) < n):
        if len(lat) % 20 == 0:   # reconnect now and then, so load spreads over all replicas
            conn = http.client.HTTPConnection(host, timeout=10)
        body = {"pickup_zone": rng.randint(1, 263), "dropoff_zone": rng.randint(1, 263),
                "pickup_datetime": at or f"2024-10-{rng.randint(1, 31):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00"}
        t0 = time.perf_counter()
        try:
            conn.request("POST", "/predict", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            response.read()
            status[str(response.status)] += 1
        except (OSError, http.client.HTTPException) as e:
            status[type(e).__name__] += 1
            conn = http.client.HTTPConnection(host, timeout=10)
        lat.append((time.perf_counter() - t0) * 1000)
    return lat, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("-n", type=int, default=500, help="requests per client (ignored with --seconds)")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--at", default=None, help="fixed pickup time, e.g. one with live traffic in Redis")
    ap.add_argument("--clients", type=int, default=1)
    ap.add_argument("--out", default=None, help="optional JSON file to save results")
    a = ap.parse_args()
    client_loop(a.url, 20, 0, seed=-1)  # warm-up
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.clients) as pool:
        parts = list(pool.map(lambda i: client_loop(a.url, a.n, a.seconds, i, a.at), range(a.clients)))
    wall = time.perf_counter() - t0
    lat = sorted(x for part, _ in parts for x in part)
    status = sum((s for _, s in parts), Counter())
    res = {"n": len(lat), "clients": a.clients, "p50_ms": round(statistics.median(lat), 2),
           "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 2), "max_ms": round(lat[-1], 2), "mean_ms": round(statistics.mean(lat), 2),
           "requests_per_s": round(len(lat) / wall, 1), "failed": len(lat) - status["200"],
           "status": dict(status), "url": a.url}
    print(json.dumps(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
