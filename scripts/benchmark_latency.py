"""Send N /predict requests to a running SmartETA server and print p50/p95 latency.

Usage:  python scripts/benchmark_latency.py --url http://127.0.0.1:8000 -n 500
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import httpx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("-n", type=int, default=500)
    ap.add_argument("--out", default=None, help="optional JSON file to save results")
    a = ap.parse_args()
    rng = random.Random(0)
    lat = []
    with httpx.Client(base_url=a.url, timeout=10) as c:
        c.get("/health").raise_for_status()
        for _ in range(20):  # warm-up
            c.post("/predict", json={"pickup_zone": 161, "dropoff_zone": 236,
                                     "pickup_datetime": "2024-10-15T08:30:00"})
        for _ in range(a.n):
            body = {"pickup_zone": rng.randint(1, 263), "dropoff_zone": rng.randint(1, 263),
                    "pickup_datetime": f"2024-10-{rng.randint(1, 31):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00"}
            t0 = time.perf_counter()
            r = c.post("/predict", json=body)
            lat.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
    lat.sort()
    res = {"n": a.n, "p50_ms": round(statistics.median(lat), 2),
           "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 2),
           "mean_ms": round(statistics.mean(lat), 2), "url": a.url}
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
