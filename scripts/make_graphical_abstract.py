"""Draw reports/graphical_abstract.png: one real trip of the replay months and what was known when it was booked.

Run after `dvc repro`; every number in the picture is computed here.
"""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from smarteta.context import log_ratio  # noqa: E402
from smarteta.features import usual_minutes  # noqa: E402

PICKUP, DROPOFF, BOOKED = 161, 132, pd.Timestamp("2024-11-26 17:49:43")       # Midtown Center to JFK
INK, SOFT, SLOW, FAST, BAND = "#191919", "#666666", "#f0702c", "#257de0", "#cfe1f8"

model = joblib.load(ROOT / "models" / "serving" / "model.joblib")
requests = pd.read_parquet(ROOT / "data" / "replay" / "requests.parquet")
trip = requests[(requests["PULocationID"] == PICKUP) & (requests["DOLocationID"] == DROPOFF) & (requests["pickup_datetime"] == BOOKED)]
low, eta, high = (float(v[0]) for v in model.predict_interval(trip.reset_index(drop=True)))
usual = usual_minutes(model.stats)
normal, actual = float(usual[PICKUP, DROPOFF, BOOKED.hour]), float(trip["duration_min"].iloc[0])

# The same rule as the model: trips that ended before the last full 5 minutes.
end = BOOKED.floor("5min")
trips = pd.read_parquet(ROOT / "data" / "replay" / "trips.parquet")
known = trips[(trips["PULocationID"] == PICKUP) & (trips["ended"] >= end - pd.Timedelta("1h")) & (trips["ended"] < end)]
slowness = log_ratio(known, usual)
known, slowness = known[np.isfinite(slowness)], slowness[np.isfinite(slowness)]
recent = np.expm1(slowness[(known["ended"] >= end - pd.Timedelta("30min")).to_numpy()].mean())
assert len(known) == trip["traffic_count_60"].iloc[0] and abs(np.log1p(recent) - trip["traffic_30"].iloc[0]) < 1e-3

fig = plt.figure(figsize=(12, 4.4), dpi=200, facecolor="white")
fig.text(.02, .92, "Trips that have just ended tell the next rider how long theirs will take", fontsize=16, weight="bold", color=INK)

left = fig.add_axes([.02, .16, .35, .56])
left.scatter(known["ended"], slowness, s=9, c=np.where(slowness > 0, SLOW, FAST), alpha=.65, linewidths=0)
left.axhline(0, color=SOFT, ls="--", lw=1)
left.axis("off")
fig.text(.02, .77, f"We know: {len(known)} trips from this\nzone that ended in the last hour", fontsize=11, color=INK)
fig.text(.02, .05, f"Orange: slower than usual (dashed line). Blue: faster.\nLast 30 minutes: {recent:.0%} {'slower' if recent > 0 else 'faster'} on average.",
         fontsize=9.5, color=SOFT)

ax = fig.add_axes([.39, .1, .59, .74])
top = 10 * np.ceil((high + 8) / 10)
ax.set_xlim(-1, top + 2)
ax.set_ylim(0, 10)
ax.axis("off")
ax.plot([0, 0], [0, 10], color=INK, lw=1.8)
ax.text(1, 9.9, f"Booking at {BOOKED:%H:%M},\nMidtown to JFK", va="top", fontsize=11, weight="bold", color=INK)
ax.text(top, 9.9, "We tell the rider: one time and an honest range", va="top", ha="right", fontsize=11, color=INK)
ax.plot([0, top], [3.6, 3.6], color="#e6e6e6", lw=11, solid_capstyle="round")
ax.plot([low, high], [3.6, 3.6], color=BAND, lw=11, solid_capstyle="butt")
ax.plot([normal, normal], [3.1, 6.2], color=SOFT, ls="--", lw=1.2)
ax.text(normal - 1, 6.3, f"Usual\n{normal:.0f} min", ha="right", va="top", fontsize=10.5, color=SOFT)
ax.plot([eta, eta], [2.9, 6.6], color=FAST, lw=3)
ax.text(eta, 6.9, f"SmartETA: {eta:.0f} min", ha="center", fontsize=14, weight="bold", color=INK)
ax.plot(actual, 3.6, "o", color=INK, ms=7)
ax.text(actual + 2, 4.5, f"Really took\n{actual:.0f} min", fontsize=10.5, color=INK)
for m in range(20, int(top) + 1, 20):
    ax.text(m, 2.2, f"{m} min", ha="center", fontsize=9.5, color=SOFT)
ax.text((low + high) / 2, .9, f"80% range: {low:.0f} to {high:.0f} min", ha="center", fontsize=11, color=INK)
car = ax.inset_axes([.05, .37, .1, .22])
car.set_xlim(0, 10)
car.set_ylim(0, 6)
car.set_aspect("equal")
car.axis("off")
car.add_patch(FancyBboxPatch((2.6, 3), 4.6, 2, boxstyle="round,pad=.1,rounding_size=.5", fc="#d6e8fb", ec=INK, lw=1))
car.add_patch(FancyBboxPatch((.6, 1.2), 8.8, 2, boxstyle="round,pad=.1,rounding_size=.5", fc="#f5b800", ec=INK, lw=1))
for x in (2.6, 7.4):
    car.add_patch(Circle((x, 1.1), 1, fc=INK))
fig.savefig(ROOT / "reports" / "graphical_abstract.png", facecolor="white")
print(f"{len(known)} trips, {recent:.1%}, usual {normal:.1f}, eta {eta:.1f} ({low:.1f} to {high:.1f}), took {actual:.1f}")
