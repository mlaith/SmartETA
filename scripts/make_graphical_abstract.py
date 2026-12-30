"""Draw reports/graphical_abstract.png from the real results in reports/results.csv."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

TEXT, TEXT2, BLUE, BLUE_LIGHT, GRID = "#191919", "#666666", "#257de0", "#b9d6f7", "#e6e6e6"
res = pd.read_csv("reports/results.csv").sort_values("test_mae", ascending=False)
labels = {"global_median": "Global median", "pair_hour_median": "Pair × hour median",
          "ridge": "Ridge", "lightgbm": "LightGBM", "lightgbm_weather": "+ weather",
          "lightgbm_traffic": "+ traffic", "lightgbm_weather_traffic": "+ both"}

fig = plt.figure(figsize=(13, 4.6), dpi=200)
fig.patch.set_facecolor("white")
fig.text(0.5, 0.95, "SmartETA: trip duration at booking time for NYC yellow taxis",
         ha="center", fontsize=14, weight="bold", color=TEXT)


def box(ax, x, y, w, h, title, body, fc="#f4f8fd"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                                fc=fc, ec=BLUE, lw=1.2))
    ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=9.5, weight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.17, body, ha="center", va="top", fontsize=8, color=TEXT2, linespacing=1.35)


# Panel 1: problem
a1 = fig.add_axes([0.01, 0.08, 0.22, 0.78]); a1.axis("off"); a1.set_xlim(0, 1); a1.set_ylim(0, 1)
a1.text(0.5, 0.97, "1  Problem", ha="center", fontsize=11, weight="bold", color=BLUE)
box(a1, 0.05, 0.47, 0.9, 0.42, "Booking request (only inputs)",
    "pickup zone (1–263)\ndropoff zone (1–263)\nplanned pickup time")
a1.annotate("", xy=(0.5, 0.33), xytext=(0.5, 0.46), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5))
box(a1, 0.05, 0.03, 0.9, 0.29, "Predicted duration (minutes)",
    "no distance, fare or dropoff time:\nthose are only known after the trip")

# Panel 2: pipeline
a2 = fig.add_axes([0.25, 0.08, 0.44, 0.78]); a2.axis("off"); a2.set_xlim(0, 1); a2.set_ylim(0, 1)
a2.text(0.5, 0.97, "2  Pipeline (Stage 1, runs end to end)", ha="center", fontsize=11, weight="bold", color=BLUE)
steps = [("Ingest", "TLC 2024 Jan–Oct\n33.9M trips"), ("Validate", "zones, month,\n1–180 min\n97.8% kept"),
         ("Sample + split", "2.0M trips\ntrain Jan–Jun\nval Jul–Aug\ntest Sep–Oct"),
         ("Features", "time, zones,\nboroughs, train-\nonly pair medians"),
         ("Train + track", "4 models,\nMLflow runs"), ("Serve", "FastAPI, Docker\nPOST /predict")]
for i, (t, b) in enumerate(steps):
    col, row = i % 3, i // 3
    x, y = 0.02 + col * 0.34, 0.52 - row * 0.5
    box(a2, x, y, 0.27, 0.38, t, b)
    if col < 2:
        a2.annotate("", xy=(x + 0.34, y + 0.19), xytext=(x + 0.27, y + 0.19),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2))
a2.annotate("", xy=(0.155, 0.40), xytext=(0.835, 0.52), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0,
            connectionstyle="arc3,rad=-0.15"))
a2.text(0.5, -0.02, "versioned with DVC · tested with pytest · GitHub Actions CI", ha="center",
        fontsize=8, color=TEXT2, style="italic")

# Panel 3: outcome (real numbers)
a3 = fig.add_axes([0.82, 0.2, 0.16, 0.58])
names = [labels[m] for m in res["model"]]
colors = [BLUE if m == "lightgbm_traffic" else BLUE_LIGHT for m in res["model"]]
bars = a3.barh(names, res["test_mae"], color=colors, height=0.6)
for b, v in zip(bars, res["test_mae"]):
    a3.text(v + 0.15, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5, color=TEXT)
a3.set_xlim(0, res["test_mae"].max() * 1.2)
a3.set_xlabel("Test MAE, minutes (Sep–Oct)", fontsize=8, color=TEXT2)
a3.tick_params(labelsize=8, colors=TEXT2, length=0)
for s in a3.spines.values():
    s.set_visible(False)
a3.xaxis.grid(True, color=GRID, lw=0.8); a3.set_axisbelow(True)
fig.text(0.86, 0.835, "3  Result so far", ha="center", fontsize=11, weight="bold", color=BLUE)
fig.text(0.86, 0.80, "lower is better · 400k test trips", ha="center", fontsize=8, color=TEXT2)
fig.text(0.86, 0.015, "Next (Stage 2): weather, traffic,\nreplay, monitoring, K3s",
         ha="center", fontsize=8, color=TEXT2)
fig.savefig("reports/graphical_abstract.png", dpi=200, facecolor="white")
print("saved reports/graphical_abstract.png")
