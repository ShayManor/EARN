"""README figure: Spot oval, training lap 6, seed 42. EARN completes; DFLF, CHEQ and IBRL leave the corridor."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke

ROOT = Path(__file__).resolve().parents[2]
OVAL = ROOT / "results/spot_oval_real"
LAP = 6
CORRIDOR_M = 0.42
OUT = Path(sys.argv[1]) / "earn_lap6_trace.png"

EARN = "#1f5fbf"  # same palette as experiments_figures.py
BASELINES = {"dflf": ("DFLF", "#e0662e", (14, 4), "left"), "cheq": ("CHEQ", "#1a9e77", (-14, 0), "right"),
             "ibrl": ("IBRL", "#7b5ea7", (-12, 8), "right")}
INK, MUTED = "#212529", "#868E96"


def lap_xy(method):
    rows = [json.loads(l) for l in open(OVAL / f"raw/runs/{method}_seed42/telemetry.jsonl")]
    rows = [r for r in rows if r["lap"] == LAP]
    return np.array([[-r["y"], r["x"]] for r in rows]), bool(rows[-1]["crashed"])  # rotated to landscape


nodes = json.load(open(OVAL / "track/figure8_spline.json"))["nodes"]
x0, y0, psi = (np.array([n[k] for n in nodes] + [nodes[0][k]]) for k in ("x", "y", "psi"))
cx, cy, psi = -y0, x0, psi + np.pi / 2  # rotated to landscape
nx, ny = -np.sin(psi), np.cos(psi)

plt.rcParams.update({"font.family": "Helvetica", "font.size": 13})
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
ax.fill(np.r_[cx + CORRIDOR_M * nx, (cx - CORRIDOR_M * nx)[::-1]],
        np.r_[cy + CORRIDOR_M * ny, (cy - CORRIDOR_M * ny)[::-1]], color="#F1F3F5", lw=0)
for sgn in (1, -1):
    ax.plot(cx + sgn * CORRIDOR_M * nx, cy + sgn * CORRIDOR_M * ny, color="#ADB5BD", lw=1.0)
ax.plot(cx, cy, color="#CED4DA", lw=1.0, ls=(0, (4, 4)))

halo = [withStroke(linewidth=4, foreground="white")]
for m, (name, col, off, ha) in BASELINES.items():
    xy, crashed = lap_xy(m)
    assert crashed, m
    ax.plot(xy[:, 0], xy[:, 1], color=col, lw=2.4, solid_capstyle="round", zorder=3)
    ax.scatter(*xy[-1], marker="X", s=150, color=col, edgecolor="white", linewidth=1.2, zorder=5)
    ax.annotate(name, xy[-1], xytext=off, textcoords="offset points", ha=ha, va="center",
                color=col, fontweight="bold", path_effects=halo, zorder=7)
    print(name, "crash at", xy[-1])

xy, crashed = lap_xy("ours")
assert not crashed
ax.plot(*np.r_[xy, xy[:1]].T, color=EARN, lw=3.2, solid_capstyle="round", zorder=4)
ax.scatter(cx[0], cy[0], s=70, color=INK, zorder=6)
ax.annotate("start", (cx[0], cy[0]), xytext=(-12, 6), textcoords="offset points", ha="right", va="bottom",
            color=MUTED, path_effects=halo)
i = len(xy) // 2
ax.annotate("", xy[i + 6], xy[i - 6], arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.9", color=EARN, lw=0), zorder=6)
ax.annotate("EARN", xy[i], xytext=(0, -44), textcoords="offset points", ha="center", va="top",
            color=EARN, fontweight="bold", fontsize=15, path_effects=halo)
ax.text(cx.max() + 0.05, cy.min() - CORRIDOR_M, "\u00b142 cm corridor", color=MUTED, ha="right", va="top", fontsize=11)
ax.set_title("Spot, training lap 6: EARN finishes the lap; DFLF, CHEQ and IBRL leave the corridor",
             color=INK, fontsize=15, loc="left", pad=14)

ax.set_aspect("equal")
ax.axis("off")
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
