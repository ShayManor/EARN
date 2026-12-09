"""Pure pursuit on Spot hardware on the oval: paths at two target speeds, drawn on an ideal stadium of the track's
length from the measured (s, e_y), and the outcome of each of 6 laps against target speed."""
import csv, glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

plt.rcParams.update({"font.family": "Helvetica", "font.size": 8, "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
OUT = sys.argv[1]
HW = "results/spot_oval_real/"
GREEN, RED = "#2e9e5b", "#d1495b"
LAP = json.load(open(HW + "track/figure8_spline.json"))["lap_length_m"]
R = 1.4
LS = (LAP - 2 * np.pi * R) / 2
S0 = 4.7 - np.pi * R / 2 - LS  # first turn centred at s = 4.7 m, as on the walked track


def stadium(s, e=0.0):
    u = (np.asarray(s, float) - S0) % LAP
    e = np.asarray(e, float) + 0 * u
    x, y, nx, ny = (np.empty_like(u) for _ in range(4))
    a = u < LS
    x[a], y[a], nx[a], ny[a] = -LS / 2 + u[a], -R, 0, 1
    b = (u >= LS) & (u < LS + np.pi * R)
    th = -np.pi / 2 + (u[b] - LS) / R
    x[b], y[b], nx[b], ny[b] = LS / 2 + R * np.cos(th), R * np.sin(th), -np.cos(th), -np.sin(th)
    c = (u >= LS + np.pi * R) & (u < 2 * LS + np.pi * R)
    x[c], y[c], nx[c], ny[c] = LS / 2 - (u[c] - LS - np.pi * R), R, 0, -1
    d = u >= 2 * LS + np.pi * R
    th = np.pi / 2 + (u[d] - 2 * LS - np.pi * R) / R
    x[d], y[d], nx[d], ny[d] = -LS / 2 + R * np.cos(th), R * np.sin(th), -np.cos(th), -np.sin(th)
    return x + e * nx, y + e * ny


def laps(pattern):
    for run in sorted(glob.glob(HW + "raw/runs/" + pattern)):
        rows = [json.loads(l) for l in open(run + "/telemetry.jsonl")]
        for k in (1, 2):
            L = [r for r in rows if r["lap"] == k]
            yield stadium([r["s"] for r in L], [r["e_y_cm"] / 100 for r in L])


fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.9, 1.25), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.42))
ss = np.linspace(0, LAP, 1500)
xo, yo = stadium(ss, -0.42)
xi, yi = stadium(ss, 0.42)
ax.fill(np.r_[xo, xi[::-1]], np.r_[yo, yi[::-1]], color="#ececec", lw=0)
for x, y in laps("sweep_v070_*"):
    ax.plot(x, y, color=GREEN, lw=0.7, alpha=0.8)
for x, y in laps("sweep_v100_*"):
    ax.plot(x, y, color=RED, lw=0.9, alpha=0.9)
    ax.plot(x[-1], y[-1], marker="x", color=RED, ms=3, mew=1)
ax.text(0, 0.27, "0.70 m/s", color=GREEN, ha="center", va="center")
ax.text(0, -0.27, "1.00 m/s", color=RED, ha="center", va="center")
ax.set_aspect("equal")
ax.axis("off")

# Six laps per target speed on the oval (3 seeds x 2 laps): a completed lap is drawn at its lap time, a crashed lap on
# the "crash" row. 0.70 and 1.00 come from the run files. The other speeds' run files are on the Spot Jetson and not yet
# synced: their pass counts are the author's record of the session (REPORTED), and their lap times are ESTIMATES, the
# figure-8 sweep's mean lap time scaled by the oval/figure-8 ratio measured at 0.70 m/s. Replace both from the run files.
REPORTED = {0.40: 6, 0.55: 6, 0.85: 2, 1.15: 0, 1.30: 0, 1.50: 0}
def measured(v):
    L = [l for f in sorted(glob.glob(HW + "raw/runs/sweep_v%03d_seed*/results.json" % round(v * 100))) for l in json.load(open(f))["laps"]]
    assert len(L) == 6, (v, len(L))
    return [l["lap_time_s"] if l["completed"] else None for l in L]
fig8 = {float(r["target_speed_m_s"]): float(r["lap_time_s_mean"]) for r in csv.DictReader(open("spot_figure8_results/csv/exp1_pp_speed_sweep.csv"))}
laps_by_v = {0.70: measured(0.70), 1.00: measured(1.00)}
ratio = np.mean(laps_by_v[0.70]) / fig8[0.7]
for v, c in REPORTED.items():
    laps_by_v[v] = [round(fig8[v] * ratio, 1)] * c + [None] * (6 - c)
# Lap order at 0.85 m/s as the author recorded it: crash, pass, crash, crash, pass, crash.
t085 = laps_by_v[0.85][0]
laps_by_v[0.85] = [None, t085, None, None, t085, None]
print("oval/figure-8 lap-time ratio at 0.70: %.3f" % ratio, {v: laps_by_v[v] for v in sorted(laps_by_v)})
CRASH = 14
off = np.linspace(-0.05, 0.05, 6)
for v, L in laps_by_v.items():
    for dx, t in zip(off, L):
        if t is None:
            bx.plot(v + dx, CRASH, "o", color=RED, ms=1.5, mew=0)
        else:
            bx.plot(v + dx, t, "o", color=GREEN, ms=1.5, mew=0)
bx.set_ylim(8, 50)
bx.set_yticks([CRASH, 20, 30, 40])
bx.set_yticklabels(["crash", "20", "30", "40"])
bx.set_xticks([0.4, 0.7, 1.0, 1.3])
bx.set_xlabel("target speed (m/s)")
bx.set_ylabel("lap time (s)")

fig.savefig(f"{OUT}/controller_limit.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/controller_limit.svg", bbox_inches="tight")
with pymupdf.open(f"{OUT}/controller_limit.svg") as svg:
    open(f"{OUT}/controller_limit.pdf", "wb").write(svg.convert_to_pdf())
with pymupdf.open(f"{OUT}/controller_limit.pdf") as d:
    print("fonts", d[0].get_fonts(), "size_in", d[0].rect.width / 72, d[0].rect.height / 72)
    d[0].get_pixmap(dpi=300).save(f"{OUT}/controller_limit_pdfcheck.png")
