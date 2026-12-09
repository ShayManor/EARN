"""Analysis and Discussion figures (paper versions), seeds 100-104: one-setting sweeps, authority and failed laps in training, authority per rule."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import pymupdf

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
OUT = sys.argv[1]
SEEDS = range(100, 105)
DOMS = [("Spot", "#2e8b57", "results/showcase/spot/oval_v070_base/ours_r3_seed{}.json", "results/showcase/spot/oval_v070_abl/{}_seed{}.json", "results/showcase/spot/oval_v070_base/prior_seed{}.json"),
        ("Drone", "#1f5fbf", "results/showcase/drone/laps300/ours_hw_seed{}.json", "results/showcase/drone/laps300/{}_seed{}.json", "results/showcase/drone/laps300/prior_seed{}.json"),
        ("Arm", "#c0392b", "results/showcase/arm/heldout_S1_v15_400/ours_gs8_seed{}.json", "results/showcase/arm/ablation_S1_400/{}_seed{}.json", "results/showcase/arm/heldout_S1_v15_400/prior_seed{}.json")]
SWEEPS = [("Hand-over", [("abl_ramp1_nogate", "none"), ("abl_nogate", "ramp"), ("BASE", "ramp +\nstep down")]),
          ("Laps to full authority, $K$", [("abl_ramp5", "5"), ("BASE", "15"), ("abl_ramp30", "30"), ("abl_ramp60", "60")]),
          ("Controller-only laps, $W$", [("BASE", "3"), ("abl_warm10", "10"), ("abl_warm25", "25")]),
          ("Hidden units", [("abl_h64", "64"), ("BASE", "128"), ("abl_h256", "256")])]
CURVES = [("BASE", "EARN ($K=15$)", "#1f5fbf"), ("abl_ramp5", "$K=5$", "#e08a1e"), ("abl_nogate", "No step down", "#888888")]


def last_eval(r):
    ev = r["evals"]
    return ev["final"] if "final" in ev else ev[sorted(ev, key=int)[-1]]


def load(base, abl, k):
    return [json.load(open(base.format(s) if k == "BASE" else abl.format(k, s))) for s in SEEDS]


SMOOTH = 20


def tint(c, a=0.35):
    """Opaque blend with white: MuPDF drops SVG alpha."""
    return tuple(1 - a * (1 - v) for v in mc.to_rgb(c))


def save(fig, name, tight=True):
    bb = "tight" if tight else None
    fig.savefig(f"{OUT}/{name}.png", dpi=220, bbox_inches=bb)
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches=bb)
    with pymupdf.open(f"{OUT}/{name}.svg") as svg:
        open(f"{OUT}/{name}.pdf", "wb").write(svg.convert_to_pdf())
    with pymupdf.open(f"{OUT}/{name}.pdf") as d:
        print(name, "fonts", d[0].get_fonts(), "size in", round(d[0].rect.width / 72, 2), round(d[0].rect.height / 72, 2))
        d[0].get_pixmap(dpi=200).save(f"{OUT}/{name}_pdfcheck.png")


def series(r, by_time):
    """Authority and failed-lap indicator per training lap; x is the lap, or track minutes with the 30 s reset after each failed lap."""
    L = [l for l in r["laps"] if l.get("label") != "eval"]
    al, cr = np.array([l["mean_authority"] for l in L]), np.array([1.0 - float(l["completed"]) for l in L])
    if not by_time:
        return np.arange(len(L)) + 1.0, al, cr
    t = np.array([l["time_s"] for l in L])
    return np.cumsum(t + 30.0 * cr) / 60.0, al, cr


def smooth(x, y, grid, width):
    """Mean of y over the trailing window of `width` in x, at each grid point."""
    return np.array([y[(x > g - width) & (x <= g)].mean() if ((x > g - width) & (x <= g)).any() else np.nan for g in grid])


data = {}
for dom, col, base, abl, prior in DOMS:
    keys = {k for _, vs in SWEEPS for k, _ in vs}
    runs = {k: load(base, abl, k) for k in keys}
    ctrl = float(np.mean([l["lap_time_s"] for s in SEEDS for l in last_eval(json.load(open(prior.format(s))))]))
    fail = 2.0 * max(l["lap_time_s"] for rs in runs.values() for r in rs for l in last_eval(r) if l["completed"])
    data[dom] = (col, runs, ctrl, fail)

# Figure 1: one setting changed at a time.
fig, top = plt.subplots(2, 2, figsize=(3.4, 3.2), sharey=True)
top = top.ravel()
for di, (dom, (col, runs, ctrl, fail)) in enumerate(data.items()):
    for ax, (title, vs) in zip(top, SWEEPS):
        off, means = (di - (len(data) - 1) / 2) * 0.16, []
        for x, (k, _) in enumerate(vs):
            lap = np.array([np.mean([l["lap_time_s"] if l["completed"] else fail for l in last_eval(r)]) for r in runs[k]])
            ax.scatter(np.full(len(lap), x) + off, ctrl / lap, s=4, color=tint(col), lw=0, zorder=2)
            means.append(ctrl / lap.mean())
            print(dom, title, k, "speed", round(means[-1], 2), "done", sum(l["completed"] for r in runs[k] for l in last_eval(r)), "crashes", np.mean([r["training_crashes"] for r in runs[k]]))
        ax.plot(np.arange(len(vs)) + off, means, "-o", color=col, ms=3, lw=1.0, zorder=3)
        base_x = [k for k, _ in vs].index("BASE")
        ax.axvspan(base_x - 0.4, base_x + 0.4, color="#f0f0f0", zorder=0, lw=0)
        ax.axhline(1.0, color="#bbbbbb", lw=0.7, zorder=1)
        ax.set_xticks(range(len(vs))); ax.set_xticklabels([n for _, n in vs]); ax.set_xlim(-0.5, len(vs) - 0.5)
        ax.set_xlabel(title); ax.set_ylim(0, 3)
top[0].set_ylabel("Speed relative to controller"); top[2].set_ylabel("Speed relative to controller")
hs = [plt.Line2D([], [], color=c, marker="o", ms=3, lw=1.0) for c, *_ in data.values()] + [plt.Rectangle((0, 0), 1, 1, color="#e4e4e4")]
fig.legend(hs, list(data) + ["Setting used by EARN"], loc="upper center", ncol=len(hs), frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=7, columnspacing=1.0, handlelength=1.4, handletextpad=0.4)
fig.tight_layout()
save(fig, "ablations")

# Figure 2: authority and crashes per lap through training, one row per robot.
BY_TIME = {"Spot": (False, None, 10, "Training lap")}
shown = {d: v for d, v in data.items() if d != "Spot"}  # Spot's three curves coincide; the text says so
fig, axes = plt.subplots(len(shown), 2, figsize=(3.4, 1.4 * len(shown)), squeeze=False)
for row, (dom, (_, runs, _, _)) in zip(axes, shown.items()):
    by_time, end, width, xlabel = BY_TIME.get(dom, (False, None, SMOOTH, "Training lap"))
    for k, name, c in CURVES:
        S = [series(r, by_time) for r in runs[k]]
        grid = np.linspace(0, end if by_time else max(s[0][-1] for s in S), 200)
        for ax, j in zip(row, (1, 2)):
            y = np.nanmean([smooth(s[0], s[j], grid, width) for s in S], axis=0)
            ax.plot(grid, y, color=c, lw=1.0, label=name)
    row[1].axhline(1 / 3, color="#999999", lw=0.6, zorder=0)  # solid: MuPDF drops SVG dashes
    row[1].set_yticks([0, 1 / 3, 2 / 3, 1]); row[1].set_yticklabels(["0", "1/3", "2/3", "1"])
    row[0].set_ylabel(f"{dom}\nAuthority"); row[1].set_ylabel("Laps failed (fraction)")
    for ax in row:
        ax.set_ylim(-0.03, 1.05); ax.set_xlabel(xlabel)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=7, columnspacing=1.0, handlelength=1.4)
fig.tight_layout()
save(fig, "authority_drift")

# Figure 3 (Discussion draft): authority through training under the three authority rules.
RULES = [("BASE", "Lap outcomes (EARN)", "#1f5fbf"), ("abl_uncgate_rel", "Critic spread, normalized", "#c0392b"), ("abl_uncgate", "Critic spread, CHEQ thresholds", "#e08a1e")]
UNC = {"Spot": "results/showcase/spot/oval_v070_unc/{}_seed{}.json", "Drone": "results/showcase/drone/laps300/{}_seed{}.json", "Arm": "results/showcase/arm/ablation_S1_400_unc/{}_seed{}.json"}
# Three robots by two columns at column width, the panel size of experiments_figures.py: evaluation speed against training crashes, and authority through training.
COLW, PW, PH, left, gx, gy, bottom, top = 3.45, 1.19, 0.95, 0.52, 0.45, 0.5, 0.36, 0.62
H = bottom + 3 * PH + 2 * gy + top
with plt.rc_context({"font.size": 8}):
    fig = plt.figure(figsize=(COLW, H))
    axes = [[fig.add_axes([(left + c * (PW + gx)) / COLW, (bottom + (2 - r) * (PH + gy)) / H, PW / COLW, PH / H]) for c in range(2)] for r in range(3)]
    for (sc, au), (dom, _, base, _, prior) in zip(axes, DOMS):
        runs = {k: load(base, UNC[dom], k) for k, _, _ in RULES}
        ctrl = float(np.mean([l["lap_time_s"] for s in SEEDS for l in last_eval(json.load(open(prior.format(s))))]))
        fail = 2.0 * max(l["lap_time_s"] for rs in runs.values() for r in rs for l in last_eval(r) if l["completed"])
        sc.axhline(1.0, color="#bbbbbb", lw=0.7, zorder=1)
        by_time, end, width, xlabel = BY_TIME.get(dom, (False, None, SMOOTH, "Training lap"))
        for k, name, c in RULES:
            lap = np.array([np.mean([l["lap_time_s"] if l["completed"] else fail for l in last_eval(r)]) for r in runs[k]])
            cr = np.array([r["training_crashes"] for r in runs[k]], dtype=float)
            sc.scatter(cr, ctrl / lap, s=9, color=tint(c), lw=0, zorder=2)
            sc.scatter(cr.mean(), ctrl / lap.mean(), s=60 if k == "BASE" else 34, color=c, edgecolor="white", linewidth=0.6, zorder=4)
            S = [series(r, by_time) for r in runs[k]]
            grid = np.linspace(0, end if by_time else max(s[0][-1] for s in S), 200)
            au.plot(grid, np.nanmean([smooth(s[0], s[1], grid, width) for s in S], axis=0), color=c, lw=1.0)
        sc.set_xscale("symlog", linthresh=10, linscale=0.6); sc.set_xlim(-1, 500)
        sc.set_xticks([0, 5, 10, 100]); sc.set_xticklabels(["0", "5", "10", "100"]); sc.minorticks_off()
        sc.set_ylim(0.4, None); sc.set_xlabel("Training crashes"); sc.set_ylabel(dom)
        au.set_xlabel(xlabel); au.set_ylim(-0.03, 1.05)
    axes[0][0].set_title("Speed relative to controller", fontsize=8); axes[0][1].set_title("Authority", fontsize=8)
    hs = [plt.Line2D([], [], color=c, marker="o", ms=4, lw=1.0) for _, _, c in RULES]
    fig.legend(hs, [n for _, n, _ in RULES], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8, columnspacing=1.0, handlelength=1.4, handletextpad=0.4)
    save(fig, "authority_rules_both", tight=False)
