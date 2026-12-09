"""Headline dot figure (final evaluation) and supplementary training curves against lap number (drafts)."""
import csv, glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
OUT = sys.argv[1]
ORDER = ["Ours", "DFLF", "CHEQ", "IBRL", "ILC"]
NAME = {"Ours": "EARN", "Prior": "Controller"}
COL = {"Ours": "#1f5fbf", "DFLF": "#e0662e", "CHEQ": "#1a9e77", "IBRL": "#7b5ea7", "ILC": "#b8860b", "Prior": "#777777"}
KEY = {"ours": "Ours", "dflf": "DFLF", "cheq": "CHEQ", "ibrl": "IBRL", "ilc": "ILC", "prior": "Prior"}
SIM = [("Spot, simulation", "results/showcase/spot/oval_v070_base", "spot_oval_heldout", {"ours_r3", "dflf_edge", "cheq_edge", "ibrl", "ilc", "prior"}, lambda s: 100 <= s <= 109, 75),
       ("Drone, simulation", "results/showcase/drone/laps300", "drone_300laps", None, lambda s: 110 <= s <= 119, 300),
       ("Arm, simulation", "results/showcase/arm/fresh_S1_600", "arm_S1_600_fresh", None, lambda s: True, 600)]
rows = list(csv.DictReader(open("results/showcase/summary_all.csv")))


def smooth(y, w):
    return np.array([np.median(y[max(0, i - w + 1): i + 1]) for i in range(len(y))])


# final evaluation points: (speed relative to controller, tracking error cm)
hw_eval = {"Ours": (12.57, 13.75), "DFLF": (15.23, 18.44), "CHEQ": (21.78, 5.92), "ILC": (25.0, 1.79), "IBRL": (24.9, 8.9), "Prior": (25.5, 7.37)}
final = [("Spot, hardware", {m: (25.5 / v[0], v[1]) for m, v in hw_eval.items()})]
curves = []
for title, folder, dataset, conds, keep, nmax in SIM:
    summ = {r["method"]: r for r in rows if r["dataset"] == dataset}
    base = float(summ["Prior"]["pen_lap"])
    final.append((title, {m: (base / float(summ[m]["pen_lap"]), float(summ[m]["cte"])) for m in ORDER + ["Prior"]}))
    runs = {}
    for f in glob.glob(folder + "/*.json"):
        d = json.load(open(f))
        if not isinstance(d, dict) or "laps" not in d or (conds and d["condition"] not in conds) or not keep(d["seed"]):
            continue
        runs.setdefault(KEY[d["method"]], []).append(d)
    prior_lap = float(np.median([l["time_s"] for d in runs["Prior"] for l in d["laps"] if l["completed"]]))
    w = max(3, nmax // 40)
    grid = np.arange(1, nmax + 1)
    c = {}

    def lap_mean(ds, val, every=False):
        Y = []
        for d in ds:
            L = [l for l in d["laps"] if every or l["completed"]]
            k = np.array([l["lap"] for l in L])
            if len(k) < 2:
                continue
            Y.append(np.interp(grid, k, smooth(np.array([val(l) for l in L]), w), left=np.nan, right=np.nan))
        Y = np.array(Y)
        ok = np.sum(~np.isnan(Y), axis=0) >= max(2, len(ds) // 2)
        ci = 1.96 * np.nanstd(Y, axis=0, ddof=1) / np.sqrt(np.maximum(np.sum(~np.isnan(Y), axis=0), 1))
        return np.where(ok, np.nanmean(Y, axis=0), np.nan), np.where(ok, ci, np.nan)

    for m in ORDER:
        c[m] = lap_mean(runs[m], lambda l: prior_lap / l["time_s"]) + lap_mean(runs[m], lambda l: l["mean_cte_cm"]) + lap_mean(runs[m], lambda l: l["mean_authority"], every=True)
    c["Prior"] = float(np.mean([l["mean_cte_cm"] for d in runs["Prior"] for l in d["laps"] if l["completed"]]))
    curves.append((title.split(",")[0], grid, c))


def legend(fig, y, kind, extra=True):
    names = ORDER + (["Prior"] if extra else [])
    if kind == "dot":
        hs = [plt.Line2D([], [], color=COL[m], marker="o", ls="", ms=9 if m == "Ours" else 6) for m in names]
    else:
        hs = [plt.Line2D([], [], color=COL[m], lw=2.2 if m == "Ours" else 1.2, ls=(0, (4, 3)) if m == "Prior" else "-") for m in names]
    fig.legend(hs, [NAME.get(m, m) for m in names], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, y), fontsize=9, handletextpad=0.3, columnspacing=1.8)


# Headline dots: speed against tracking error with the Pareto front, simulation and hardware as separate figures
def dots(sel, size, name, titles=True, paper=False):
    k = 0.62 if paper else 1.0  # paper version is drawn at \\textwidth with 8 pt text
    fig, axes = plt.subplots(1, len(sel), figsize=size, squeeze=False)
    for ax, (title, pts) in zip(axes[0], sel):
        xs = [v[1] for v in pts.values()]; ys = [v[0] for v in pts.values()]
        ax.axhline(1.0, color="#bbbbbb", lw=0.7, ls="-" if paper else (0, (4, 3)), zorder=1)
        front = sorted([v for v in pts.values() if not any((o[0] >= v[0] and o[1] <= v[1]) and o != v for o in pts.values())], key=lambda v: v[1])
        ax.plot([v[1] for v in front], [v[0] for v in front], color="#444444", lw=1.1 * (0.8 if paper else 1), zorder=2)
        for m in reversed(ORDER + ["Prior"]):
            ours = m == "Ours"
            ax.scatter(pts[m][1], pts[m][0], s=(120 if ours else 46) * k, color=COL[m], zorder=5 if ours else 3, edgecolor="white", linewidth=0.8 * k)
        ax.set_xlim(0, max(xs) * 1.12); ax.set_ylim(min(0.9, min(ys) - 0.12), max(ys) * 1.08)
        if titles:
            ax.set_title(title.split(",")[0], fontsize=8.5 if paper else 9.5)
        ax.set_xlabel("Tracking error (cm)")
    axes[0, 0].set_ylabel("Speed relative to controller")
    hs = [plt.Line2D([], [], color=COL[m], marker="o", ls="", ms=(9 if m == "Ours" else 6) * k ** 0.5) for m in ORDER + ["Prior"]] + [plt.Line2D([], [], color="#444444", lw=1.1)]
    labs = [NAME.get(m, m) for m in ORDER + ["Prior"]] + ["Pareto front"]
    if len(sel) > 1:
        fig.legend(hs, labs, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=8 if paper else 9, handletextpad=0.3, columnspacing=1.8)
    else:
        fig.legend(hs, labs, loc="center left", ncol=1, frameon=False, bbox_to_anchor=(0.98, 0.55), fontsize=9, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight")
    if paper:
        import pymupdf
        fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight")
        with pymupdf.open(f"{OUT}/{name}.svg") as svg:
            open(f"{OUT}/{name}.pdf", "wb").write(svg.convert_to_pdf())
        with pymupdf.open(f"{OUT}/{name}.pdf") as d:
            print(name, "fonts", d[0].get_fonts(), "size in", d[0].rect.width / 72, d[0].rect.height / 72)
            d[0].get_pixmap(dpi=200).save(f"{OUT}/{name}_pdfcheck.png")
    plt.close(fig)


dots(final[1:], (9.6, 2.9), "experiments_dots_simulation")
dots(final[:1], (3.3, 2.7), "experiments_dots_hardware", titles=False)

# Headline H: one row of dots per metric, methods on a shared scale
fig, axes = plt.subplots(2, 4, figsize=(12.5, 2.6), sharex="col" if False else False)
for j, (title, pts) in enumerate(final):
    for i, (idx, lab) in enumerate([(0, "Speed relative to controller"), (1, "Tracking error (cm)")]):
        ax = axes[i, j]
        ax.axvline(pts["Prior"][idx], color="#aaaaaa", lw=0.8, ls=(0, (4, 3)), zorder=1)
        for m in reversed(ORDER):
            ours = m == "Ours"
            ax.scatter(pts[m][idx], 0, s=120 if ours else 46, color=COL[m], zorder=5 if ours else 3, edgecolor="white", linewidth=0.8)
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(-1, 1)
        ax.set_xlabel(lab)
        if i == 0:
            ax.set_title(title, fontsize=9.5)
        else:
            ax.set_xlim(0, None)
legend(fig, 1.1, "line" if False else "dot")
fig.tight_layout()
fig.savefig(f"{OUT}/experiments_headline_H_strips.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# Paper figures: text as outlines, solid lines only
plt.rcParams.update({"font.size": 8, "svg.fonttype": "path", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
import pymupdf


def save_paper(fig, name, tight=True):
    bb = "tight" if tight else None
    fig.savefig(f"{OUT}/{name}.png", dpi=220, bbox_inches=bb)
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches=bb)
    with pymupdf.open(f"{OUT}/{name}.svg") as svg:
        open(f"{OUT}/{name}.pdf", "wb").write(svg.convert_to_pdf())
    with pymupdf.open(f"{OUT}/{name}.pdf") as d:
        print(name, "fonts", d[0].get_fonts(), "size in", d[0].rect.width / 72, d[0].rect.height / 72)
        d[0].get_pixmap(dpi=200).save(f"{OUT}/{name}_pdfcheck.png")
    plt.close(fig)


# Column-width figure with two panels per row; every panel is PW x PH inches in every figure, saved without rescaling.
COLW, PW, PH = 3.45, 1.19, 0.95


def col_fig(nrows, gy=0.6, top=0.2, bottom=0.36):
    left, gx = 0.52, 0.45
    H = bottom + nrows * PH + (nrows - 1) * gy + top
    fig = plt.figure(figsize=(COLW, H))
    axes = np.array([[fig.add_axes([(left + c * (PW + gx)) / COLW, (bottom + (nrows - 1 - r) * (PH + gy)) / H, PW / COLW, PH / H]) for c in range(2)] for r in range(nrows)])
    return fig, axes


# Training curves against lap number, one figure per metric
for i, (name, ylab) in enumerate([("training_curves", "Speed relative to controller"), ("training_curves_error", "Tracking error (cm)")]):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.95))
    for ax, (title, grid, c) in zip(axes, curves):
        ax.axhline([1.0, c["Prior"]][i], color=COL["Prior"], lw=0.7, zorder=1)
        for m in reversed(ORDER):
            mean, ci = c[m][2 * i], c[m][2 * i + 1]
            ours = m == "Ours"
            if ours:
                ax.fill_between(grid, mean - ci, mean + ci, color="#dde7f5", lw=0, zorder=0)  # opaque tint: MuPDF drops SVG alpha
            ax.plot(grid, mean, color=COL[m], lw=1.8 if ours else 1.0, zorder=4 if ours else 2)
        ax.set_xlim(0, grid[-1])
        if i:
            ax.set_ylim(0, None)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Training lap")
    axes[0].set_ylabel(ylab)
    hs = [plt.Line2D([], [], color=COL[m], lw=1.8 if m == "Ours" else 1.0) for m in ORDER] + [plt.Line2D([], [], color=COL["Prior"], lw=0.7)]
    fig.legend(hs, [NAME.get(m, m) for m in ORDER] + ["Controller"], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=8, handlelength=1.6, columnspacing=1.6)
    fig.tight_layout(w_pad=2.0)
    save_paper(fig, name)

# Both metrics in one figure: one row per robot, speed on the left and tracking error on the right
fig, axes = col_fig(3, gy=0.26, top=0.62)
for r, (title, grid, c) in enumerate(curves):
    for i in range(2):
        ax = axes[r, i]
        ax.axhline([1.0, c["Prior"]][i], color=COL["Prior"], lw=0.7, zorder=1)
        for m in reversed(ORDER):
            mean, ci = c[m][2 * i], c[m][2 * i + 1]
            ours = m == "Ours"
            if ours:
                ax.fill_between(grid, mean - ci, mean + ci, color="#dde7f5", lw=0, zorder=0)
            ax.plot(grid, mean, color=COL[m], lw=1.8 if ours else 1.0, zorder=4 if ours else 2)
        ax.set_xlim(0, grid[-1])
        if i:
            ax.set_ylim(0, None)
        if r == 0:
            ax.set_title(["Speed relative to controller", "Tracking error (cm)"][i], fontsize=8.5)
        if r == 2:
            ax.set_xlabel("Training lap")
    axes[r, 0].set_ylabel(title)
fig.align_ylabels(axes[:, 0])
fig.legend(hs, [NAME.get(m, m) for m in ORDER] + ["Controller"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.6, columnspacing=1.6)
save_paper(fig, "training_curves_both", tight=False)
for title, grid, c in curves:  # end-of-training tracking error against the controller's
    print(title, "controller cte", round(c["Prior"], 2), "EARN last-lap cte", round(float(c["Ours"][2][~np.isnan(c["Ours"][2])][-1]), 2), "EARN peak cte", round(float(np.nanmax(c["Ours"][2])), 2), "at lap", int(grid[np.nanargmax(c["Ours"][2])]))


# Evaluation speed against tracking error, error axis reversed so up and right is better; the shaded quadrant beats the controller on both.
# One panel per entry of `sel` on the two-per-row grid; the legend takes the cell after the last panel.
def quadrant(sel, name, titles=True):
    nrows = len(sel) // 2 + 1
    fig, axes = col_fig(nrows, top=0.2)
    for ax, (title, pts) in zip(axes.flat, sel):
        xs = [v[1] for v in pts.values()]; ys = [v[0] for v in pts.values()]
        x1, y0, y1 = max(xs) * 1.2, min(0.85, min(ys) - 0.15), max(ys) * 1.1
        cx = pts["Prior"][1]
        ax.fill_between([0, cx], 1.0, y1, color="#e3f2e6", lw=0, zorder=0)
        ax.plot([x1, cx], [1.0, 1.0], color="#bbbbbb", lw=0.7, zorder=1)
        ax.plot([cx, cx], [y0, 1.0], color="#bbbbbb", lw=0.7, zorder=1)
        for m in reversed(ORDER + ["Prior"]):
            ours = m == "Ours"
            ax.scatter(pts[m][1], pts[m][0], s=70 if ours else 26, color=COL[m], zorder=5 if ours else 3, edgecolor="white", linewidth=0.6)
        ax.set_xlim(x1, 0); ax.set_ylim(y0, y1)
        if titles:
            ax.set_title(title.split(",")[0], fontsize=8.5)
        ax.set_xlabel("Tracking error (cm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Speed relative\nto controller")
    cell = axes.flat[len(sel)]
    cell.axis("off")
    hs = [plt.Line2D([], [], color=COL[m], marker="o", ls="", ms=7 if m == "Ours" else 5) for m in ORDER + ["Prior"]] + [plt.Rectangle((0, 0), 1, 1, color="#cfe8d5")]
    cell.legend(hs, [NAME.get(m, m) for m in ORDER + ["Prior"]] + ["Faster and more\naccurate than\nthe controller"], loc="center left", bbox_to_anchor=(-0.12, 0.5),
                frameon=False, fontsize=8, handletextpad=0.4, labelspacing=0.35, handlelength=1.2, borderaxespad=0)
    save_paper(fig, name, tight=False)


quadrant(final[1:], "simulation_results")
quadrant(final[:1], "hardware_results", titles=False)

# Headline simulation figure at text width: one row per robot, evaluation speed against tracking error, then training speed, tracking error, and authority.
TW, HW, HG, HL, HPH, HGY, HB, HT = 7.16, [1.15, 1.37, 1.37, 1.37], [0.42, 0.42, 0.42], 0.5, 0.8, 0.26, 0.36, 0.45
H = HB + 3 * HPH + 2 * HGY + HT
x0 = [HL + sum(HW[:c]) + sum(HG[:c]) for c in range(4)]
fig = plt.figure(figsize=(TW, H))
axes = np.array([[fig.add_axes([x0[c] / TW, (HB + (2 - r) * (HPH + HGY)) / H, HW[c] / TW, HPH / H]) for c in range(4)] for r in range(3)])
for r, ((_, pts), (title, grid, c)) in enumerate(zip(final[1:], curves)):
    ax = axes[r, 0]
    xs = [v[1] for v in pts.values()]; ys = [v[0] for v in pts.values()]
    x1, y0, y1 = max(xs) * 1.2, min(0.85, min(ys) - 0.15), max(ys) * 1.1
    cx = pts["Prior"][1]
    ax.fill_between([0, cx], 1.0, y1, color="#e3f2e6", lw=0, zorder=0)
    ax.plot([x1, cx], [1.0, 1.0], color="#bbbbbb", lw=0.7, zorder=1)
    ax.plot([cx, cx], [y0, 1.0], color="#bbbbbb", lw=0.7, zorder=1)
    for m in reversed(ORDER + ["Prior"]):
        ours = m == "Ours"
        ax.scatter(pts[m][1], pts[m][0], s=70 if ours else 26, color=COL[m], zorder=5 if ours else 3, edgecolor="white", linewidth=0.6)
    ax.set_xlim(x1, 0); ax.set_ylim(y0, y1)
    ax.set_ylabel(title)
    for i in range(2):
        ax = axes[r, i + 1]
        ax.axhline([1.0, c["Prior"]][i], color=COL["Prior"], lw=0.7, zorder=1)
        for m in reversed(ORDER):
            mean, ci = c[m][2 * i], c[m][2 * i + 1]
            ours = m == "Ours"
            if ours:
                ax.fill_between(grid, mean - ci, mean + ci, color="#dde7f5", lw=0, zorder=0)
            ax.plot(grid, mean, color=COL[m], lw=1.8 if ours else 1.0, zorder=4 if ours else 2)
        ax.set_xlim(0, grid[-1])
        if i:
            ax.set_ylim(0, None)
    ax = axes[r, 3]
    for m in reversed(ORDER[:-1]):  # ILC has no policy
        ax.plot(grid, c[m][4], color=COL[m], lw=1.8 if m == "Ours" else 1.0, zorder=4 if m == "Ours" else 2)
    ax.set_xlim(0, grid[-1]); ax.set_ylim(-0.03, 1.05)
for ax, t in zip(axes[0], ["Evaluation speed", "Training speed", "Tracking error (cm)", "Authority"]):
    ax.set_title(t, fontsize=8.5)
for ax, t in zip(axes[2], ["Tracking error (cm)", "Training lap", "Training lap", "Training lap"]):
    ax.set_xlabel(t)
fig.align_ylabels(axes[:, 0])
hs2 = [plt.Line2D([], [], color=COL[m], marker="o", ms=5 if m == "Ours" else 4, lw=1.8 if m == "Ours" else 1.0) for m in ORDER] + [plt.Line2D([], [], color=COL["Prior"], marker="o", ms=4, lw=0.7), plt.Rectangle((0, 0), 1, 1, color="#cfe8d5")]
fig.legend(hs2, [NAME.get(m, m) for m in ORDER] + ["Controller", "Faster and more accurate than the controller"], loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.6, columnspacing=1.4)
save_paper(fig, "simulation_headline", tight=False)

# Spot hardware: evaluation speed against training crashes, seed 42
hw_crash = {"Ours": 5, "DFLF": 11, "CHEQ": 18, "IBRL": 14, "ILC": 0, "Prior": 0}
off = {"Ours": (9, 0), "DFLF": (8, 0), "CHEQ": (0, 9), "IBRL": (0, 9), "ILC": (5, 9), "Prior": (2, -11)}
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.axhline(1.0, color="#bbbbbb", lw=0.7, zorder=1)
for m in ORDER + ["Prior"]:
    ours = m == "Ours"
    x, y = hw_crash[m], 25.5 / hw_eval[m][0]
    ax.scatter(x, y, s=95 if ours else 34, color=COL[m], zorder=5 if ours else 3, edgecolor="white", linewidth=0.6)
    dx, dy = off[m]
    ax.annotate(NAME.get(m, m), (x, y), xytext=(dx, dy), textcoords="offset points", color=COL[m], fontsize=8, weight="bold" if ours else "normal",
                ha="left" if dx > 0 else "center", va="center")
ax.set_xlim(-1, 20); ax.set_ylim(0.8, 2.2)
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_xlabel("Training crashes")
ax.set_ylabel("Speed relative to controller")
fig.tight_layout()
fig.savefig(f"{OUT}/experiments_hardware_speed_crashes.png", dpi=220, bbox_inches="tight")
plt.close(fig)
# Spot hardware, paper version: training speed per lap with a tick on every crashed lap, seed 42
fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.3), sharex=True, sharey=True)
for ax, (m, rid) in zip(axes.flat, [("Ours", "ours"), ("DFLF", "dflf"), ("CHEQ", "cheq"), ("IBRL", "ibrl")]):
    L = json.load(open(f"results/spot_oval_real/raw/runs/{rid}_seed42/results.json"))["laps"]
    k = [l["lap"] for l in L if l["completed"]]
    y = smooth(np.array([25.5 / l["wall_lap_s"] for l in L if l["completed"]]), 3)
    fail = [l["lap"] for l in L if not l["completed"]]
    ax.axhline(1.0, color=COL["Prior"], lw=0.7, zorder=1)
    ax.plot(k, y, color=COL[m], lw=1.8 if m == "Ours" else 1.4)
    ax.vlines(fail, 0.62, 0.78, color="#c0392b", lw=0.9)
    ax.set_title(NAME.get(m, m), fontsize=8.5)
    ax.text(0.04, 0.95, f"{len(fail)} crashes", transform=ax.transAxes, color="#c0392b", fontsize=8, va="top")
    ax.set_xlim(0, 76); ax.set_ylim(0.6, 2.25)
for ax in axes[1]:
    ax.set_xlabel("Training lap")
fig.supylabel("Speed relative to controller", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/hardware_training.png", dpi=220, bbox_inches="tight")
fig.savefig(f"{OUT}/hardware_training.svg", bbox_inches="tight")
with pymupdf.open(f"{OUT}/hardware_training.svg") as svg:
    open(f"{OUT}/hardware_training.pdf", "wb").write(svg.convert_to_pdf())
with pymupdf.open(f"{OUT}/hardware_training.pdf") as d:
    print("hardware fonts", d[0].get_fonts(), "size in", d[0].rect.width / 72, d[0].rect.height / 72)
    d[0].get_pixmap(dpi=200).save(f"{OUT}/hardware_training_pdfcheck.png")
plt.close(fig)
for t, pts in final:
    print(t, {m: (round(v[0], 2), round(v[1], 2)) for m, v in pts.items()})
