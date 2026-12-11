"""Supplementary Fig. 4 - the count coefficient, nine other indicators, and sigma1 from resampled sensors
(source_data/SuppFig4_{a,b,c}.csv).

a  test error with the count coefficient c = 5 or 20 (seed 0) over WANO's error (c = 10, three seeds), per flow (gray
   dots, open where N is unchanged and WANO's run is reused) and pooled (dark gray circles with their 95% bootstrap
   intervals), 29 benchmark flows. One row per coefficient on a logarithmic axis, broken before the one flow that
   lies far above the others. The key stands in the title row, and a cue marks the side on which WANO is the more
   accurate
b  |Spearman rho| between log r (seed 0) and sigma1 or nine other indicators computed before training, 29 flows,
   with the signed rho beside each bar
c  Spearman rho(sigma1, log r) at seed 0 over 2,000 resamples of the training sensors, with the median, the central
   95% and the value at the original sensors

The pooled ratios of a, the correlations of b and the summary of c are recomputed from the rows of the source data
and must agree with the summary rows, which hold the bootstrap intervals and P values.

    python scripts/paper/suppfig4.py    # writes SuppFig4 into the figure folder in the formats of $WANO_FIGURE_FORMATS
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wano_style import (FLOW_IDS, FS_LEGEND, FS_TEXT, FS_TITLE, GREYS, INK, LW, LW_MIN, MUTED,  # noqa: E402
                        SINGLE_DARK, WANO, WANO_DARK, WANO_LIGHT, WANO_PALE, arrow, axes_mm, canvas_mm, flow_label,
                        mm_to_fig, new_figure, panel_letter, save, source, text_mm)

import numpy as np  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

MINUS = "−"
TIE = 0.02                          # W/T/L tie band (+-2%)
FIG_H = 184.0                       # mm
TITLE_DY = 10.5                     # every panel title starts this far above its plot area (mm)
TITLE_BASE = 2.72                   # baseline of a title line below the top of its panel letter (mm)
A_X, A_Y, A_W, A_H = 20.0, 1.5 + TITLE_DY, 156.0, 67.0   # panel a, plot area (mm from the top left corner)
ROW2_Y, ROW2_H = 107.0, 60.0                          # plot areas of b and c
B_X, B_W = 51.5, 52.5
C_X, C_W = 122.0, 54.0


def neg(s: str) -> str:
    return s.replace("-", MINUS)


def rnd(v: float, nd: int) -> str:
    """Rounded half up, as the tables of the paper."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt_p(p: float) -> str:
    """Three decimals below 0.1, two above."""
    return rnd(p, 3 if p < 0.1 else 2)


def fixed_axis(axis, major, minor=None, labels=None):
    axis.set_major_locator(FixedLocator(major))
    axis.set_major_formatter(FixedFormatter(labels or [neg(f"{m:g}") for m in major]))
    axis.set_minor_locator(FixedLocator(minor) if minor else NullLocator())
    axis.set_minor_formatter(NullFormatter())


def title(fig, x, y, s):
    """Panel title (FS_TITLE) to the right of the panel letter whose top is at y."""
    return text_mm(fig, x, y + TITLE_BASE, s, fontsize=FS_TITLE, color=INK, va="baseline")


def text_width_mm(fig, t) -> float:
    return t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4


def key_row(fig, cv, x_right, y_base, entries, gap=5.5, pad=1.3):
    """A key on one line that ends at x_right, its text on the baseline y_base (mm from the top left corner).
    entries: (draw(x0, x1, y), handle width in mm, label). The handles are centred on the lowercase letters."""
    texts = [text_mm(fig, 0.0, y_base, lab, fontsize=FS_LEGEND, color=INK, va="baseline") for _, _, lab in entries]
    widths = [text_width_mm(fig, t) for t in texts]
    x = x_right - sum(w + e[1] + pad for w, e in zip(widths, entries)) - gap * (len(entries) - 1)
    x_left = x
    for t, w, (draw, hw, _) in zip(texts, widths, entries):
        draw(x, x + hw, y_base - 0.95)
        t.set_x(mm_to_fig(fig, x + hw + pad, 0.0)[0])
        x += hw + pad + w + gap
    return x_left


def pooled_geo(r, w) -> float:
    r, w = np.asarray(r, float), np.asarray(w, float)
    return float(np.exp((w * np.log(r)).sum() / w.sum()))


# ---------------------------------------------------------------------------------------------------------------
# data and consistency checks
# ---------------------------------------------------------------------------------------------------------------
A = source("SuppFig4_a")
A_POOL = A[A.row_type == "pooled"].set_index("c")
A_FLOW = A[A.row_type == "flow"]
for c in (5, 20):
    f = A_FLOW[A_FLOW.c == c]
    p = A_POOL.loc[c]
    assert list(f.flow) == list(FLOW_IDS) and p.n_flows == len(FLOW_IDS)
    r = f.ratio_to_wano.to_numpy(float)
    assert abs(pooled_geo(r, f.n_pairs) - p.ratio_to_wano) < 1e-8
    assert ((r > 1 + TIE).sum(), (np.abs(r - 1) <= TIE).sum(), (r < 1 - TIE).sum()) == (p.W_wano, p["T"], p.L_wano)
    assert (f.ratio_to_wano[f.run_separately == 0] == 1.0).all() and ((f.N_c == f.N_wano) == (f.run_separately == 0)).all()

B = source("SuppFig4_b")
B_IND = B[B.row_type == "indicator"].reset_index(drop=True)
B_FLOW = B[B.row_type == "flow"]
assert len(B_IND) == 10 and B_IND.indicator.iloc[0] == "sigma1"
assert (np.diff(B_IND.abs_rho_logr_seed0.to_numpy(float)[1:]) <= 0).all()        # the nine others by falling |rho|
for _, row in B_IND.iterrows():
    f = B_FLOW[B_FLOW.indicator == row.indicator]
    assert list(f.flow) == list(FLOW_IDS) and row.n_flows == len(FLOW_IDS)
    assert abs(spearmanr(f.indicator_value, f.log_r_seed0).statistic - row.rho_logr_seed0) < 1e-8, row.indicator
    assert ("−" if row.rho_logr_seed0 < 0 else "+") + rnd(row.abs_rho_logr_seed0, 2) == row.printed_value

C = source("SuppFig4_c")
RHO = C[C.row_type == "draw"].rho_sigma1_logr_seed0.to_numpy(float)
C_SUM = C[C.row_type == "summary"].set_index("name").rho_sigma1_logr_seed0
assert len(RHO) == 2000
for _k, _v in (("median", np.median(RHO)), ("2.5th percentile", np.percentile(RHO, 2.5)),
               ("97.5th percentile", np.percentile(RHO, 97.5)), ("original sensors", B_IND.rho_logr_seed0.iloc[0])):
    assert abs(_v - C_SUM[_k]) < 1e-8, _k        # the source data keep 10 significant digits

fig = new_figure(FIG_H)

# ===== a: count coefficient =========================================================================================
# One row per coefficient on a logarithmic axis. The axis is broken between the bulk of the flows and the one flow far
# above them, with the same scale (mm per decade) on both sides. The y axis is in mm from the bottom of the plot area.
X_MAIN, X_FAR = (0.6, 2.06), (5.75, 7.6)
GAP = 5.0                                       # mm between the two parts of the axis
MM_PER_DECADE = (A_W - GAP) / (np.log10(X_MAIN[1] / X_MAIN[0]) + np.log10(X_FAR[1] / X_FAR[0]))
W_MAIN, W_FAR = (MM_PER_DECADE * np.log10(v[1] / v[0]) for v in (X_MAIN, X_FAR))
ax = axes_mm(fig, A_X, A_Y, W_MAIN, A_H)
ax2 = axes_mm(fig, A_X + W_MAIN + GAP, A_Y, W_FAR, A_H)
SWARM = {5: 50.5, 20: 15.0}                     # swarm centres (mm from the bottom), the pooled ratio below each
POOL = {5: 39.5, 20: 4.5}
BAND = (25.0, 33.0)                             # the row of WANO (c = 10)
TICK = {5: SWARM[5], 10: 29.0, 20: SWARM[20]}   # row labels: on the line of each swarm
CUE_Y = 64.0                                    # "WANO more accurate", above the upper swarm
MS_POOL = 5.6                                   # marker sizes and edge widths (pt)
FLOW = dict(ls="none", marker="o", ms=4.2, mfc=GREYS[4], mec="white", mew=0.4)
REUSED = dict(ls="none", marker="o", ms=3.4, mfc="white", mec=SINGLE_DARK, mew=0.7)
POOL_COLOR = GREYS[1]                           # dark gray: a comparator, so not WANO's purple
POOLED = dict(ls="none", marker="o", ms=MS_POOL, mfc=POOL_COLOR, mec="white", mew=0.6)
OUTER = max(m["ms"] + m["mew"] for m in (FLOW, REUSED))      # largest outer diameter of a flow marker (pt)
DIAM = OUTER * 25.4 / 72 + 0.5                  # mm between the centres of two flows: one marker and a 0.5 mm gap
for a_, lim in ((ax, X_MAIN), (ax2, X_FAR)):
    a_.set_xscale("log")
    a_.set_xlim(*lim)
    a_.set_ylim(0.0, A_H)
    a_.axhspan(*BAND, color=WANO_PALE, lw=0, zorder=0)
ax.axvline(1.0, color=MUTED, lw=LW_MIN, zorder=1)
ax2.spines["left"].set_visible(False)
ax2.tick_params(axis="y", left=False, labelleft=False)
SLASH = dict(marker=[(-0.45, -1.0), (0.45, 1.0)], ms=7.0, ls="none", color=INK, mec=INK, mew=LW_MIN, clip_on=False,
             zorder=6)
ax.plot([1.0], [0.0], transform=ax.transAxes, **SLASH)                 # break marks at the facing ends of the axis
ax2.plot([0.0], [0.0], transform=ax2.transAxes, **SLASH)


def swarm_offsets(values, diam_mm):
    """y offsets (mm) of a beeswarm along a horizontal logarithmic axis: the flows with ratio 1 first (a centred
    column), then the others from the ratio nearest to 1 outward, each at the smallest |offset| that keeps it one
    marker diameter from the points already placed."""
    xs = MM_PER_DECADE * np.log10(np.asarray(values, float))
    order = np.lexsort((xs, np.abs(xs)))
    placed, out = [], np.zeros(len(values))
    for i in order:
        cands = [0.0]
        for (xj, yj) in placed:
            dx = abs(xs[i] - xj)
            if dx < diam_mm:
                dy = np.sqrt(diam_mm ** 2 - dx ** 2)
                cands += [yj + dy, yj - dy]
        for yc in sorted(cands, key=lambda v: (abs(v), -v)):
            if all((xs[i] - xj) ** 2 + (yc - yj) ** 2 >= diam_mm ** 2 - 1e-9 for (xj, yj) in placed):
                out[i] = yc
                placed.append((xs[i], yc))
                break
    return out


for c in (5, 20):
    f = A_FLOW[A_FLOW.c == c]
    r = f.ratio_to_wano.to_numpy(float)
    reused = (f.run_separately == 0).to_numpy()
    far = r > X_MAIN[1]
    assert ((r[~far] > X_MAIN[0] * 1.04) & (r[~far] < X_MAIN[1] / 1.04)).all()        # every flow on scale
    assert ((r[far] > X_FAR[0] * 1.04) & (r[far] < X_FAR[1] / 1.04)).all() and not reused[far].any()
    dy = np.zeros(len(r))
    dy[~far] = swarm_offsets(r[~far], DIAM)
    assert -dy.min() + DIAM / 2 < SWARM[c] - POOL[c] - 3.0            # the swarm stays clear of the pooled ratio
    assert SWARM[c] + dy.max() + DIAM / 2 < (CUE_Y - 4.0 if c == 5 else BAND[0] - 3.0)       # and of what is above
    yo = SWARM[c] + dy
    near, open_ = ~far & ~reused, ~far & reused
    ax.plot(r[near], yo[near], zorder=3, **FLOW)
    ax.plot(r[open_], yo[open_], zorder=3, **REUSED)
    for i in np.flatnonzero(far):                # the flow beyond the break carries its name
        ax2.plot(r[i], yo[i], zorder=3, **FLOW)
        ax2.annotate(flow_label(f.flow.iloc[i]), (r[i], yo[i]), xytext=(0, 4.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=FS_TEXT, color=INK)
    p = A_POOL.loc[c]
    yp = POOL[c]
    ax.hlines(yp, p.ci95_lo, p.ci95_hi, color=POOL_COLOR, lw=1.3, zorder=4)
    ax.plot(p.ratio_to_wano, yp, zorder=5, **POOLED)
    ax.annotate(f"Pooled {rnd(p.ratio_to_wano, 2)}, $P$ = {fmt_p(p.wilcoxon_P)}", (p.ci95_hi, yp), xytext=(6, 0),
                textcoords="offset points", ha="left", va="center_baseline", fontsize=FS_TEXT, color=INK, zorder=5)
ax.plot(1.0, TICK[10], ls="none", marker="o", ms=6.0, mfc=WANO, mec="white", mew=0.6, zorder=5)
ax.annotate("WANO", (1.0, TICK[10]), xytext=(7, 0), textcoords="offset points", ha="left", va="center_baseline",
            fontsize=FS_TEXT, color=WANO_DARK)
ax.set_yticks([TICK[5], TICK[10], TICK[20]])
ax.set_yticklabels(["5", "10", "20"])
ax.tick_params(axis="y", length=0, pad=4)
fixed_axis(ax.xaxis, [0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.4, 1.6, 1.8, 2],
           minor=[0.65, 0.75, 0.85, 0.95, 1.1, 1.3, 1.5, 1.7, 1.9])
fixed_axis(ax2.xaxis, [6, 7], minor=[6.5, 7.5])
ax.set_xlabel("Test error ÷ WANO’s test error", x=0.5 * A_W / W_MAIN)
ax.set_ylabel(r"Count coefficient $c$")
panel_letter(fig, "a", 0.5, A_Y - TITLE_DY)
title(fig, 6.5, A_Y - TITLE_DY, "Count coefficient")

cv = canvas_mm(fig)                             # mm from the top left corner, for the key and the cue
# the side on which WANO has the lower error: right of the line at 1, above the upper swarm
x_one = A_X + MM_PER_DECADE * np.log10(1.0 / X_MAIN[0])
y_cue = A_Y + A_H - CUE_Y
cue = cv.text(x_one + 1.6, y_cue, "WANO more accurate", fontsize=FS_TEXT, color=WANO_DARK, ha="left",
              va="center_baseline")
x_cue = x_one + 1.6 + text_width_mm(fig, cue)
arrow(cv, (x_cue + 1.4, y_cue), (x_cue + 8.4, y_cue), color=WANO_DARK, lw=LW, head=4.5)
# key of the markers, on the title line
x_key = key_row(fig, cv, A_X + A_W, A_Y - TITLE_DY + TITLE_BASE, [
    (lambda x0, x1, y: cv.plot([0.5 * (x0 + x1)], [y], **FLOW), 1.8, "Flow"),
    (lambda x0, x1, y: cv.plot([0.5 * (x0 + x1)], [y], **REUSED), 1.8, "$N$ unchanged, WANO’s run reused"),
    (lambda x0, x1, y: (cv.plot([x0, x1], [y, y], color=POOL_COLOR, lw=1.3, solid_capstyle="butt"),
                        cv.plot([0.5 * (x0 + x1)], [y], **POOLED)), 7.0, "Pooled ratio, 95% interval"),
])
assert x_key > 6.5 + 40.0                       # the key stays clear of the title

# ===== b: indicators ================================================================================================
bx = axes_mm(fig, B_X, ROW2_Y, B_W, ROW2_H)
LABEL_B = {
    "sigma1": r"$\sigma_1$",
    "kappa_t_sensors": r"$\hat{\kappa}_t$, sensors",
    "Lambda": r"$\Lambda$",
    "kappa_t_code": r"$\hat{\kappa}_t$, full field",
    "I_0T": r"$I(0,T)$",
    "Lambda_per_T": r"$\Lambda/T$",
    "TV": "Total variation",
    "svd_n99_split": r"SVD modes $n_{99}$, whole ÷ halves",
    "svd_decay": "SVD decay rate",
    "svd_n99": r"SVD modes $n_{99}$",
}
ypos = np.arange(len(B_IND))[::-1].astype(float)
is_s1 = (B_IND.indicator == "sigma1").to_numpy()
bx.barh(ypos, B_IND.abs_rho_logr_seed0, height=0.62, color=[WANO if s else GREYS[4] for s in is_s1], lw=0, zorder=2)
for yv, (_, row) in zip(ypos, B_IND.iterrows()):
    inside = row.indicator == "sigma1"
    bx.text(row.abs_rho_logr_seed0 + (-0.03 if inside else 0.03), yv, row.printed_value,
            ha="right" if inside else "left", va="center_baseline", fontsize=FS_TEXT,
            color="white" if inside else INK, zorder=3)
bx.set_yticks(ypos)
bx.set_yticklabels([LABEL_B[k] for k in B_IND.indicator])
bx.tick_params(axis="y", length=0, pad=4)
bx.set_xlim(0, 1.0)
bx.set_ylim(-0.6, len(B_IND) - 0.4)
fixed_axis(bx.xaxis, [0, 0.25, 0.5, 0.75, 1.0], labels=["0", "0.25", "0.5", "0.75", "1"])
bx.set_xlabel(r"Spearman $|\rho|$ with $\log r$")
panel_letter(fig, "b", 0.5, ROW2_Y - TITLE_DY)
title(fig, 6.5, ROW2_Y - TITLE_DY, "Indicators computed before training")

# ===== c: sensor resamples ==========================================================================================
cx = axes_mm(fig, C_X, ROW2_Y, C_W, ROW2_H)
STEP = 0.005
counts, _, _ = cx.hist(RHO, bins=np.arange(-0.9175, -0.7774, STEP), color=WANO_LIGHT, lw=0, zorder=2)
assert counts.sum() == len(RHO)                 # every resample inside the bins
top = counts.max()
cx.set_xlim(-0.921, -0.774)
cx.set_ylim(0, top * 1.80)
pt = C_SUM["original sensors"]
lo, hi, med = C_SUM["2.5th percentile"], C_SUM["97.5th percentile"], C_SUM["median"]
cx.plot([pt, pt], [0, top * 1.74], color=WANO_DARK, lw=1.1, zorder=3)
yb = top * 1.10
cx.plot([lo, hi], [yb, yb], color=INK, lw=0.9, zorder=4)
for xv in (lo, hi):
    cx.plot([xv, xv], [yb - top * 0.028, yb + top * 0.028], color=INK, lw=0.9, zorder=4)
cx.plot(med, yb, ls="none", marker="o", ms=4.6, mfc=INK, mec="white", mew=0.5, zorder=5)
xt = pt + 0.005
cx.text(xt, top * 1.75, "Original sensors " + neg(rnd(pt, 2)), ha="left", va="top", fontsize=FS_TEXT,
        color=WANO_DARK, zorder=5)
cx.text(xt, top * 1.59, neg(f"Median {rnd(med, 2)}\n95% of resamples\n{rnd(lo, 2)} to {rnd(hi, 2)}"), ha="left",
        va="top", fontsize=FS_TEXT, color=INK, linespacing=1.3, zorder=5)
fixed_axis(cx.xaxis, [-0.9, -0.85, -0.8], minor=[-0.875, -0.825])
y_max = 50 * int(np.ceil(top / 50))
fixed_axis(cx.yaxis, list(range(0, y_max + 1, 50)))
cx.spines["left"].set_bounds(0, y_max)          # the axis ends at the counts; the labels stand above it
cx.set_xlabel(r"Spearman $\rho$ of $\sigma_1$ with $\log r$")
cx.set_ylabel("Number of resamples", y=0.5 * y_max / cx.get_ylim()[1])
panel_letter(fig, "c", C_X - 17.5, ROW2_Y - TITLE_DY)
title(fig, C_X - 11.5, ROW2_Y - TITLE_DY, "Resampled training sensors")

save(fig, "si/SuppFig4")
