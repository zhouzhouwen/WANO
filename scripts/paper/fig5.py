"""Fig. 5 - The gain holds across fields, Reynolds numbers, and networks (drawn from
source_data/Fig5_{a,b,c,d}.csv).

a  geometric-mean test error of the single network at equal GPU time and of WANO as deployed over all test pairs of
   the 29 benchmark flows and the three seeds (the overall number, with the reduction; these two bars carry the names
   of the methods) and of each sigma1 band; where sigma1 < 0.8 WANO itself trains a single network
b  the 13 flows with sigma1 >= 1.2 by field: for velocity, pressure and temperature one line per flow from the test
   error of the single network at equal GPU time to WANO's (markers that would cover each other sit side by side),
   the geometric means over the flows with their ends outside the two columns of flows, the reduction and the flows
   with a lower error
c  the same flows along the Reynolds-number range of each flow, shaded outside the range of the training Re:
   geometric-mean test error of both methods at the five test Re (three between the training Re, two outside their
   range), the pooled error ratio at the interpolation Re and at the extrapolation Re, and the error ratio of every
   flow at each test Re
d  WANO's test error over that of single networks (pooled ratio and 95% bootstrap interval) and the GPU time of each
   network relative to WANO (median over the flows), the same 13 flows; the first row is the single network at equal
   GPU time of a to c, and the four stronger networks follow in the order of the text and the legend

Panel a is over the three seeds 0, 1000003 and 2000003 (the flow rows of Fig5_a hold each flow's error over the seeds
and at each seed), panels b to d at seed 0. The printed numbers are the rounded values of the pooled rows of the
source data, which are recomputed here from the flow rows (pair-weighted geometric means, counts of flows with a lower
error, medians of the GPU times) and must agree.

    python scripts/paper/fig5.py        # writes Fig5 into the figure folder in the formats of $WANO_FIGURE_FORMATS
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wano_style import *  # noqa: E402,F401,F403
from wano_style import source  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator  # noqa: E402

MINUS = "−"
FIG_H = 235.0                       # mm
GRID = "#E3E6EA"                    # decade lines of the logarithmic error axes
RULE = "#B4B9C1"                    # the rule under the reference row of d
OUTSIDE = "#F3EFE6"                 # shading of the Re outside the range of the training Re (c)
SWATCH_EDGE = "#B9B2A4"             # outline of the two background swatches of c
FS_BIG = 12.5                       # headline numbers of b, c
FS_HERO = 14.5                      # the overall number of a


def rnd(v: float, nd: int) -> str:
    """Rounded half up, as the tables of the paper."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pct(v: float, nd: int = 2) -> str:
    """An error stored as a fraction, printed in percent."""
    return rnd(100.0 * v, nd) + "%"


def fixed_axis(axis, major, minor=None, labels=None):
    axis.set_major_locator(FixedLocator(major))
    axis.set_major_formatter(FixedFormatter(labels or [f"{m:g}" for m in major]))
    axis.set_minor_locator(FixedLocator(minor) if minor else NullLocator())
    axis.set_minor_formatter(NullFormatter())


def log_minor(lo: float, hi: float):
    """Minor ticks 2 ... 9 of each decade between lo and hi."""
    out = []
    for d in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1):
        out += [k * 10.0 ** d for k in range(2, 10) if lo <= k * 10.0 ** d <= hi]
    return out


def title(fig, x, y, s):
    """Panel title (FS_TITLE) to the right of the panel letter."""
    return text_mm(fig, x, y + 0.45, s, fontsize=FS_TITLE, color=INK)


def pooled_gm(f, col: str) -> float:
    n = f.n_pairs.to_numpy(float)
    return float(np.exp((n * np.log(f[col].to_numpy(float))).sum() / n.sum()))


def swarm(y_mm, d=1.45, step=0.35, reach=3.6):
    """Sideways offsets (mm) that keep markers d mm apart: each point, from the lowest up, takes the smallest free
    offset."""
    cand = sorted(np.arange(-reach, reach + 1e-9, step), key=abs)
    off = np.zeros(len(y_mm))
    done = []
    for k in np.argsort(y_mm):
        off[k] = next((c for c in cand if all((c - off[j]) ** 2 + (y_mm[k] - y_mm[j]) ** 2 >= d * d for j in done)),
                      0.0)
        done.append(k)
    return off


def width_mm(fig, t) -> float:
    """Drawn width of a text in mm."""
    return t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4


# ---------------------------------------------------------------------------------------------------------------
# data and consistency checks: the pooled rows follow from the flow rows
# ---------------------------------------------------------------------------------------------------------------
def split(name: str, key: str):
    t = source(name)
    return t[t.row_type == "pooled"], t[t.row_type == "flow"].copy()


A_POOL, A_FLOW = split("Fig5_a", "group")
B_POOL, B_FLOW = split("Fig5_b", "field_group")
C_ALL, C_FLOW_ALL = split("Fig5_c", "test_re")
D_POOL, D_FLOW = split("Fig5_d", "network")
A_POOL, B_POOL, D_POOL = A_POOL.set_index("group"), B_POOL.set_index("field_group"), D_POOL.set_index("network")
C_POOL = C_ALL[C_ALL.re_index.isna()].set_index("test_re")                 # the Re of a kind together
C_RE = C_ALL[C_ALL.re_index.notna()].astype({"re_index": int}).set_index("re_index")     # each test Re
C_FLOW = C_FLOW_ALL[C_FLOW_ALL.re_index.isna()]
C_FLOW_RE = C_FLOW_ALL[C_FLOW_ALL.re_index.notna()].astype({"re_index": int})
TEST_RE = list(C_RE.index)
TRAIN_RE = [1, 3, 5, 7]
assert TEST_RE == [0, 2, 4, 6, 8]
assert list(C_RE.test_re) == ["extrapolation", "interpolation", "interpolation", "interpolation", "extrapolation"]
assert len(A_FLOW) == N_FLOWS == 29 and set(A_FLOW.flow) == set(FLOW_IDS)


def check_pool(row, f, name):
    assert len(f) == row.n_flows and f.n_pairs.sum() == row.n_pairs, name
    for col in ("error_single_network", "error_wano"):
        assert abs(pooled_gm(f, col) / row[col] - 1) < 1e-8, (name, col)
    assert abs(row.error_wano / row.error_single_network / row.ratio_wano_over_network - 1) < 1e-8, name
    assert int((f.error_wano < f.error_single_network).sum()) == row.flows_lower, name


for pool, flow, key in ((A_POOL, A_FLOW, "group"), (B_POOL, B_FLOW, "field_group"), (C_POOL, C_FLOW, "test_re"),
                        (C_RE, C_FLOW_RE, "re_index")):
    for name, row in pool.iterrows():
        check_pool(row, flow if name == "all" else flow[flow[key] == name], name)
HIGH = set(flows_of(band=">=1.2"))
assert len(HIGH) == 13 and all(set(f.flow) <= HIGH for f in (B_FLOW, C_FLOW_ALL, D_FLOW))
assert A_POOL.n_pairs["all"] == 410 and list(A_POOL.n_flows[list(BANDS)]) == [BAND_N_FLOWS[b] for b in BANDS]
assert set(A_POOL.seeds) == set(A_FLOW.seeds) == {"three seeds"}                         # panel a: three seeds
for name, row in D_POOL.iterrows():
    f = D_FLOW[D_FLOW.network == name]
    assert len(f) == row.n_flows == 13, name
    assert abs(pooled_gm(f, "ratio_wano_over_network") / row.ratio_wano_over_network - 1) < 1e-8, name
    assert abs(np.median(f.gpu_time_over_wano) - row.gpu_time_over_wano) < 1e-8, name

# ---------------------------------------------------------------------------------------------------------------
# figure and layout (mm from the top left corner)
# ---------------------------------------------------------------------------------------------------------------
fig = new_figure(FIG_H)
cv = canvas_mm(fig)
X0 = 17.0                           # left edge of the plot areas
X1 = 177.0                          # right edge of the plot areas

# ===== a: the overall number and the sigma1 bands ===================================================================
# The two bars of the overall number carry the names of the methods, so the panel needs no key.
A_Y, A_H, A_W = 10.0, 30.0, X1 - X0
ax = axes_mm(fig, X0, A_Y, A_W, A_H)
GROUP_X = {"all": 0.0, "<0.8": 1.90, "0.8-1.2": 3.15, ">=1.2": 4.40}
D_HERO, D_BAND = 0.385, 0.28        # half the distance between the two bars of a group
XA, YA = (-0.86, 5.025), (0.0, 14.0)
ax.set_xlim(*XA)
ax.set_ylim(*YA)
for g, tint in (("<0.8", BAND_ONE_NET), (">=1.2", BAND_SPLIT)):
    ax.axvspan(GROUP_X[g] - 0.625, GROUP_X[g] + 0.625, color=tint, lw=0, zorder=0)
for g, x in GROUP_X.items():
    row = A_POOL.loc[g]
    hero = g == "all"
    w, d = (0.70, D_HERO) if hero else (0.50, D_BAND)
    es, ew = 100 * row.error_single_network, 100 * row.error_wano
    ax.bar(x - d, es, w, color=SINGLE, lw=0, zorder=2)
    if g == "<0.8":                 # WANO trains a single network here: hatched in WANO's colour
        ax.bar(x + d, ew, w, facecolor=WANO_PALE, edgecolor=WANO, hatch="////", lw=0.6, zorder=2)
    else:
        ax.bar(x + d, ew, w, color=WANO, lw=0, zorder=2)
    fs = FS_HERO if hero else FS_TEXT
    ax.annotate(pct(row.error_single_network), (x - d, es), xytext=(0, 2.0), textcoords="offset points", ha="center",
                va="bottom", fontsize=fs, color=SINGLE_DARK, fontweight="bold" if hero else "normal")
    ax.annotate(pct(row.error_wano), (x + d, ew), xytext=(0, 2.0), textcoords="offset points", ha="center",
                va="bottom", fontsize=fs, color=WANO_DARK, fontweight="bold" if hero else "normal")
# the reduction of the overall number: a bracket from the bar of the single network at equal GPU time to WANO's
row = A_POOL.loc["all"]
xb0, xb1 = GROUP_X["all"] - D_HERO, GROUP_X["all"] + D_HERO
yb = 100 * row.error_single_network + 3.75
y_tip = 100 * row.error_wano + 3.15
ax.plot([xb0, xb0, xb1, xb1], [yb - 0.5, yb, yb, y_tip + 0.3], color=WANO_DARK, lw=0.9, zorder=3,
        solid_capstyle="butt", solid_joinstyle="miter")
ax.plot(xb1, y_tip + 0.28, ls="none", marker="v", ms=4.6, mfc=WANO_DARK, mec="none", zorder=3)
ax.text(GROUP_X["all"], yb + 0.55, MINUS + rnd(100 * row.reduction, 0) + "%", ha="center", va="bottom",
        fontsize=FS_HERO + 1, fontweight="bold", color=WANO_DARK)
ax.text(GROUP_X["<0.8"], 3.9, "WANO trains a\nsingle network", ha="center", va="bottom", fontsize=FS_TEXT,
        color=WANO_DARK, linespacing=1.15)
# first line under the axis: the two methods (overall bars) and the bands; second line: what each group holds
ax.set_xticks([-D_HERO, D_HERO] + list(GROUP_X.values()))
ax.set_xticklabels(["Single network", "WANO",
                    f"\nAll {int(A_POOL.n_flows['all'])} flows, {int(A_POOL.n_pairs['all'])} test pairs"]
                   + [f"{BAND_LABEL[b]}\n{int(A_POOL.n_flows[b])} flows" for b in BANDS], linespacing=1.3)
for lab, c in zip(ax.get_xticklabels()[:2], (SINGLE_DARK, WANO_DARK)):
    lab.set_color(c)
ax.tick_params(axis="x", length=0, pad=3.5)
fixed_axis(ax.yaxis, [0, 4, 8, 12], minor=[2, 6, 10, 14])
ax.set_ylabel("Test error (%)")
panel_letter(fig, "a", 0.5, 1.5)
title(fig, 6.0, 1.5, r"All benchmark flows and the three bands of the sensor index $\sigma_1$")

# ===== b: by field ==================================================================================================
B_LET = 52.0                        # top of the panel letter
B_Y, B_H, B_W = 73.0, 63.0, 47.0
X1B = 174.0                         # right edge of the plot areas of b: WANO's number of the last one ends inside
B_GAP = (X1B - X0 - 3 * B_W) / 2
B_YLIM = (0.008, 250.0)             # test error in percent
B_UNIT = 16.0                       # mm between the two columns: flows run from 0 (single network) to 1 (WANO)
B_XLIM = (-1.2, -1.2 + B_W / B_UNIT)
X_MEAN = (-0.24, 1.24)              # ends of the mean line, outside the two columns of flow markers
B_SWARM = dict(d=1.3, step=0.65, reach=1.95)      # flow markers closer than 1.3 mm sit side by side
FIELD_KEY = {"velocity": "u", "pressure": "p", "temperature": "th"}


def slope_axes(x, y, w, h, flows, row, ylim, xlim=B_XLIM, ylabel=False):
    """One line per flow from the test error of the single network at equal GPU time (left) to WANO's (right), in the
    color and marker of the flow's family, dashed where WANO's error is the higher one. Markers that would cover each
    other within a column are set side by side. The geometric means run from just left of the left column to just
    right of the right column, under the lines of the flows, so that every flow stays visible. The decade lines span
    the two columns only and stay clear of the labels of the means."""
    a = axes_mm(fig, x, y, w, h)
    a.set_yscale("log")
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)
    decades = [d for d in (0.01, 0.1, 1, 10, 100) if ylim[0] <= d <= ylim[1]]
    a.hlines(decades, -0.13, 1.13, color=GRID, lw=0.6, zorder=0)
    flows = flows.sort_values("error_single_network")
    mm_dec = h / np.log10(ylim[1] / ylim[0])                       # mm per decade
    unit = w / (xlim[1] - xlim[0])                                 # mm per unit of x
    x0s = swarm(np.log10(flows.error_single_network.to_numpy(float)) * mm_dec, **B_SWARM) / unit
    x1s = 1 + swarm(np.log10(flows.error_wano.to_numpy(float)) * mm_dec, **B_SWARM) / unit
    for xa, xb, (_, r) in zip(x0s, x1s, flows.iterrows()):
        lower = r.error_wano < r.error_single_network
        m, c = flow_marker(r.flow), flow_color(r.flow)
        ys = [100 * r.error_single_network, 100 * r.error_wano]
        a.plot([xa, xb], ys, color=c, lw=0.9, ls="-" if lower else (0, (2.6, 1.8)), zorder=2,
               solid_capstyle="round")
        a.plot([xa, xb], ys, ls="none", marker=m, ms=marker_size(m, 3.6), mfc=c, mec="white", mew=0.4, zorder=5)
    gb, gw = 100 * row.error_single_network, 100 * row.error_wano
    a.plot(X_MEAN, [gb, gw], color=INK, lw=2.2, zorder=1, solid_capstyle="butt")
    a.plot(X_MEAN[0], gb, ls="none", marker="s", ms=6.6, mfc=SINGLE, mec=INK, mew=0.9, zorder=6)
    a.plot(X_MEAN[1], gw, ls="none", marker="o", ms=7.4, mfc=WANO, mec=INK, mew=0.9, zorder=6)
    a.annotate(pct(row.error_single_network), (X_MEAN[0], gb), xytext=(-6.5, 0), textcoords="offset points",
               ha="right", va="center", fontsize=FS_TEXT, color=INK, zorder=7)
    a.annotate(pct(row.error_wano), (X_MEAN[1], gw), xytext=(6.5, 0), textcoords="offset points", ha="left",
               va="center", fontsize=FS_TEXT, color=WANO_DARK, fontweight="bold", zorder=7, annotation_clip=False)
    a.set_xticks([0, 1])
    a.set_xticklabels(["Single\nnetwork", "WANO"], linespacing=1.15)
    a.tick_params(axis="x", length=0, pad=3.5)
    fixed_axis(a.yaxis, decades, minor=log_minor(*ylim))
    if ylabel:
        a.set_ylabel("Test error (%)")
    else:
        a.tick_params(axis="y", labelleft=False)
    return a


for i, (name, key) in enumerate(FIELD_KEY.items()):
    row = B_POOL.loc[name]
    x = X0 + i * (B_W + B_GAP)
    slope_axes(x, B_Y, B_W, B_H, B_FLOW[B_FLOW.field_group == name], row, B_YLIM, ylabel=i == 0)
    # above the chart: the field at the left, the reduction at the right and the count of flows under it
    text_mm(fig, x, B_Y - 11.6, FIELD_LABEL[key], fontsize=FS_TITLE, color=INK)
    text_mm(fig, x + B_W, B_Y - 12.35, MINUS + rnd(100 * row.reduction, 0) + "%", fontsize=FS_BIG,
            fontweight="bold", color=WANO_DARK, ha="right")
    text_mm(fig, x + B_W, B_Y - 6.9, f"lower in {int(row.flows_lower)} of {int(row.n_flows)} flows",
            fontsize=FS_TEXT, color=MUTED, ha="right")
panel_letter(fig, "b", 0.5, B_LET)
title(fig, 6.0, B_LET, rf"By field: the {int(A_POOL.n_flows['>=1.2'])} flows with {BAND_LABEL['>=1.2']}")
# key of the families (b and the lower plot of c), under the three charts
fig.legend(handles=family_handles(ms=5.2, include_dns=False), loc="upper center", ncol=5,
           bbox_to_anchor=(mm_to_fig(fig, 0.5 * WIDTH_MM, B_Y + B_H + 9.4)), columnspacing=1.2, handlelength=0.9,
           handletextpad=0.4, borderaxespad=0, borderpad=0)

# ===== c: along the Reynolds-number range ===========================================================================
C_LET = 153.0
C_Y, C_H = C_LET + 20.5, 24.0       # errors of the two methods
R_Y, R_H = C_Y + C_H + 3.0, 20.0    # error ratio of every flow
C_W = 76.0
XC = (-0.62, 8.62)
TRAIN_LO, TRAIN_HI = TRAIN_RE[0], TRAIN_RE[-1]


def cx(i: float) -> float:
    """mm position of the Re index i."""
    return X0 + (i - XC[0]) / (XC[1] - XC[0]) * C_W


ec = axes_mm(fig, X0, C_Y, C_W, C_H)
ec.set_yscale("log")
ec.set_xlim(*XC)
EC_YLIM = (0.6, 50.0)
ec.set_ylim(*EC_YLIM)
er = axes_mm(fig, X0, R_Y, C_W, R_H)
er.set_yscale("log")
er.set_xlim(*XC)
R_YLIM = (0.075, 1.6)
er.set_ylim(*R_YLIM)
for a in (ec, er):                  # outside the range of the training Re: shaded
    a.axvspan(XC[0], TRAIN_LO, color=OUTSIDE, lw=0, zorder=0)
    a.axvspan(TRAIN_HI, XC[1], color=OUTSIDE, lw=0, zorder=0)

xs = np.array(TEST_RE, float)
ec.plot(xs, 100 * C_RE.error_single_network, color=SINGLE, lw=1.5, marker="s", ms=6.0, mfc=SINGLE, mec="white",
        mew=0.7, zorder=3)
ec.plot(xs, 100 * C_RE.error_wano, color=WANO, lw=1.5, marker="o", ms=6.6, mfc=WANO, mec="white", mew=0.7, zorder=4)
mid = TEST_RE[len(TEST_RE) // 2]    # the two lines are named at the middle test Re
ec.annotate("Single network", (mid, 100 * C_RE.error_single_network[mid]), xytext=(0, 5.8),
            textcoords="offset points", ha="center", va="bottom", fontsize=FS_TEXT, color=SINGLE_DARK)
ec.annotate("WANO", (mid, 100 * C_RE.error_wano[mid]), xytext=(0, -6.4), textcoords="offset points", ha="center",
            va="top", fontsize=FS_TEXT, color=WANO_DARK)
tri, = ec.plot(TRAIN_RE, [0.0] * 4, transform=ec.get_xaxis_transform(), ls="none", marker="^", ms=5.0, mfc=INK,
               mec="none", clip_on=False, zorder=6, label=r"Training $\mathrm{Re}$")
fixed_axis(ec.yaxis, [1, 10], minor=log_minor(*EC_YLIM))
ec.set_ylabel("Test error (%)")
ec.set_xticks(range(9))
ec.tick_params(axis="x", labelbottom=False, length=0)
ec.legend(handles=[tri], loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, handletextpad=0.4,
          borderaxespad=0.15)

er.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2.6, 1.8)), zorder=1)
MM_X = C_W / (XC[1] - XC[0])                           # mm per unit of the Re index
MM_Y = R_H / np.log10(R_YLIM[1] / R_YLIM[0])           # mm per decade of the ratio


for i in TEST_RE:
    row = C_RE.loc[i]
    er.add_patch(Rectangle((i - 0.47, row.ci95_lo), 0.94, row.ci95_hi - row.ci95_lo, facecolor=WANO_LIGHT,
                           alpha=0.55, edgecolor="none", zorder=1.5))
    er.plot([i - 0.47, i + 0.47], [row.ratio_wano_over_network] * 2, color=WANO, lw=1.6, zorder=2,
            solid_capstyle="butt")
    f = C_FLOW_RE[C_FLOW_RE.re_index == i]
    off = swarm(np.log10(f.ratio_wano_over_network.to_numpy(float)) * MM_Y) / MM_X
    for o, (_, r) in zip(off, f.iterrows()):
        m = flow_marker(r.flow)
        er.plot(i + o, r.ratio_wano_over_network, ls="none", marker=m, ms=marker_size(m, 3.4),
                mfc=flow_color(r.flow), mec="white", mew=0.35, zorder=3)
fixed_axis(er.yaxis, [0.1, 1], minor=log_minor(*R_YLIM), labels=["0.1", "1"])
er.set_ylabel("Error ratio")
er.set_xticks(range(9))
er.set_xticklabels(["lowest"] + [""] * 7 + ["highest"])
er.set_xlabel(r"Reynolds number $\mathrm{Re}$ of each flow")
fig.align_ylabels([ec, er])

# the pooled error ratio of each kind of test Re, in two lines above the plots; the swatches are the backgrounds of
# the plots (white between the training Re, shaded outside their range)
C_ROWS = (("interpolation", r"Interpolation $\mathrm{Re}$", C_LET + 13.1, "white"),
          ("extrapolation", r"Extrapolation $\mathrm{Re}$", C_LET + 17.7, OUTSIDE))
t_kind = [text_mm(fig, X0 + 5.4, y, s, fontsize=FS_TEXT, color=INK, va="baseline") for _, s, y, _ in C_ROWS]
x_ratio = X0 + 5.4 + max(width_mm(fig, t) for t in t_kind) + 3.0
for kind, _, y, face in C_ROWS:
    cv.add_patch(Rectangle((X0 + 0.2, y - 2.55), 3.8, 2.9, facecolor=face, edgecolor=SWATCH_EDGE, lw=0.5))
    t = text_mm(fig, x_ratio, y, "error ratio", fontsize=FS_TEXT, color=INK, va="baseline")
    text_mm(fig, x_ratio + width_mm(fig, t) + 1.3, y, rnd(C_POOL.loc[kind].ratio_wano_over_network, 2),
            fontsize=FS_BIG, fontweight="bold", color=WANO_DARK, va="baseline")
panel_letter(fig, "c", 0.5, C_LET)
title(fig, 6.0, C_LET, "Inside and outside the range of\nthe training Reynolds numbers")

# ===== d: stronger single networks ==================================================================================
# One row per network, in the order of the text and the legend: the name and WANO's pooled error ratio on the upper
# line, the ratio with its interval on the lower line of the left axes, and the GPU time of the network on the right
# axes.
# The first row is the single network at equal GPU time of a to c (the reference), set off from the four stronger
# networks by a rule.
D_LET_X = 99.5                      # left edge of the panel letter
D_X = D_LET_X + 9.0                 # left edge of the ratio axes
D_Y = C_LET + 11.5
D_H = R_Y + R_H - D_Y               # down to the lower axis of c
D_GAP, D_WG = 7.5, 22.0
D_W = X1 - D_X - D_GAP - D_WG
NAME_D = {"single network (equal GPU time)": "Single network (a–c)", "width 512": "Width 512",
          "best single network": "Best single network", "equal parameters": "Equal parameters",
          "dense collocation": "Dense collocation"}
ORDER_D = ["single network (equal GPU time)", "width 512", "equal parameters", "dense collocation",
           "best single network"]
assert ORDER_D[0] == "single network (equal GPU time)" and set(ORDER_D) == set(NAME_D)
SET_OFF = 0.30                      # extra room between the reference row and the stronger networks
ROW = {n: float(len(ORDER_D) - 1 - i) for i, n in enumerate(ORDER_D)}     # y of the row, first row on top
ROW[ORDER_D[0]] += SET_OFF
Y_D = (-0.46, len(ORDER_D) - 0.30 + SET_OFF)
Y_MARK, Y_NAME = -0.20, 0.10        # the marker and the baseline of the name within a row
Y_RULE = len(ORDER_D) - 2 + 0.66    # between the reference row and the first stronger network


def dy(v: float) -> float:
    """mm position of the height v of the rows."""
    return D_Y + (Y_D[1] - v) / (Y_D[1] - Y_D[0]) * D_H


dx = axes_mm(fig, D_X, D_Y, D_W, D_H)
dx.set_xscale("log")
dx.set_xlim(0.27, 1.0)
dx.set_ylim(*Y_D)
gx = axes_mm(fig, D_X + D_W + D_GAP, D_Y, D_WG, D_H)
gx.set_xscale("log")
gx.set_xlim(1.0, 40.0)
gx.set_ylim(*Y_D)
for name in ORDER_D:
    row = D_POOL.loc[name]
    y = ROW[name]
    dx.plot([row.ci95_lo, row.ci95_hi], [y + Y_MARK] * 2, color=WANO, lw=1.4, zorder=2, solid_capstyle="butt")
    dx.plot(row.ratio_wano_over_network, y + Y_MARK, ls="none", marker="o", ms=5.8, mfc=WANO, mec="white", mew=0.7,
            zorder=3)
    dx.text(0.0, y + Y_NAME, NAME_D[name], transform=dx.get_yaxis_transform(), ha="left", va="baseline",
            fontsize=FS_TEXT, color=INK)
    dx.text(0.975, y + Y_NAME, rnd(row.ratio_wano_over_network, 2), transform=dx.get_yaxis_transform(), ha="right",
            va="baseline", fontsize=FS_TEXT, color=WANO_DARK, fontweight="bold")
    g = row.gpu_time_over_wano
    gx.plot([1.0, g], [y + Y_MARK] * 2, color=SINGLE, lw=2.6, zorder=2, solid_capstyle="butt")
    gx.plot(g, y + Y_MARK, ls="none", marker="s", ms=5.2, mfc=SINGLE, mec=SINGLE_DARK, mew=0.7, zorder=3,
            clip_on=False)
    gx.text(0.10, y + Y_NAME, rnd(g, 2 if g < 2 else 1) + "×", transform=gx.get_yaxis_transform(), ha="left",
            va="baseline", fontsize=FS_TEXT, color=INK)
for a, edge in ((dx, "right"), (gx, "left")):       # the line at 1: equal error, and WANO's own GPU time
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.spines[edge].set_visible(True)
    a.spines[edge].set_color(MUTED if a is dx else WANO)
    a.spines[edge].set_linewidth(0.6 if a is dx else 0.9)
dx.spines["right"].set_linestyle((0, (2.6, 1.8)))
cv.plot([D_X, X1], [dy(Y_RULE)] * 2, color=RULE, lw=0.5, solid_capstyle="butt")
text_mm(fig, D_X + D_W + D_GAP, D_Y - 0.9, "WANO", fontsize=FS_TEXT, color=WANO_DARK, ha="center", va="bottom")
fixed_axis(dx.xaxis, [0.3, 0.5, 1], minor=[0.4, 0.6, 0.7, 0.8, 0.9], labels=["0.3", "0.5", "1"])
fixed_axis(gx.xaxis, [1, 10], minor=[2, 3, 4, 5, 6, 7, 8, 9, 20, 30, 40])
dx.set_xlabel("Error ratio")
gx.set_xlabel("GPU time\nrelative to WANO", linespacing=1.15, loc="right")       # right-aligned: ends at X1
panel_letter(fig, "d", D_LET_X, C_LET)
title(fig, D_LET_X + 5.5, C_LET, "Against stronger single networks")

save(fig, "Fig5")
