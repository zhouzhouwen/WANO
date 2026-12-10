"""Fig. 4 - The sensor index predicts the gain from splitting (drawn from source_data/Fig4_{a,b,c}.csv).

a  error ratio r = split chain / single network at equal GPU time against sigma1: the 29 benchmark flows and the 15
   DNS flows (open hexagons, each named by the number of its id), three-seed geometric means with the range over the
   seeds; the Spearman rho of the benchmark flows and its exact two-sided permutation P
   (wano.statistics.spearman_exact_p)
b  pooled r by sigma1 band (three seeds) and, for sigma1 < 0.8, the split chain over the single network that WANO trains
   there (same steps, three seeds), with W/T/L and the Wilcoxon P
c  test error of the split chain against that of the single network at equal GPU time, one point per test pair (flow x
   test Re x field group, seed 0), one axes per sigma1 band, with the band geometric means, under a heading that names
   the comparison and the seed

The right edges of a, of the rows of b and of c are one line (RIGHT), the left edges of a and c another (LEFT).

The printed numbers are the rounded values of the source data: rho and its exact P are computed from the per-flow ratios
of a, the band geometric means of c from its test pairs, and the pooled ratios of b are checked against the rows of a.

    python scripts/paper/fig4.py        # Fig4.pdf and Fig4.png in the figure folder (wano_style.py)
"""
from __future__ import annotations

import itertools
import math
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))           # the repository: wano.statistics
from wano_style import *  # noqa: E402,F401,F403
from wano_style import source  # noqa: E402
from wano.statistics import spearman_exact_p  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Annotation, Text  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy import stats  # noqa: E402

MINUS = "−"
FIG_H = 230.0
LEFT, RIGHT = 22.0, 178.0                    # left edge of the axes of a and c, right edge of a, b and c (mm)


def power_of_ten(m: str, e: int) -> str:
    """m × 10^e with the exponent as a superscript in the text font."""
    return rf"{m} × 10$^{{\mathdefault{{{e}}}}}$".replace("-", MINUS)


def fmt_p(p: float) -> str:
    """P as the paper prints it: two decimals from 0.1, three decimals down to 0.001, below that one significant digit
    times a power of ten (never 0.000)."""
    if p >= 0.0995:
        return f"{p:.2f}"
    if p >= 0.00095:
        return f"{p:.3f}"
    e = math.floor(math.log10(p))
    m = round(p / 10.0 ** e)
    if m == 10:
        m, e = 1, e + 1
    return power_of_ten(str(m), e)


def fmt_p_two_digits(p: float) -> str:
    """P of rho: two significant digits times a power of ten."""
    e = math.floor(math.log10(p))
    m = p / 10.0 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return power_of_ten(f"{m:.1f}", e)


def plain(s: str) -> str:
    """The text of a formatted P as the source data spell it (2 x 10^-4)."""
    return s.replace(r"10$^{\mathdefault{", "10^").replace("}}$", "").replace("×", "x").replace(MINUS, "-")


def fixed_axis(axis, major, minor=None, labels=None):
    axis.set_major_locator(FixedLocator(major))
    axis.set_major_formatter(FixedFormatter(labels or [f"{m:g}" for m in major]))
    axis.set_minor_locator(FixedLocator(minor) if minor else NullLocator())
    axis.set_minor_formatter(NullFormatter())


def gmean(v) -> float:
    return float(np.exp(np.log(np.asarray(v, float)).mean()))


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
flows_all = source("Fig4_a").set_index("flow", drop=False)
flows = flows_all[flows_all.is_dns == 0]
dns = flows_all[flows_all.is_dns == 1]
assert tuple(flows.flow) == FLOW_IDS and tuple(dns.flow) == DNS_IDS
assert all(r.band == band_of(r.sigma1) and (r.dim == 3) == is_3d(r.flow) for r in flows_all.itertuples())
sp = spearman_exact_p(flows.sigma1.astype(float), np.log(flows.r_gm.astype(float)))   # exact permutation P
assert abs(sp["rho"] - stats.spearmanr(flows.sigma1.astype(float), np.log(flows.r_gm.astype(float))).statistic) < 1e-12
RHO, P_RHO, N_RHO = sp["rho"], sp["p_two"], len(flows)

src_b = source("Fig4_b").set_index("entry")
assert list(src_b.index) == [1, 2, 3, 4] and list(src_b.band) == list(BANDS) + [BANDS[0]]
assert set(src_b.seeds) == {"three seeds"}                 # the group headings of b name the seeds
for e, band in zip((1, 2, 3), BANDS):                 # the pooled r of a band from the flows of a
    sub = flows[flows.band == band]
    pooled = np.exp(np.sum(sub.n_pairs * np.log(sub.r_gm)) / sub.n_pairs.sum())
    assert abs(pooled / src_b.pooled[e] - 1) < 1e-8 and len(sub) == src_b.n_flows[e] == BAND_N_FLOWS[band]
    assert [int((sub.outcome == v).sum()) for v in "WTL"] == [src_b.W[e], src_b["T"][e], src_b.L[e]]

pairs = source("Fig4_c")
assert set(pairs.flow) == set(FLOW_IDS)
assert (pairs.groupby("flow").size().reindex(flows.flow).to_numpy() == flows.n_pairs.to_numpy()).all()

# ---------------------------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------------------------
fig = new_figure(FIG_H)
TINT = {"<0.8": BAND_ONE_NET, "0.8-1.2": None, ">=1.2": BAND_SPLIT}

# ===== a: r against sigma1 =====================================================================================
AX_A = (LEFT, 7.0, RIGHT - LEFT, 80.0)
ax = axes_mm(fig, *AX_A)
XMIN, XMAX, YMIN, YMAX = 0.09, 6.2, 0.13, 5.0
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(XMIN, XMAX)
ax.set_ylim(YMIN, YMAX)
shade_bands(ax, XMIN, XMAX, labels=True, y_text=0.975)
ax.axhline(1.0, color=MUTED, lw=0.7, zorder=1)

MS = 5.6                                     # marker size (pt) of a circle; other shapes scaled to look as heavy
HEX_MS, HEX_MEW = 8.0, 1.0                   # open hexagon of a DNS flow: vertex to vertex and outline (pt)
DNS_OPEN = dict(marker="h", mfc="none", mec=DNS_COLOR, mew=HEX_MEW)
AX_W, AX_H = AX_A[2], AX_A[3]
MM_PER_DEC_X, MM_PER_DEC_Y = AX_W / math.log10(XMAX / XMIN), AX_H / math.log10(YMAX / YMIN)
HEX_TIP = 10 ** (HEX_MS / 2 / PT_PER_MM / MM_PER_DEC_Y)     # r at the top vertex of a hexagon over r at its centre
# Layers. DNS flows: open hexagons (3) without a face, so that a hexagon never hides a marker or another hexagon
# (DNS2 and DNS14 overlap), and their seed bars (2) drawn outside the hexagon only. Benchmark flows: seed bars (3.5)
# and markers (4) over the hexagons, so that a bar that crosses a hexagon shows over its whole range (I4 over DNS1
# and DNS10). T1 (sigma1 1.721, r 0.656) lies inside the hexagon of DNS3 (1.720, 0.662): the outline of that hexagon
# is drawn again over the T1 marker (4.5), whose corners reach it, and the bar of T1 over the outline (4.6).
INSIDE = {"T1": "DNS3"}                      # benchmark flow -> the DNS flow whose hexagon holds its marker
for f, d in INSIDE.items():
    assert abs(math.log(flows.sigma1[f] / dns.sigma1[d])) < 0.01 and abs(math.log(flows.r_gm[f] / dns.r_gm[d])) < 0.02
for fam in FAMILY_LETTERS:
    sub = flows[flows.family == fam]
    col, mk = FAMILY_COLOR[fam], FAMILY_MARKER[fam]
    for part, z in ((sub[~sub.flow.isin(INSIDE)], 3.5), (sub[sub.flow.isin(INSIDE)], 4.6)):
        ax.vlines(part.sigma1, part.r_seed_min, part.r_seed_max, color=col, lw=1.0, zorder=z)
    ax.plot(sub.sigma1, sub.r_gm, ls="none", marker=mk, ms=marker_size(mk, MS), mfc=col, mec="white", mew=0.5,
            zorder=4)
for r in dns.itertuples():                   # the seed range below and above the hexagon
    for lo, hi in ((r.r_seed_min, r.r_gm / HEX_TIP), (r.r_gm * HEX_TIP, r.r_seed_max)):
        if hi > lo:
            ax.vlines(r.sigma1, lo, hi, color=DNS_COLOR, lw=1.0, zorder=2)
ax.plot(dns.sigma1, dns.r_gm, ls="none", ms=HEX_MS, zorder=3, **DNS_OPEN)
holders = dns.loc[list(INSIDE.values())]
ax.plot(holders.sigma1, holders.r_gm, ls="none", ms=HEX_MS, zorder=4.5, **DNS_OPEN)

fixed_axis(ax.xaxis, [0.1, 0.2, 0.5, 0.8, 1, 1.2, 2, 5], minor=[0.3, 0.4, 0.6, 0.7, 0.9, 3, 4, 6])
fixed_axis(ax.yaxis, [0.2, 0.5, 1, 2, 5], minor=[0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 3, 4])
ax.set_xlabel(r"Sensor index $\sigma_1$", labelpad=2.5)
ax.set_ylabel("Error ratio $r$\n(split chain ÷ single network)", labelpad=3, linespacing=1.25)

# benchmark flow -> (offset of the label from the marker in points, ha, va, leader line from the label to the marker)
LABELS = {
    "S1": ((6.0, 0.0), "left", "center", False),
    "S2": ((6.0, 0.0), "left", "center", False),
    "I1": ((-6.0, 0.0), "right", "center", False),
    "I6": ((6.5, 0.0), "left", "center", False),
    "P5": ((6.0, -3.5), "left", "center", False),         # clear of the line r = 1 and of the bar of O5
    "T1": ((-8.0, -22.5), "right", "center", True),        # T1 sits inside the hexagon of DNS3
    "S6": ((-6.0, 0.0), "right", "center", False),
    "T3": ((0.0, 11.0), "center", "bottom", False),
    "T6": ((5.0, 5.5), "left", "bottom", False),
}
# DNS flow -> centre of its number (the id without "DNS") from the centre of the hexagon (points): beside the hexagon,
# clear of every marker, bar, line and text of the panel (checked below)
DNS_NUMBER = {
    "DNS1": (-8.25, 0.0), "DNS2": (-8.25, -3.0), "DNS3": (8.25, 0.0), "DNS4": (-8.25, 0.0), "DNS5": (-8.25, 0.0),
    "DNS6": (-8.25, 0.0), "DNS7": (8.25, 0.0), "DNS8": (8.2, -0.7), "DNS9": (8.25, 0.7), "DNS10": (10.45, 5.0),
    "DNS11": (-10.35, 1.8), "DNS12": (10.6, -5.5), "DNS13": (-13.5, -4.5), "DNS14": (10.45, 0.0),
    "DNS15": (-10.45, -1.2),
}
assert tuple(DNS_NUMBER) == tuple(sorted(DNS_IDS, key=lambda f: int(f[3:]))) and set(DNS_NUMBER) == set(DNS_IDS)
assert set(LABELS) | set(DNS_NUMBER) == set(flows_all[flows_all.labelled_on_figure].flow)
label_texts = []
for name, ((ox, oy), ha, va, leader) in LABELS.items():
    row = flows_all.loc[name]
    arrow_kw = None
    if leader:                                 # a thin line that ends at the lower edge of the triangle of T1
        arrow_kw = dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1.0, shrinkB=3.2)
    label_texts.append(ax.annotate(flow_label(name), (row.sigma1, row.r_gm), xytext=(ox, oy),
                                   textcoords="offset points", ha=ha, va=va, fontsize=FS_TEXT, color=INK,
                                   arrowprops=arrow_kw, zorder=6))
number_texts = {}
for name, (ox, oy) in DNS_NUMBER.items():
    row = dns.loc[name]
    number_texts[name] = ax.annotate(name[3:], (row.sigma1, row.r_gm), xytext=(ox, oy), textcoords="offset points",
                                     ha="center", va="center", fontsize=FS_TEXT, color=INK, zorder=6)
tr = blended_transform_factory(ax.transAxes, ax.transData)
side_texts = [ax.text(0.992, 1.07, "splitting hurts ↑", transform=tr, ha="right", va="bottom", fontsize=FS_TEXT,
                      color=MUTED),
              ax.text(0.992, 0.935, "splitting helps ↓", transform=tr, ha="right", va="top", fontsize=FS_TEXT,
                      color=MUTED)]
RHO_TEXT = f"{RHO:.2f}".replace("-", MINUS)
P_RHO_TEXT = fmt_p_two_digits(P_RHO)
side_texts.append(ax.text(0.992, 0.885,
                          f"Spearman $\\rho$ = {RHO_TEXT}\n$P$ = {P_RHO_TEXT}\n$n$ = {N_RHO} benchmark flows",
                          transform=ax.transAxes, ha="right", va="top", fontsize=FS_LABEL, color=INK,
                          linespacing=1.4))

handles = family_handles(ms=MS, include_dns=False, edge="white", letters=True)
handles.append(Line2D([], [], ls="none", ms=HEX_MS * 0.95, label="DNS  Direct numerical simulations (4 = DNS4)",
                      **DNS_OPEN))
handles.append(Line2D([], [], ls="none", marker="|", ms=8.0, mew=1.0, color=MUTED, label="Range over three seeds"))
legend_a = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=FS_LEGEND,
                     handlelength=1.3, handletextpad=0.6, labelspacing=0.42, borderaxespad=0.7, borderpad=0.3)


def check_panel_a():
    """No DNS number touches a marker, a seed bar, a line, a text or the key of panel a (0.3 mm clear; 0.5 mm from
    another number), each number lies nearer to its own hexagon than to any other, and no flow label touches a
    hexagon. Boxes in mm of the plot area."""
    rd = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()

    def box_of(artist):                        # the text alone (an annotation's extent includes its leader)
        if isinstance(artist, Annotation):
            artist.update_positions(rd)
        bb = (Text.get_window_extent(artist, rd) if isinstance(artist, Text) else artist.get_window_extent(rd))
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        return x0 * AX_W, x1 * AX_W, y0 * AX_H, y1 * AX_H

    def leader_of(t):                          # points along the leader of an annotation (mm), or none
        if t.arrow_patch is None:
            return []
        v = inv.transform(t.arrow_patch.get_path().vertices)       # the patch path is in display coordinates
        return [((v[0, 0] + (v[-1, 0] - v[0, 0]) * k / 40) * AX_W, (v[0, 1] + (v[-1, 1] - v[0, 1]) * k / 40) * AX_H)
                for k in range(41)]

    def digits_box(t):                         # the digits only: cap height about the centre of the text box
        x0, x1, y0, y1 = box_of(t)
        h = 0.716 * FS_TEXT / PT_PER_MM
        return x0, x1, (y0 + y1) / 2 - h / 2, (y0 + y1) / 2 + h / 2

    def hits(a, b, pad):
        return not (a[1] + pad <= b[0] or a[0] - pad >= b[1] or a[3] + pad <= b[2] or a[2] - pad >= b[3])

    xm = lambda s: math.log10(s / XMIN) * MM_PER_DEC_X                       # noqa: E731
    ym = lambda v: math.log10(v / YMIN) * MM_PER_DEC_Y                       # noqa: E731
    hw, hh = (0.433 * HEX_MS + HEX_MEW / 2) / PT_PER_MM, (HEX_MS + HEX_MEW) / 2 / PT_PER_MM
    hexagons = {r.flow: (xm(r.sigma1) - hw, xm(r.sigma1) + hw, ym(r.r_gm) - hh, ym(r.r_gm) + hh)
                for r in dns.itertuples()}
    obstacles = dict(hexagons)
    for r in flows.itertuples():
        m = (marker_size(FAMILY_MARKER[r.family], MS) / 2 + 0.25) / PT_PER_MM
        obstacles[r.flow] = (xm(r.sigma1) - m, xm(r.sigma1) + m, ym(r.r_gm) - m, ym(r.r_gm) + m)
    for r in flows_all.itertuples():
        obstacles[f"bar of {r.flow}"] = (xm(r.sigma1) - 0.18, xm(r.sigma1) + 0.18, ym(r.r_seed_min),
                                         ym(r.r_seed_max))
    obstacles["line r = 1"] = (0.0, AX_W, ym(1.0) - 0.12, ym(1.0) + 0.12)
    for e in BAND_EDGES:
        obstacles[f"line sigma1 = {e}"] = (xm(e) - 0.1, xm(e) + 0.1, 0.0, AX_H)
    for t in label_texts + side_texts + [t for t in ax.texts if t.get_text() in ("single network", "split →")]:
        obstacles[f"text {t.get_text()[:12]!r}"] = box_of(t)
    obstacles["key"] = box_of(legend_a)
    nums = {f: digits_box(t) for f, t in number_texts.items()}
    for f, b in nums.items():
        assert 0.5 < b[0] and b[1] < AX_W - 0.5 and 0.5 < b[2] and b[3] < AX_H - 0.5, ("number outside", f)
        for o, ob in obstacles.items():
            assert not hits(b, ob, 0.3), ("number on", f, o)
        cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        near = min(hexagons, key=lambda h: math.dist((cx, cy), ((hexagons[h][0] + hexagons[h][1]) / 2,
                                                                (hexagons[h][2] + hexagons[h][3]) / 2)))
        assert near == f, ("number nearer to another hexagon", f, near)
    for f, g in itertools.combinations(nums, 2):
        assert not hits(nums[f], nums[g], 0.5), ("numbers touch", f, g)
    for t in label_texts:
        for h, hb in hexagons.items():
            assert not hits(box_of(t), hb, 0.2), ("label on a hexagon", t.get_text(), h)
    for t in label_texts:                       # a leader (T1) crosses no other marker, hexagon, number or text
        own = {f for f, u in zip(LABELS, label_texts) if u is t}
        own |= {INSIDE[f] for f in own if f in INSIDE}          # the leader of T1 ends inside the hexagon of DNS3
        for x, y in leader_of(t)[2:-2]:
            for o, ob in {**obstacles, **{f"number {f}": b for f, b in nums.items()}}.items():
                if o in own or o.startswith("bar of"):
                    continue
                assert not hits((x, x, y, y), ob, 0.15), ("leader on", t.get_text(), o)


check_panel_a()
panel_letter(fig, "a", 1.0, 1.0)

# ===== b: pooled r by band ======================================================================================
B_TOP, B_SLOT = 102.0, 6.4                      # top of the first slot (mm) and slot height
SLOTS = 6                                       # 0 header 1, 1-3 bands, 4 header 2, 5 one-network row
B_X0, B_W = 50.0, 54.0                          # the ratio axis (mm)
bx = axes_mm(fig, B_X0, B_TOP, B_W, SLOTS * B_SLOT)
bx.set_xscale("log")
BX_MIN, BX_MAX = 0.28, 2.4
bx.set_xlim(BX_MIN, BX_MAX)
bx.set_ylim(SLOTS - 0.5, -0.5)
bx.spines["left"].set_visible(False)
bx.set_facecolor("none")                       # the row tints of the figure show through
bx.tick_params(axis="y", left=False, labelleft=False)
fixed_axis(bx.xaxis, [0.3, 0.5, 1, 2], minor=[0.4, 0.6, 0.7, 0.8, 0.9])
bx.set_xlabel("Pooled error ratio $r$", labelpad=2.5)
for y0, y1 in ((0.5, 3.5), (4.5, 5.5)):
    bx.vlines(1.0, y0, y1, color=MUTED, lw=0.7, zorder=1)

ROW_X0, HEAD_X, ROW_X = 2.0, 4.0, 8.0            # left edge of the row tints, group headings and row labels (mm)
COL_RATIO, COL_WTL, COL_P = 109.0, 152.0, 163.0  # text columns (mm): left edge, centre, left edge


def slot_y(k: float) -> float:
    """mm from the top of the figure of the centre of slot k."""
    return B_TOP + (k + 0.5) * B_SLOT


def cell(x: float, k: float, s: str, **kw):
    """Text of slot k on a common baseline (capital letters centred in the slot), whatever its sub- or superscripts."""
    return text_mm(fig, x, slot_y(k) + 0.358 * FS_TEXT / PT_PER_MM, s, va="baseline", **kw)


ROWS = {1: 1, 2: 2, 3: 3, 4: 5}                 # entry -> slot
PRINTED_B = {}
for e, k in ROWS.items():
    r = src_b.loc[e]
    if TINT[r.band]:
        fig.add_artist(Rectangle(mm_to_fig(fig, ROW_X0, slot_y(k) + B_SLOT / 2), (RIGHT - ROW_X0) / WIDTH_MM,
                                 B_SLOT / FIG_H, transform=fig.transFigure, color=TINT[r.band], lw=0, zorder=-5))
    cell(ROW_X, k, BAND_LABEL[r.band] + f" ({r.n_flows} flows)")
    one = e == 4
    style = dict(marker="D", ms=marker_size("D", 6.0), mfc=SINGLE, mec=INK, mew=0.6) if one else \
        dict(marker="o", ms=6.0, mfc=WANO, mec="white", mew=0.5)
    bx.hlines(k, r.ci_lo, r.ci_hi, color=SINGLE_DARK if one else WANO, lw=1.4, zorder=2)
    bx.plot(r.pooled, k, ls="none", zorder=3, **style)
    ratio_text = f"{r.pooled:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
    wtl_text = f"{r.W}/{r['T']}/{r.L}"
    p_text = fmt_p(r.wilcoxon_P_two_sided)
    assert (ratio_text, wtl_text, plain(p_text)) == (r.printed_ratio, r.printed_WTL, r.printed_P), e
    PRINTED_B[e] = (ratio_text, wtl_text, plain(p_text))
    cell(COL_RATIO, k, ratio_text)
    cell(COL_WTL, k, wtl_text, ha="center")
    cell(COL_P, k, p_text)
cell(HEAD_X, 0, f"Split chain ÷ single network, equal GPU time, {src_b.seeds[1]}", color=MUTED)
cell(HEAD_X, 4, f"Split chain ÷ the single network that WANO trains, same steps, {src_b.seeds[4]}", color=MUTED)
cell(COL_RATIO, 0, "Pooled ratio [95% CI]")                # the column heads share the line of the first group head
cell(COL_WTL, 0, "W/T/L", ha="center")
cell(COL_P, 0, r"$P$")
panel_letter(fig, "b", 1.0, B_TOP - 5.5)

# ===== c: test pairs at seed 0 ==================================================================================
C_HEAD, C_SIZE = 162.7, 47.0                    # centre line of the heading (mm) and side of a plot
C_TOP, C_X0, C_GAP = C_HEAD + 7.8, LEFT, (RIGHT - LEFT - 3 * C_SIZE) / 2
LIM = (0.003, 3000.0)                           # percent
NAMED, UNNAMED = [0.01, 1, 100], [0.1, 10, 1000]      # every second decade is named, the others carry a short tick
PRINTED_C = {}
for i, band in enumerate(BANDS):
    cx = axes_mm(fig, C_X0 + i * (C_SIZE + C_GAP), C_TOP, C_SIZE, C_SIZE)
    cx.set_xscale("log")
    cx.set_yscale("log")
    cx.set_xlim(*LIM)
    cx.set_ylim(*LIM)
    cx.set_aspect("equal", adjustable="box")
    if TINT[band]:
        cx.set_facecolor(TINT[band])
    sub = pairs[pairs.band == band]
    n_flows, n_pairs = sub.flow.nunique(), len(sub)
    assert n_flows == BAND_N_FLOWS[band] and n_pairs == src_b.n_pairs[i + 1]
    gm_split, gm_single = 100 * gmean(sub.error_split_chain), 100 * gmean(sub.error_single_network)
    cx.plot(LIM, LIM, color=INK, lw=0.8, zorder=2)
    cx.plot(100 * sub.error_single_network, 100 * sub.error_split_chain, ls="none", marker="o", ms=3.0,
            mfc=GREYS[1], mec="none", alpha=0.5, zorder=3)
    cx.plot(gm_single, gm_split, ls="none", marker="o", ms=8.0, mfc=WANO, mec="white", mew=0.9, zorder=5)
    fixed_axis(cx.xaxis, NAMED, minor=UNNAMED)
    fixed_axis(cx.yaxis, NAMED, minor=UNNAMED)
    if i == 0:
        cx.set_ylabel("Test error of the split chain (%)", labelpad=2.5)
    else:
        cx.tick_params(axis="y", labelleft=False)
    if i == 1:
        cx.set_xlabel("Test error of the single network (%)", labelpad=2.5)
    cx.set_title(BAND_LABEL[band], fontsize=FS_TITLE, pad=4.5)
    cx.text(0.045, 0.96, f"{n_flows} flows\n{n_pairs} test pairs", transform=cx.transAxes, ha="left", va="top",
            fontsize=FS_TEXT, color=MUTED, linespacing=1.25)
    PRINTED_C[band] = (n_flows, n_pairs, f"{gm_split:.1f}%", f"{gm_single:.1f}%")
    cx.text(0.96, 0.045, f"Geometric mean\nsplit chain {gm_split:.1f}%\nsingle network {gm_single:.1f}%",
            transform=cx.transAxes, ha="right", va="bottom", fontsize=FS_TEXT, color=WANO_DARK, linespacing=1.25)
text_mm(fig, HEAD_X, C_HEAD + 0.358 * FS_TEXT / PT_PER_MM,          # a heading as in b: the comparison and the seed
        "Split chain against single network, equal GPU time, seed 0", va="baseline", color=MUTED)
panel_letter(fig, "c", 1.0, C_HEAD - 8.7)

# the numbers printed in the figure
print(f"a: Spearman rho = {RHO_TEXT}, P = {plain(P_RHO_TEXT)}, n = {N_RHO}; labels {', '.join(LABELS)}")
for e, v in PRINTED_B.items():
    print(f"b: {src_b.band[e]:8s} ({src_b.n_flows[e]} flows, {src_b.seeds[e]}): {v[0]}  {v[1]}  P {v[2]}")
for band, v in PRINTED_C.items():
    print(f"c: {band:8s} {v[0]} flows, {v[1]} test pairs; split chain {v[2]}, single network {v[3]}")

save(fig, "Fig4")
