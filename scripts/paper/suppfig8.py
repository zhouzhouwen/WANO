"""Supplementary Fig. 8 - Time-averaged error maps of the temperature in the 15 DNS flows (drawn from
source_data/SuppFig8_a.csv.gz and SuppFig8_b.csv). Flows by ascending sigma1, row by row, in the order of the source
data; the line above each flow is tinted by its sigma1 band as in Fig. 4 (gray: sigma1 < 0.8, where WANO trains a
single network; lavender: sigma1 >= 1.2).

a  per flow, maps of the pointwise error of theta of the split chain (left) and of the single network at equal GPU time
   (right) in the periodic box [0, 2 pi)^2: at each grid point the absolute error divided by the denominator of the
   error metric (the RMS of theta over the evaluation points at that time, with the floor of the metric), averaged over
   the 201 evaluation times, the five test Re and the three training seeds (arithmetic mean), on the 128 x 128 points
   of the source data (a sub-grid of the DNS grid of Re = 400). One logarithmic colour scale per flow
   (colour_limit_low and colour_limit_high of the source data), drawn under its two maps. Open circles
   mark the 32 training sensors (key in the last cell of the grid). Above the maps: the flow and its sigma1. The number
   below each map is the relative error of theta, the geometric mean over the same five test Re and three seeds of its
   time average, with three significant digits.
b  per flow, the relative error of theta behind these numbers at each test Re (100 to 1,600; the labels of the first
   and the last, which lie outside the range of the training Re, are grey: column Re_role of the source data) and over
   all of them: markers are geometric means over the three seeds (All: over the 15 values), lines the range over the
   seeds (All: of the per-seed geometric means over the five test Re). A line shorter than its marker is hidden by it.
   The ratio printed above each plot is the split chain's number of panel a over that of the single network at equal
   GPU time.
The source data hold the errors as fractions. The figure prints 100 times these values.

    python scripts/paper/suppfig8.py    # writes si/SuppFig8 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import (BAND_ONE_NET, BAND_SPLIT, CMAP_ERROR, DNS_IDS, FS_LABEL, FS_MIN, FS_TEXT,  # noqa: E402
                        FS_TITLE, GREYS, INK, LW, LW_MIN, METHOD_STYLE, MUTED, SINGLE_DARK, WANO_DARK, axes_mm, band_of,
                        flow_label, marker_size, mm_to_fig, new_figure, panel_letter, rect_mm, save, source, text_mm)
import render3d as r3                                       # noqa: E402

import matplotlib as mpl                                    # noqa: E402
import numpy as np                                          # noqa: E402
from matplotlib.legend_handler import HandlerTuple          # noqa: E402
from matplotlib.lines import Line2D                         # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator   # noqa: E402

BAND_TINT = {"<0.8": BAND_ONE_NET, "0.8-1.2": None, ">=1.2": BAND_SPLIT}
ARMS = ("split", "single")
COL = {"split": "split_chain", "single": "single"}           # column suffixes of the source data
STYLE = {"split": METHOD_STYLE["WANO"], "single": METHOD_STYLE["single network"]}
ARM_LABEL = {"split": "Split chain", "single": "Single network"}
ARM_INK = {"split": WANO_DARK, "single": SINGLE_DARK}
FRAME_GREY = "#9AA0A8"
RULE_GREY = GREYS[5]
OUTSIDE_GREY = GREYS[3]                             # tick labels of the test Re outside the training range (b)
PCT = 100.0                                         # the source data hold fractions
RE_TEST = (100, 200, 400, 800, 1600)
DECADE_TICKS = tuple(m * 10.0 ** e for e in range(-3, 3) for m in (1, 2, 5))     # 0.001 ... 500 (percent)
# the sensor circles: a white ring on a wider dark one, so that it shows on dark and on pale areas and on the page
SENSOR_MS = 2.5                                     # diameter of the ring (pt, centre line)
SENSOR_RING = dict(ls="none", marker="o", ms=SENSOR_MS, mfc="none", mec="white", mew=0.45)
SENSOR_EDGE = dict(ls="none", marker="o", ms=SENSOR_MS, mfc="none", mec=INK, mew=0.45 + 2 * 0.25)

# ---------------------------------------------------------------------------------------------------------------
# layout, mm from the top left corner (160 mm wide)
# ---------------------------------------------------------------------------------------------------------------
FIG_W = 160.0
M, G = 15.5, 0.8                                    # a: map side and the gap between the two maps of a flow
BLOCK_W = 2 * M + G
NCOL_A, CG = 4, 6.0                                 # a: blocks per row and the gap between blocks
X_A0 = (FIG_W - NCOL_A * BLOCK_W - (NCOL_A - 1) * CG) / 2
Y_A0 = 6.2                                          # top of the first row of blocks
LBL_H = 3.6                                         # the line above the maps (flow and sigma1)
NUM_H = 4.0                                         # the line below the maps (relative errors)
CB_GAP, CB_H = 0.4, 1.1                             # colour bar under the numbers
PITCH_A = LBL_H + M + NUM_H + CB_GAP + CB_H + 5.0   # the colour bar's tick labels and white space
NCOL_B = 5
B_LAB = 13.6                                        # b: room for the rotated title and the test Re labels
B_GAP = 2.0
B_W = (FIG_W - 0.6 - B_LAB - (NCOL_B - 1) * B_GAP) / NCOL_B
B_H = 24.0                                          # b: plot height (six rows)
PITCH_B = LBL_H + B_H + 5.4
Y_ROWS = {Re: 5.0 - k for k, Re in enumerate(RE_TEST)}
Y_ALL = -0.45
DY = 0.19                                           # the split chain above, the single network at equal GPU time
                                                    # below the row line


def block_xy(k: int) -> tuple[float, float]:
    """Top left corner of the k-th block of a (k = 0 ... 15, row by row)."""
    r, c = divmod(k, NCOL_A)
    return X_A0 + c * (BLOCK_W + CG), Y_A0 + r * PITCH_A


def gmean(a) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(a, float)))))


def sig3(v: float) -> str:
    """Three significant digits: 10.2, 6.51, 0.582 (the figure's printing rule)."""
    d = max(0, 2 - int(math.floor(math.log10(abs(v)))))
    return f"{v:.{d}f}"


def pct(v, _pos=None) -> str:
    return f"{v:g}"


def heading(fig, x, y, s):
    """A short heading on the baseline of the panel letter whose top left corner is at (x, y)."""
    return text_mm(fig, x + 5.0, y + 2.85, s, fontsize=FS_TITLE, va="baseline")


def is_decade(v: float) -> bool:
    return abs(math.log10(v) - round(math.log10(v))) < 1e-9


def log_ticks(lo: float, hi: float, most: int) -> list:
    """Two to `most` ticks of the 1-2-5 sequence inside [lo, hi]: all of them if they are few enough, else the decades
    if there are at least two, else every other tick (the phase with more decades)."""
    t = [v for v in DECADE_TICKS if lo <= v * (1 + 1e-9) and v <= hi * (1 + 1e-9)]
    if len(t) <= most:
        return t
    dec = [v for v in t if is_decade(v)]
    if 2 <= len(dec) <= most:
        return dec
    step = 2
    while True:
        phases = [t[k::step] for k in range(step)]
        ok = [ph for ph in phases if 2 <= len(ph) <= most]
        if ok:
            return max(ok, key=lambda ph: (sum(map(is_decade, ph)), len(ph)))
        step += 1


def bar_ticks(lo: float, hi: float, width_mm: float, most: int = 4, gap_mm: float = 1.2) -> list:
    """log_ticks for a colour bar width_mm long, with fewer ticks where the labels (FS_TEXT, Arial digits 0.556 em,
    points and commas 0.278 em) would come closer than gap_mm to each other."""
    em = FS_TEXT * 25.4 / 72
    while True:
        t = log_ticks(lo, hi, most)
        x = [math.log10(v / lo) / math.log10(hi / lo) * width_mm for v in t]
        w = [em * sum(0.278 if ch in ".," else 0.556 for ch in pct(v)) for v in t]
        if most <= 2 or all(x1 - x0 - 0.5 * (w0 + w1) >= gap_mm for x0, x1, w0, w1 in zip(x, x[1:], w, w[1:])):
            return t
        most -= 1


def axis_ticks(lo: float, hi: float, most: int, margin: float = 0.09) -> tuple[list, tuple]:
    """Ticks of a logarithmic axis [lo, hi] whose labels stay inside its ends (no tick within `margin` of the
    logarithmic length from an end); the axis widens until it holds two such ticks. Returns the ticks and the limits."""
    while True:
        span = math.log10(hi / lo)
        t = log_ticks(lo * 10 ** (margin * span), hi / 10 ** (margin * span), most)
        if len(t) >= 2:
            return t, (lo, hi)
        lo, hi = lo / 1.15, hi * 1.15


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def load():
    """Per DNS flow: the two maps [n, n] (map[i, j] at x_i = i L / n, y_j = j L / n), the colour limits, the numbers
    of panel a and the errors of panel b with the role of each test Re, from source_data/SuppFig8_a and SuppFig8_b."""
    a, b = source("SuppFig8_a"), source("SuppFig8_b")
    order = tuple(a.flow.drop_duplicates())
    assert sorted(order) == sorted(DNS_IDS) and tuple(b.flow.drop_duplicates()) == order
    assert (a.family == "DNS").all() and (b.family == "DNS").all()
    out = {}
    for flow in order:
        g, h = a[a.flow == flow], b[b.flow == flow]
        for k in ("n_grid", "n_dns", "sigma1", "colour_limit_low", "colour_limit_high",
                  "relative_error_theta_split_chain", "relative_error_theta_single"):
            assert g[k].nunique() == 1
        n = int(g.n_grid.iloc[0])
        assert int(g.n_dns.iloc[0]) % n == 0                                   # a sub-grid of the DNS grid
        sens = g[g.record == "sensor"].sort_values("i")
        g = g[g.record == "grid_point"]
        assert len(g) == n * n and len(sens) == 32
        assert (g.i.to_numpy(int) == np.repeat(np.arange(n), n)).all()          # rows ordered by i, then j
        assert (g.j.to_numpy(int) == np.tile(np.arange(n), n)).all()
        z = dict(n=n, sigma1=float(g.sigma1.iloc[0]), lo=float(g.colour_limit_low.iloc[0]),
                 hi=float(g.colour_limit_high.iloc[0]), sx=sens.x.to_numpy(float), sy=sens.y.to_numpy(float))
        runs = h[h.record == "test_Re_and_seed"]
        per_re = h[h.record == "test_Re"].set_index("Re")
        allre = h[h.record == "all_test_Re"].iloc[0]
        assert len(runs) == 15 and len(per_re) == 5 and tuple(int(v) for v in per_re.index) == RE_TEST
        assert int(allre.n_values) == 15 and (per_re.n_values == 3).all()
        assert set(per_re.Re_role) == {"interpolation", "extrapolation"}
        z["outside"] = {Re: per_re.loc[Re, "Re_role"] == "extrapolation" for Re in RE_TEST}
        for arm in ARMS:
            col = f"relative_error_theta_{COL[arm]}"
            m = g[f"error_map_{COL[arm]}"].to_numpy(float).reshape(n, n)
            assert z["lo"] <= m.min() and m.max() <= z["hi"]
            seeds = {Re: runs[runs.Re == Re].sort_values("seed_index")[col].to_numpy(float) for Re in RE_TEST}
            assert all(len(v) == 3 for v in seeds.values())
            mean = {Re: float(per_re.loc[Re, col]) for Re in RE_TEST}
            assert all(abs(gmean(seeds[Re]) / mean[Re] - 1) < 1e-12 for Re in RE_TEST)
            per_seed = [gmean([seeds[Re][q] for Re in RE_TEST]) for q in range(3)]     # one value per seed
            overall = float(allre[col])
            assert abs(gmean(per_seed) / overall - 1) < 1e-12
            assert abs(float(g[col].iloc[0]) / overall - 1) < 1e-12              # the number of a is the row All of b
            z[arm] = dict(map=m, seeds=seeds, mean=mean, per_seed=per_seed, all=overall)
        z["ratio"] = float(allre.ratio_split_chain_over_single)
        assert abs(z["split"]["all"] / z["single"]["all"] / z["ratio"] - 1) < 1e-12
        z["band"] = band_of(z["sigma1"])
        assert z["band"] == h.band.iloc[0]
        out[flow] = z
    assert list(out) == sorted(out, key=lambda f: out[f]["sigma1"])         # by ascending sigma1
    return out


def tint(fig, x: float, y: float, w: float, h: float, band: str):
    """The band colour behind the label line of a flow (none in the middle band)."""
    if BAND_TINT[band] is not None:
        fig.patches.append(mpl.patches.Rectangle(rect_mm(fig, x, y, w, h)[:2], *rect_mm(fig, x, y, w, h)[2:],
                                                 transform=fig.transFigure, color=BAND_TINT[band], lw=0, zorder=-1))


# ---------------------------------------------------------------------------------------------------------------
# panel a: the maps
# ---------------------------------------------------------------------------------------------------------------
def draw_map(ax, arr, norm, sx, sy):
    """arr[i, j] at (x_i, y_j) = (i L / n, j L / n), pixel centres on the grid points of the periodic box, with the
    training sensors (sx, sy) as outlined open circles, wrapped into the drawn box. The circles lie above the frame
    and are not clipped, so a sensor on an edge of the box is whole."""
    n = arr.shape[0]
    L = 2.0 * np.pi
    dx = L / n
    ext = (-0.5 * dx, L - 0.5 * dx, -0.5 * dx, L - 0.5 * dx)
    ax.imshow(arr.T, origin="lower", extent=ext, cmap=CMAP_ERROR, norm=norm, interpolation="antialiased")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    wx, wy = np.mod(sx + 0.5 * dx, L) - 0.5 * dx, np.mod(sy + 0.5 * dx, L) - 0.5 * dx
    ax.plot(wx, wy, zorder=4.0, clip_on=False, **SENSOR_EDGE)
    ax.plot(wx, wy, zorder=4.1, clip_on=False, **SENSOR_RING)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(LW_MIN)
        sp.set_color(FRAME_GREY)


def panel_a(fig, data):
    panel_letter(fig, "a", 0.8, 0.4)
    heading(fig, 0.8, 0.4, r"Mean pointwise error of $\theta$ (%) over time, five test $\mathrm{Re}$ and three seeds")
    for k, flow in enumerate(data):
        z = data[flow]
        x0, y0 = block_xy(k)
        tint(fig, x0, y0 - 0.1, BLOCK_W, LBL_H - 0.1, z["band"])
        text_mm(fig, x0 + 0.6, y0 + LBL_H - 0.75, flow_label(flow), ha="left", va="baseline", fontsize=FS_TEXT)
        text_mm(fig, x0 + BLOCK_W - 0.6, y0 + LBL_H - 0.75, rf"$\sigma_1$ = {z['sigma1']:.2f}", ha="right",
                va="baseline", color=MUTED)
        norm = r3.log_norm(PCT * z["lo"], PCT * z["hi"])
        ym = y0 + LBL_H
        for j, arm in enumerate(ARMS):
            xm = x0 + j * (M + G)
            draw_map(axes_mm(fig, xm, ym, M, M), PCT * z[arm]["map"], norm, z["sx"], z["sy"])
            text_mm(fig, xm + M / 2, ym + M + 0.55, f"{sig3(PCT * z[arm]['all'])}%", ha="center", va="top",
                    color=ARM_INK[arm])
        ticks = bar_ticks(PCT * z["lo"], PCT * z["hi"], BLOCK_W)
        r3.colorbar(fig, CMAP_ERROR, norm, (x0, ym + M + NUM_H + CB_GAP, BLOCK_W, CB_H), orientation="horizontal",
                    ticks=ticks, fmt=FuncFormatter(pct))
    # the key, in the cell after the last flow
    x0, y0 = block_xy(len(data))
    lines = [("Left: split chain", WANO_DARK), ("Right: single network", SINGLE_DARK)]
    for q, (s, col) in enumerate(lines):
        text_mm(fig, x0, y0 + LBL_H + 1.2 + 4.0 * q, s, ha="left", va="top", color=col)
    ring = (Line2D([], [], **{**SENSOR_EDGE, "ms": 3.2}), Line2D([], [], **{**SENSOR_RING, "ms": 3.2}))
    fig.legend(handles=[ring], labels=["Training sensors"], handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
               loc="upper left", bbox_to_anchor=mm_to_fig(fig, x0 - 0.3, y0 + LBL_H + 1.2 + 8.0), borderaxespad=0.0,
               borderpad=0.0, handlelength=0.9, handletextpad=0.3, labelcolor=INK)


# ---------------------------------------------------------------------------------------------------------------
# panel b: the relative error by test Re
# ---------------------------------------------------------------------------------------------------------------
def entry(ax, y, lo, hi, v, arm, big=False):
    """One marker with its seed range on the row line y of b."""
    st = STYLE[arm]
    ax.plot([PCT * lo, PCT * hi], [y, y], color=st["color"], lw=LW, solid_capstyle="butt", zorder=2)
    ax.plot([PCT * v], [y], ls="none", marker=st["marker"], ms=marker_size(st["marker"], 4.4 if big else 3.6),
            mfc=st["mfc"], mec="white" if arm == "split" else st["mec"], mew=LW_MIN, zorder=3)


def panel_b(fig, data, y_top):
    panel_letter(fig, "b", 0.8, y_top)
    heading(fig, 0.8, y_top, r"Relative error of $\theta$ by test $\mathrm{Re}$")
    handles = [Line2D([], [], ls="none", marker=STYLE[a]["marker"], ms=marker_size(STYLE[a]["marker"], 4.0),
                      mfc=STYLE[a]["mfc"], mec="white" if a == "split" else STYLE[a]["mec"], mew=LW_MIN,
                      label=ARM_LABEL[a]) for a in ARMS]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=mm_to_fig(fig, FIG_W - 0.6, y_top + 3.35),
               ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.0, borderpad=0.0)
    y_b0 = y_top + 5.6
    for k, flow in enumerate(data):
        z = data[flow]
        r, c = divmod(k, NCOL_B)
        x0 = 0.6 + B_LAB + c * (B_W + B_GAP)
        y0 = y_b0 + r * PITCH_B
        tint(fig, x0, y0 - 0.1, B_W, LBL_H - 0.1, z["band"])
        text_mm(fig, x0 + 0.6, y0 + LBL_H - 0.75, flow_label(flow), ha="left", va="baseline", fontsize=FS_MIN)
        text_mm(fig, x0 + B_W - 0.6, y0 + LBL_H - 0.75, f"Ratio {z['ratio']:.2f}", ha="right", va="baseline",
                color=INK, fontsize=FS_MIN)
        ax = axes_mm(fig, x0, y0 + LBL_H, B_W, B_H)
        ax.set_xscale("log")
        vals = [v for a in ARMS for s in z[a]["seeds"].values() for v in s] + \
               [v for a in ARMS for v in z[a]["per_seed"]]
        lo, hi = PCT * min(vals), PCT * max(vals)
        pad = (hi / lo) ** 0.12 if hi > lo else 1.5
        xl = (lo / max(pad, 1.25), hi * max(pad, 1.25))
        ax.set_xlim(*xl)
        ax.set_ylim(Y_ALL - 0.75, 5.75)
        for arm, dy in zip(ARMS, (DY, -DY)):
            q = z[arm]
            for Re in RE_TEST:
                entry(ax, Y_ROWS[Re] + dy, q["seeds"][Re].min(), q["seeds"][Re].max(), q["mean"][Re], arm)
            entry(ax, Y_ALL + dy, min(q["per_seed"]), max(q["per_seed"]), q["all"], arm, big=True)
        ax.axhline(0.5 * (Y_ROWS[RE_TEST[-1]] + Y_ALL), color=RULE_GREY, lw=LW_MIN, zorder=1)
        ticks, xl = axis_ticks(*xl, 3)               # tick labels inside the ends of the axis
        ax.set_xlim(*xl)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(pct))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([Y_ROWS[Re] for Re in RE_TEST] + [Y_ALL])
        if c == 0:
            ax.set_yticklabels([f"{Re:,}" for Re in RE_TEST] + ["All"])
            for Re, lab in zip(RE_TEST, ax.get_yticklabels()):    # grey: a test Re outside the training range
                if z["outside"][Re]:
                    lab.set_color(OUTSIDE_GREY)
            ax.tick_params(axis="y", length=0, pad=2.5)
            text_mm(fig, 1.9, y0 + LBL_H + B_H / 2, r"Test $\mathrm{Re}$", rotation=90, ha="center", va="center",
                    fontsize=FS_TEXT)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.2, pad=1.5)
    y_last = y_b0 + 2 * PITCH_B + LBL_H + B_H
    text_mm(fig, 0.6 + B_LAB + (FIG_W - 0.6 - B_LAB) / 2, y_last + 5.0, r"Relative error of $\theta$ (%)", ha="center",
            va="top", fontsize=FS_LABEL)
    return y_last + 9.2


# ---------------------------------------------------------------------------------------------------------------
def layout_issues(fig):
    """Text boxes that overlap each other or leave the canvas (final-size render)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = [(t.get_text(), t.get_window_extent(rend)) for t in fig.findobj(mpl.text.Text)
             if t.get_visible() and t.get_text().strip()]
    W, H = fig.bbox.width, fig.bbox.height
    out = [("outside", s) for s, bb in items if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][1].overlaps(items[j][1]):
                out.append(("overlap", items[i][0], items[j][0]))
    return out


def main():
    data = load()
    rows_a = math.ceil((len(data) + 1) / NCOL_A)
    y_b = Y_A0 + rows_a * PITCH_A + 0.6
    height = y_b + 5.6 + 3 * PITCH_B + 4.2
    assert height <= 235.0, height
    fig = new_figure(height, width_mm=FIG_W)
    panel_a(fig, data)
    panel_b(fig, data, y_b)
    for issue in layout_issues(fig):
        print("LAYOUT:", issue)
    save(fig, "si/SuppFig8")


if __name__ == "__main__":
    main()
