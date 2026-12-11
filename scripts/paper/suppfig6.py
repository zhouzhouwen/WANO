"""Supplementary Fig. 6 - Error ratio through the horizon by sigma1 band, and error growth (drawn from
source_data/SuppFig6_a.csv and SuppFig6_b.csv).

One column per sigma1 band (sigma1 < 0.8, 0.8 <= sigma1 < 1.2, sigma1 >= 1.2), seed 0, the split chain against the
single network at equal GPU time, each at its picked learning rate.

Panels
  a  error ratio r per tenth of the horizon: pooled over the test pairs of the band (purple line and circles), its 95%
     flow-bootstrap interval (shading) and the ratio of each flow of the band (thin grey lines; the flows whose ratio
     leaves the range 0.05 to 5 carry their id); the dashed line r = 1 is drawn above the shading and below the lines
  b  error growth from the first to the second half of the horizon (mean error over the second half over the mean
     error over the first half) of the single network at equal GPU time and of the split chain: one pair of dots per
     flow, joined by a line (dots that would overlap stand side by side), and the geometric means over the flows of
     the band (large markers beside the two columns of dots, each with its value printed above it); the key stands
     above the plots

    python scripts/paper/suppfig6.py    # writes si/SuppFig6 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU
sys.dont_write_bytecode = True

from pathlib import Path                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wano_style import (BAND_LABEL, BAND_N_FLOWS, BANDS, EQUAL, FS_TEXT, FS_TITLE, LW_MIN, METHOD_STYLE,  # noqa: E402
                        MUTED, PT_PER_MM, SINGLE_DARK, WANO, WANO_DARK, WANO_LIGHT, axes_mm, flow_label, mm_to_fig,
                        new_figure, panel_letter, save, source, text_mm)

import matplotlib as mpl                          # noqa: E402
from matplotlib.legend_handler import HandlerBase  # noqa: E402
from matplotlib.lines import Line2D               # noqa: E402
from matplotlib.patches import Patch              # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402
import numpy as np                                # noqa: E402

# ------------------------------------------------------------------------------------------------ source data
SRC_A = source("SuppFig6_a")
SRC_B = source("SuppFig6_b")
N_PAIRS = {"<0.8": 110, "0.8-1.2": 115, ">=1.2": 185}            # test pairs per band
GROWTH = {                                                        # printed values: single network, split chain
    "<0.8": ("0.97", "1.29"), "0.8-1.2": ("1.15", "1.57"), ">=1.2": ("1.08", "1.31"),
}
METHODS = ("single network", "split chain")                       # the method column of SuppFig6_b.csv, left to right
LABEL_OUTSIDE = (0.05, 5.0)      # a: a flow whose ratio leaves this range in some tenth carries its id
FLOW_TAG = {                     # where that id stands: t/T, r, horizontal and vertical anchor
    "S1": (0.50, 4.8, "center", "bottom"),
    "O1": (0.105, 0.0385, "left", "center"),
    "O5": (0.085, 0.0340, "left", "center"),
}

# ------------------------------------------------------------------------------------------------ style
FLOW_LINE = "#BFC4CB"            # one flow: the pair lines of b
FLOW_LINE_A = "#A4ABB5"          # one flow: the thin lines of a, darker so that they can be followed across the shading
FLOW_DOT = {"single network": "#AEB4BC", "split chain": WANO_LIGHT}
REF = dict(color=EQUAL, lw=LW_MIN, ls=(0, (4, 3)), zorder=0.6)    # r = 1 and growth = 1
Z_A = dict(fill=1.0, ref=1.5, flow=2.0, pooled=3.0)               # a: drawing order, the line r = 1 above the shading


def on_white(color, alpha):
    """Opaque colour that looks like `color` at `alpha` over white (no transparency in the output)."""
    r_, g_, b_ = mpl.colors.to_rgb(color)
    return mpl.colors.to_hex([1 - alpha * (1 - r_), 1 - alpha * (1 - g_), 1 - alpha * (1 - b_)])


CI_FILL = on_white(WANO, 0.22)


def log_axis(axis, ticks):
    """Fixed major ticks with plain labels on a logarithmic axis, no minor ticks."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_ticklabels([f"{t:g}" for t in ticks])
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


# ------------------------------------------------------------------------------------------------ layout (mm)
H_MM = 157.0
X0, W, GAP = 19.0, 44.0, 12.5                   # left edge of the first column, column width, gap between columns
COL_X = [X0 + i * (W + GAP) for i in range(3)]
A_Y, A_H = 15.5, 64.0                           # panel a plot areas
B_Y, B_H = 105.5, 40.0                          # panel b plot areas
KEY_B = 8.4                                     # the key of b stands this far above its plot areas (lower edge)
X_MEAN = (-0.34, 1.34)                          # b: the geometric means stand beside the dot columns at x = 0 and 1


def column_titles(fig, y_mm, counts=False):
    """The band above each column; with counts, a second line with the flows and test pairs of the band."""
    for x, band in zip(COL_X, BANDS):
        text_mm(fig, x + 0.5 * W, y_mm - (4.0 if counts else 0.0), BAND_LABEL[band], ha="center", va="bottom",
                fontsize=FS_TITLE)
        if counts:
            text_mm(fig, x + 0.5 * W, y_mm, f"{BAND_N_FLOWS[band]} flows, {N_PAIRS[band]} test pairs", ha="center",
                    va="bottom", fontsize=FS_TEXT, color=MUTED)


class PairHandle(HandlerBase):
    """Key entry of two markers side by side, joined by a line if the handle carries one: (left, right, line)."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        left, right, line = orig_handle
        y = 0.5 * height - ydescent
        xs = (-xdescent + 0.22 * width, -xdescent + 0.78 * width)
        out = []
        if line is not None:
            out.append(Line2D(xs, [y, y], color=line.get_color(), lw=line.get_linewidth()))
        for x, h in zip(xs, (left, right)):
            out.append(Line2D([x], [y], ls="none", marker=h.get_marker(), ms=h.get_markersize(),
                              mfc=h.get_markerfacecolor(), mec=h.get_markeredgecolor(), mew=h.get_markeredgewidth()))
        for a in out:
            a.set_transform(trans)
        return out


# ================================================================================================ panel a
def panel_a(fig):
    column_titles(fig, A_Y - 2.4, counts=True)
    ylim = (0.026, 7.5)
    tagged = []
    for i, (x, band) in enumerate(zip(COL_X, BANDS)):
        ax = axes_mm(fig, x, A_Y, W, A_H)
        ax.set_gid("a " + band)
        ax.axhline(1, **{**REF, "zorder": Z_A["ref"]}, gid="reference")    # above the shading, which may contain 1
        fl = SRC_A[(SRC_A.row_type == "flow") & (SRC_A.band == band)]
        assert fl.flow.nunique() == BAND_N_FLOWS[band]
        for flow, g in fl.groupby("flow"):
            g = g.sort_values("tenth")
            ax.plot(g.t_mid_over_T, g.ratio, color=FLOW_LINE_A, lw=0.7, zorder=Z_A["flow"], solid_capstyle="round",
                    gid="flow line")
            assert ylim[0] < g.ratio.min() and g.ratio.max() < ylim[1]
            if g.ratio.min() < LABEL_OUTSIDE[0] or g.ratio.max() > LABEL_OUTSIDE[1]:
                tx, ty, ha, va = FLOW_TAG[flow]
                ax.text(tx, ty, flow_label(flow), ha=ha, va=va, fontsize=FS_TEXT, color=SINGLE_DARK, zorder=4)
                tagged.append(flow)
        g = SRC_A[(SRC_A.row_type == "band") & (SRC_A.band == band)].sort_values("tenth")
        assert len(g) == 10 and int(g.n_flows.iloc[0]) == BAND_N_FLOWS[band]
        assert int(g.n_test_pairs.iloc[0]) == N_PAIRS[band]
        ax.fill_between(g.t_mid_over_T, g.ci_lo, g.ci_hi, color=CI_FILL, lw=0, zorder=Z_A["fill"], gid="interval")
        ax.plot(g.t_mid_over_T, g.ratio, color=WANO, lw=1.2, marker="o", ms=4.6, mec="white", mew=0.6,
                zorder=Z_A["pooled"], gid="pooled")
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.xaxis.set_minor_locator(FixedLocator(np.arange(1, 10) / 10))
        log_axis(ax.yaxis, [0.05, 0.1, 0.2, 0.5, 1, 2, 5])
        ax.set_xlabel(r"Time $t/T$")
        if i == 0:
            ax.set_ylabel("Error ratio $r$\n(split chain ÷ single network)", linespacing=1.25)
            hs = [Line2D([], [], color=WANO, lw=1.2, marker="o", ms=4.6, mec="white", mew=0.6),
                  Patch(fc=CI_FILL, ec="none"),
                  Line2D([], [], color=FLOW_LINE_A, lw=0.7)]
            ax.legend(hs, ["Pooled over test pairs", "95% interval", "One flow"], loc="lower right",
                      bbox_to_anchor=(1.0, 0.0), handlelength=1.8, borderaxespad=0.6)
    assert sorted(tagged) == sorted(FLOW_TAG), tagged


# ================================================================================================ panel b
def side_by_side(values, pt_per_decade, pt_per_unit, sep=3.2):
    """Horizontal offsets (x units) that set the dots of one column side by side where their centres would lie closer
    than sep pt, so that every flow can be counted: each dot takes the smallest offset 0, +sep, -sep, +2 sep ... that
    keeps it sep pt away from the dots placed before it (ascending value)."""
    y = np.log10(np.asarray(values, float)) * pt_per_decade
    off = np.zeros(len(y))
    done = []
    for j in np.argsort(y, kind="stable"):
        for c in (0, 1, -1, 2, -2, 3, -3):
            if all(np.hypot(c * sep - off[i], y[j] - y[i]) >= sep - 1e-9 for i in done):
                off[j] = c * sep
                break
        else:
            raise ValueError("no free place for a dot")
        done.append(j)
    return off / pt_per_unit


def panel_b(fig):
    column_titles(fig, B_Y - 2.4)
    ylim, xlim = (0.22, 6.0), (-0.62, 1.62)
    pt_per_decade = B_H * PT_PER_MM / np.log10(ylim[1] / ylim[0])
    pt_per_unit = W * PT_PER_MM / (xlim[1] - xlim[0])
    st = METHOD_STYLE["single network"]
    big = (dict(marker=st["marker"], ms=6.0, mfc=st["mfc"], mec=st["mec"], mew=0.8),
           dict(marker="o", ms=6.6, mfc=WANO, mec=WANO_DARK, mew=0.8))
    dot = [dict(marker="o", ms=3.4, mfc=FLOW_DOT[m], mec="white", mew=0.4) for m in METHODS]
    for i, (x, band) in enumerate(zip(COL_X, BANDS)):
        ax = axes_mm(fig, x, B_Y, W, B_H)
        ax.axhline(1, **REF)
        fl = SRC_B[(SRC_B.row_type == "flow") & (SRC_B.band == band)].pivot(index="flow", columns="method",
                                                                           values="growth")
        assert len(fl) == BAND_N_FLOWS[band] and ylim[0] < fl.values.min() and fl.values.max() < ylim[1]
        xs = [k + side_by_side(fl[m].to_numpy(), pt_per_decade, pt_per_unit) for k, m in enumerate(METHODS)]
        for j in range(len(fl)):
            ax.plot([xs[0][j], xs[1][j]], [fl[METHODS[0]].iloc[j], fl[METHODS[1]].iloc[j]], color=FLOW_LINE, lw=0.7,
                    zorder=1)
        for k, m in enumerate(METHODS):
            ax.plot(xs[k], fl[m], ls="none", zorder=2, gid="flow dots", **dot[k])
        g = SRC_B[(SRC_B.row_type == "band") & (SRC_B.band == band)].set_index("method").growth
        mean = [float(g[m]) for m in METHODS]
        assert (f"{mean[0]:.2f}", f"{mean[1]:.2f}") == GROWTH[band], (band, mean)
        for k, col in enumerate((SINGLE_DARK, WANO_DARK)):     # beside the dots, so that every flow stays visible
            ax.plot([X_MEAN[k]], [mean[k]], ls="none", zorder=4, gid="band mean", **big[k])
            ax.annotate(GROWTH[band][k], (X_MEAN[k], mean[k]), xytext=(0, 5.6), textcoords="offset points",
                        ha="center", va="bottom", fontsize=FS_TEXT, color=col)
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Single\nnetwork", "Split\nchain"], linespacing=1.15)
        ax.tick_params(axis="x", length=0, pad=4.0)
        log_axis(ax.yaxis, [0.25, 0.5, 1, 2, 4])
        if i == 0:
            ax.set_ylabel("Error growth,\nsecond half over first half", linespacing=1.25)
    hs = [(Line2D([], [], **dot[0]), Line2D([], [], **dot[1]), Line2D([], [], color=FLOW_LINE, lw=0.7)),
          (Line2D([], [], **big[0]), Line2D([], [], **big[1]), None)]
    fig.legend(hs, ["One flow", "Geometric mean over the flows of the band"], loc="lower left", ncol=2,
               bbox_to_anchor=mm_to_fig(fig, COL_X[0], B_Y - KEY_B), handler_map={tuple: PairHandle()},
               handlelength=2.0, handletextpad=0.5, columnspacing=2.4, borderaxespad=0.0, borderpad=0.0)


def mean_qa(fig, min_pt=5.0):
    """b: flow dots whose centre lies closer than min_pt to the centre of a geometric-mean marker (they would be
    hidden); returns the smallest distance in pt and the number of such dots."""
    fig.canvas.draw()
    k = 72.0 / fig.dpi
    dmin, n_close = np.inf, 0
    for ax in fig.get_axes():
        lines = ax.get_lines()
        dots = [ln.get_transform().transform(ln.get_xydata()) for ln in lines if ln.get_gid() == "flow dots"]
        means = [ln.get_transform().transform(ln.get_xydata()) for ln in lines if ln.get_gid() == "band mean"]
        if not dots or not means:
            continue
        d = np.linalg.norm(np.concatenate(dots)[:, None, :] - np.concatenate(means)[None, :, :], axis=2) * k
        dmin, n_close = min(dmin, d.min()), n_close + int((d.min(axis=1) < min_pt).sum())
    return dmin, n_close


def reference_qa(fig, dpi=600, parts=10):
    """a: the dashed line r = 1 must lie above the interval shading and below the flow lines, and the shading must
    hide none of it. Checks the drawing order of the artists, then renders the figure without the data lines (they may
    cross r = 1) and counts, along the pixel row of r = 1, the pixels that carry the colour of the line in each of
    `parts` equal stretches of the axis. Returns {band: (share of the row that is dash, smallest share over the
    stretches)}. A dashed line that nothing hides shows on 4/7 of its row."""
    import io

    from PIL import Image
    data = [art for ax in fig.get_axes() for art in ax.get_lines() if art.get_gid() in ("flow line", "pooled")]
    for art in data:
        art.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches=fig.bbox_inches)      # the whole canvas, nothing trimmed
    for art in data:
        art.set_visible(True)
    with Image.open(buf) as im:
        rgb = np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA")).convert("RGB"))
    k = dpi / fig.dpi
    out = {}
    for ax in fig.get_axes():
        if not (ax.get_gid() or "").startswith("a "):
            continue
        by = {}
        for art in list(ax.get_lines()) + list(ax.collections):
            by.setdefault(art.get_gid(), []).append(art.get_zorder())
        assert len(by["reference"]) == 1 and len(by["interval"]) == 1 and len(by["pooled"]) == 1, by
        assert max(by["interval"]) < by["reference"][0] < min(by["flow line"]) <= max(by["flow line"]) < by["pooled"][0]
        (x0, y1), (x1, _) = ax.transData.transform([(0.0, 1.0), (1.0, 1.0)])
        row = rgb.shape[0] - 1 - int(round(y1 * k - 0.5))
        c0, c1 = int(np.ceil(x0 * k)) + 8, int(np.floor(x1 * k)) - 8      # clear of the left axis line
        dash = rgb[row, c0:c1].max(axis=1) < 115          # the line colour; grey flow lines and purple are lighter
        shares = [float(s.mean()) for s in np.array_split(dash, parts)]
        out[ax.get_gid()[2:]] = (float(dash.mean()), min(shares))
    assert len(out) == 3, out
    return out


# ================================================================================================ QA
def text_qa(fig):
    """Report text that overlaps other text or leaves the canvas, and data lines that run under a text or the key."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    items = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(rend)
        if bb.width == 0 or bb.height == 0:
            continue
        items.append((t, bb))
    bad = []
    for t, bb in items:
        if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
            bad.append(f"outside canvas: {t.get_text()!r}")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 and min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5:
                bad.append(f"overlap: {items[i][0].get_text()!r} x {items[j][0].get_text()!r}")
    for ax in fig.get_axes():
        pts = []
        for ln in ax.get_lines():                     # every data line, sampled densely along its segments
            xy = ln.get_transform().transform(ln.get_xydata())
            if len(xy) > 1 and ln.get_linestyle() not in ("None", "none", ""):
                w = np.linspace(0, 1, 40)[:, None, None]
                xy = ((1 - w) * xy[None, :-1] + w * xy[None, 1:]).reshape(-1, 2)
            pts.append(xy)
        if not pts:
            continue
        P = np.concatenate(pts)
        leg = ax.get_legend()
        boxes = [(t.get_text(), bb) for t, bb in items if t in ax.texts]      # texts and annotations of the axes
        if leg is not None:
            boxes.append(("key", leg.get_window_extent(rend)))
        for txt, bb in boxes:
            pad = 1.5 * fig.dpi / 72.0                # a line or marker centre within 1.5 pt of the text counts
            inside = ((P[:, 0] > bb.x0 - pad) & (P[:, 0] < bb.x1 + pad) & (P[:, 1] > bb.y0 - pad)
                      & (P[:, 1] < bb.y1 + pad))
            if inside.any():
                bad.append(f"data under text: {txt!r} ({int(inside.sum())} points)")
    return bad


def main():
    fig = new_figure(H_MM)
    panel_a(fig)
    panel_b(fig)
    panel_letter(fig, "a", 0.0, 1.0)
    panel_letter(fig, "b", 0.0, B_Y - 11.3)
    for s in text_qa(fig):
        print("QA:", s)
    dmin, n_close = mean_qa(fig)
    print(f"QA: b, smallest distance of a flow dot to a geometric-mean marker {dmin:.1f} pt, dots closer than 5 pt: "
          f"{n_close}")
    assert n_close == 0
    for band, (share, lowest) in reference_qa(fig).items():
        print(f"QA: a, {band}: above the shading, the line r = 1 shows on {100 * share:.0f}% of its pixel row and on "
              f"at least {100 * lowest:.0f}% of every tenth of the axis (dashes 4 on, 3 off: 57%)")
        assert share > 0.5 and lowest > 0.4, (band, share, lowest)
    save(fig, "si/SuppFig6")


if __name__ == "__main__":
    main()
