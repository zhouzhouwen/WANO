"""Supplementary Fig. 5 - Robustness of the sensor index sigma1 to the sensors and to its constants (drawn from
source_data/SuppFig5_{a,b,c}.csv).

a  sigma1 of the 29 benchmark flows, one row per flow in the order of sigma1: the value at the original sensors (marker
   by flow family) with the interquartile range (box) and the central 95% (line) over the bootstrap resamples of the
   training sensors, drawn with replacement from the 32 (2D) or 64 (3D) original sensors. The ranges pass behind the
   marker, and a range narrower than the marker is hidden by it. Two columns of thin bars give the share of resamples
   that keep the flow's sigma1 band and its window count N (column titles above the bars).
b  Spearman rho of sigma1 with log r over the 29 flows, with r at seed 0 and with the three-seed r: the resamples of
   panel a (box, line and white median), ten independent Sobol sensor sets (dots, new sensor positions) and the
   original sensors (purple line). The Sobol dots are stacked vertically only to separate them.
c  change of rho (seed-0 r) when one constant of sigma1 changes: the energy floor eta, the sub-intervals and the
   number of samples per sensor series, with the 95% interval of the paired bootstrap over the flows. Text columns
   give rho (first row: the default constants) and the number of flows whose N changes. A positive change is a
   weaker association (rho closer to 0).

Each panel has a title (FS_TITLE) beside its letter, as in Supplementary Fig. 4.

    python scripts/paper/suppfig5.py    # writes si/SuppFig5 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import (FAMILY_COLOR, FAMILY_LETTERS, FAMILY_MARKER, FLOW_IDS, FS_LABEL, FS_TEXT,  # noqa: E402
                        FS_TITLE, GREYS, INK, LW_MIN, MUTED, N_FLOWS, WANO_DARK, axes_mm, family_handles, flow_label,
                        marker_size, mm_to_fig, new_figure, panel_letter, save, shade_bands, signed, source, text_mm)

import numpy as np                                         # noqa: E402
from matplotlib.lines import Line2D                        # noqa: E402
from matplotlib.patches import Patch                       # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter   # noqa: E402

GREY_95, GREY_IQR = "#9AA0A8", "#5F6670"     # central 95% line and interquartile box of the resamples
GREY_BAR = "#C9CDD3"                         # shares of the resamples (panel a): light, the message is sigma1
GREY_GRID = "#E1E4E8"
GREY_DOT = GREYS[2]                          # Sobol sensor sets
MS = 5.0                                     # family marker size (pt)
MEW = 0.8                                    # white marker edge (pt): a range passes behind the marker with a clear gap
A_BOX = 0.26                                 # height of the interquartile box of panel a (rows)
A_STUB = 1.0                                 # an end of a range shows only if it reaches A_STUB pt beyond the marker
MARKER_HALF = {"o": 0.5, "s": 0.5, "^": 0.5, "v": 0.5, "D": 0.5 * 2 ** 0.5}   # half-width of a marker over its size

# layout (mm from the top left corner of the 180 mm wide figure)
LETTER_X, TITLE_DX = 1.0, 6.0                # panel letter and, TITLE_DX to its right, the panel title
A_KEY_Y = 6.8                                # top of the key of panel a (three rows under the panel title)
A_KEY_X = 30.0                               # from the row labels of the key to its first column
A_TOP, A_ROW = 24.0, 4.1                     # top of the rows of panel a and the height of one row
A_HEAD = 1.1                                 # from the rows up to the baseline of the band edges and column titles
A_LEFT, A_W = 12.0, 94.0                     # plot area of sigma1
A_BARS = ((114.0, 26.0), (150.0, 26.0))      # left edge and width of the two columns of bars
BC_GAP = 15.0                                # from the bottom of the rows of a to the letters of b and c
BC_HEAD = 10.0                               # from the letters of b and c to their plot areas (title, key, headers)
BC_H = 50.0                                  # height of the plot areas of b and c
FIG_H = A_TOP + N_FLOWS * A_ROW + BC_GAP + BC_HEAD + BC_H + 12.0


def panel_title(fig, letter, x, y, s):
    """Panel letter with its title (FS_TITLE) to the right (as in Supplementary Fig. 4)."""
    panel_letter(fig, letter, x, y)
    return text_mm(fig, x + TITLE_DX, y + 0.45, s, fontsize=FS_TITLE, color=INK)


def legend_mm(fig, handles, x, y, **kw):
    """A figure legend with its top left corner x mm from the left edge and y mm from the top edge."""
    kw.setdefault("loc", "upper left")
    kw.setdefault("frameon", False)
    kw.setdefault("borderaxespad", 0.0)
    kw.setdefault("borderpad", 0.0)
    kw.setdefault("alignment", "left")
    return fig.legend(handles=handles, bbox_to_anchor=mm_to_fig(fig, x, y), bbox_transform=fig.transFigure, **kw)


def swarm_offsets(x, width, step, max_k=4):
    """Deterministic one-dimensional beeswarm: vertical offsets so that points closer than width in x do not
    overlap."""
    order = np.argsort(x)
    placed, off = [], np.zeros(len(x))
    cands = [0.0] + [s * k * step for k in range(1, max_k + 1) for s in (1, -1)]
    for i in order:
        for c in cands:
            if all(abs(x[i] - x[j]) >= width or abs(c - off[j]) >= step * 0.999 for j in placed):
                off[i] = c
                break
        placed.append(i)
    return off


def rows_axes(fig, x, y, w, h, xlim):
    """An axes for labelled rows: y runs downward in mm from the top of the plot area, no y axis."""
    ax = axes_mm(fig, x, y, w, h)
    ax.set_xlim(*xlim)
    ax.set_ylim(h, 0.0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    return ax


def row_text(ax, x_mm, y, s, **kw):
    """Text in a rows_axes at x_mm from the left edge of its plot area (negative: left of it) and row position y."""
    kw.setdefault("fontsize", FS_TEXT)
    kw.setdefault("color", INK)
    kw.setdefault("va", "center")
    w_mm = ax.get_position().width * ax.figure.get_size_inches()[0] * 25.4
    return ax.text(x_mm / w_mm, y, s, transform=ax.get_yaxis_transform(), **kw)


def behind_marker(lo, hi, x, d, pt_per_decade):
    """The part of the range [lo, hi] on a logarithmic axis to draw behind a marker at x: an end that lies within
    d pt of x is moved to x (under the marker), so that no sliver of it shows beside the marker. None if nothing
    is left."""
    a = lo if lo > x or np.log10(x / lo) * pt_per_decade > d else x
    b = hi if hi < x or np.log10(hi / x) * pt_per_decade > d else x
    return (a, b) if b > a else None


def panel_a(fig, boot):
    """sigma1 per flow under the sensor resamples, with the shares that keep the band and N."""
    n = len(boot)
    H = n * A_ROW
    y = np.arange(n)
    ax = axes_mm(fig, A_LEFT, A_TOP, A_W, H)
    xlo, xhi = 0.04, 7.0
    ax.set_xscale("log")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(n - 0.5, -0.5)                       # lowest sigma1 at the top, as in Supplementary Table 1
    shade_bands(ax, xlo, xhi)
    tr = ax.get_xaxis_transform()
    y_head = 1.0 + A_HEAD / H                        # baseline of the texts above the rows (axes fraction)
    ax.text(0.8 / 1.03, y_head, "0.8", transform=tr, ha="right", va="baseline", fontsize=FS_TEXT, color=MUTED)
    ax.text(1.2 * 1.03, y_head, "1.2", transform=tr, ha="left", va="baseline", fontsize=FS_TEXT, color=MUTED)
    # The ranges pass behind the marker. An end that would show as a sliver beside the marker (within A_STUB pt of its
    # bounding box) stops under the marker, so a range narrower than the marker is hidden by it.
    pt_per_decade = A_W / np.log10(xhi / xlo) * 72 / 25.4
    for i, r in boot.iterrows():
        mk = FAMILY_MARKER[r.family]
        ms = marker_size(mk, MS)
        d = MARKER_HALF[mk] * ms + 0.5 * MEW + A_STUB
        line = behind_marker(r.resample_q025, r.resample_q975, r.sigma1_original, d, pt_per_decade)
        box = behind_marker(r.resample_q25, r.resample_q75, r.sigma1_original, d, pt_per_decade)
        if line:
            ax.plot(line, [i, i], color=GREY_95, lw=0.9, solid_capstyle="butt", zorder=2)
        if box:
            ax.barh(i, box[1] - box[0], left=box[0], height=A_BOX, color=GREY_IQR, lw=0, zorder=2.5)
        ax.plot(r.sigma1_original, i, marker=mk, ms=ms, mfc=FAMILY_COLOR[r.family], mec="white", mew=MEW, ls="none",
                zorder=3)
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.05", "0.1", "0.2", "0.5", "1", "2", "5"]))
    ax.xaxis.set_minor_locator(FixedLocator([0.06, 0.07, 0.08, 0.09, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 3, 4, 6, 7]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Sensor index $\sigma_1$")
    ax.set_yticks(y)
    ax.set_yticklabels([flow_label(f) for f in boot.flow])
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.spines["left"].set_visible(False)

    # shares of the resamples that keep the band and N, one thin bar per flow, the column title above the column
    for (x0, w), col, head in zip(A_BARS, ("share_same_band", "share_same_N"), ("Same $\\sigma_1$ band", "Same $N$")):
        axb = axes_mm(fig, x0, A_TOP, w, H)
        axb.barh(y, 100 * boot[col], height=0.40, color=GREY_BAR, lw=0, zorder=2)
        axb.set_xlim(0, 100)
        axb.set_ylim(n - 0.5, -0.5)
        axb.set_xticks([0, 50, 100])
        axb.set_yticks([])
        axb.spines["left"].set_visible(False)
        axb.axvline(0, color=INK, lw=LW_MIN, zorder=3)
        for v in (50, 100):
            axb.axvline(v, color=GREY_GRID, lw=LW_MIN, zorder=1)
        axb.set_xlabel("% of resamples")
        text_mm(fig, x0 + 0.5 * w, A_TOP - A_HEAD, head, fontsize=FS_LABEL, ha="center", va="baseline")

    # key above the sigma1 plot, one table: the family markers (sigma1 at the original sensors) in two rows and the
    # two ranges of the resamples in a third row, each row named at its left
    hf = {h.get_label()[0]: h for h in family_handles(ms=MS, include_dns=False, letters=True)}
    for h in hf.values():
        h.set_markeredgewidth(MEW)
    h_iqr = Patch(fc=GREY_IQR, ec="none", label="Interquartile range")
    h_95 = Line2D([], [], color=GREY_95, lw=0.9, label="Central 95%")
    blank = Line2D([], [], ls="none", label=" ")
    leg = legend_mm(fig, [hf["P"], hf["I"], h_iqr, hf["T"], hf["S"], h_95, hf["O"], blank], A_LEFT + A_KEY_X,
                    A_KEY_Y, ncol=3, columnspacing=2.2, handlelength=1.6, handleheight=0.55, handletextpad=0.6,
                    labelspacing=0.5)                # filled by columns: P, I, box | T, S, line | O
    fig.draw_without_rendering()
    base = {t.get_text(): t.get_transform().transform(t.get_position())[1] / fig.bbox.height
            for t in leg.get_texts()}                # baseline of each entry (figure fraction)
    for entry, name in ((hf["P"].get_label(), "Original sensors"), (h_iqr.get_label(), "Sensor resamples")):
        fig.text(mm_to_fig(fig, A_LEFT, 0.0)[0], base[entry], name, fontsize=FS_TEXT, color=INK, ha="left",
                 va="baseline")
    panel_title(fig, "a", LETTER_X, 1.0, r"$\sigma_1$ under resampled sensors")
    return A_TOP + H


def panel_b(fig, sb, top):
    """Spearman rho under the resampled sensors, over the Sobol sensor sets and at the original sensors."""
    def row(series, stat):
        m = sb[(sb.series == series) & (sb.statistic == stat)]
        assert len(m) == 1
        return m.iloc[0]

    sob = sb[sb.series == "Sobol sensor set"]
    assert len(sob) == 10
    L, W, H = 37.0, 49.0, BC_H
    xlim = (-0.932, -0.768)
    ax = rows_axes(fig, L, top + BC_HEAD, W, H, xlim)
    mm_x = (xlim[1] - xlim[0]) / W                   # data units per mm
    groups = (("rho_seed0_r", "Error ratio $r$ at seed 0", 3.0), ("rho_three_seed_r", "Error ratio $r$ over three seeds", 28.5))
    BOX = 2.6                                        # height of the interquartile box (mm)
    for col, head, y0 in groups:
        y_res, y_sob = y0 + 6.6, y0 + 13.8
        row_text(ax, -L + 7.0, y0, head, ha="left")
        row_text(ax, -2.5, y_res, "Resampled sensors", ha="right")
        row_text(ax, -2.5, y_sob, "Sobol sensor sets", ha="right")
        lo, hi = row("sensor resamples", "percentile 2.5")[col], row("sensor resamples", "percentile 97.5")[col]
        q1, q3 = row("sensor resamples", "percentile 25")[col], row("sensor resamples", "percentile 75")[col]
        med = row("sensor resamples", "median")[col]
        ax.plot([lo, hi], [y_res, y_res], color=GREY_95, lw=0.9, solid_capstyle="butt", zorder=2)
        ax.fill_between([q1, q3], y_res - BOX / 2, y_res + BOX / 2, color=GREY_IQR, lw=0, zorder=2.5)
        ax.plot([med, med], [y_res - BOX / 2, y_res + BOX / 2], color="white", lw=1.0, solid_capstyle="butt",
                zorder=2.7)
        vals = sob[col].to_numpy()
        off = swarm_offsets(vals, width=1.75 * mm_x, step=1.75)
        ax.plot(vals, y_sob + off, "o", ms=4.6, mfc=GREY_DOT, mec="white", mew=0.5, ls="none", zorder=3)
        orig = row("original sensors", "value")[col]
        ax.plot([orig, orig], [y_res - 3.4, y_sob + 4.6], color=WANO_DARK, lw=1.4, solid_capstyle="butt", zorder=2.8)
    ax.set_xticks([-0.92, -0.88, -0.84, -0.80])
    ax.xaxis.set_major_formatter(lambda v, _p: f"−{abs(v):.2f}")
    ax.set_xlabel(r"Spearman $\rho$ of $\sigma_1$ with $\log r$")
    hb = [Line2D([], [], marker="|", ms=9.0, mew=1.4, color=WANO_DARK, ls="none", label="Original sensors")]
    legend_mm(fig, hb, L + W - 31.0, top + 5.2, ncol=1, handlelength=1.0, handletextpad=0.5)
    panel_title(fig, "b", LETTER_X, top, r"$\rho$ under resampled and new sensors")


def panel_c(fig, sc, top):
    """Change of rho when one constant of sigma1 changes."""
    v = {(r.constant, str(r.value)): r for r in sc.itertuples()}
    groups = [("Energy floor $\\eta$ (default 0.1)", "energy floor eta", [("0.05", "0.05"), ("0.2", "0.2")]),
              ("Sub-intervals (default halves)", "sub-intervals", [("Thirds", "thirds"), ("Quarters", "quarters")]),
              ("Samples per series (default 2,401)", "samples per sensor series",
               [("1,201", "1201"), ("4,801", "4801")])]
    assert sorted(v) == sorted((c, k) for _, c, items in groups for _, k in items)
    rho_default = float(sc.rho_default_seed0_r.iloc[0])
    assert np.allclose(sc.rho_default_seed0_r, rho_default) and (sc.n_flows == N_FLOWS).all()

    X0 = 96.0                                        # left edge of the group headings
    L, W, H = 124.0, 25.0, BC_H
    ax = rows_axes(fig, L, top + BC_HEAD, W, H, (-0.10, 0.47))
    c_rho, c_n = W + 6.9, W + 20.0                   # centres of the two text columns (mm from the plot area)
    x_rho, x_n = c_rho + 4.65, c_n + 1.55            # right edges of their numbers ("−0.894" and "22" are centred)
    ROW, GAP = 4.3, 1.5
    yy = 3.0
    row_text(ax, c_rho, yy - 3.8, r"$\rho$", ha="center", va="baseline", color=MUTED)
    row_text(ax, c_n, yy - 3.8, "Flows with\nchanged $N$", ha="center", va="baseline", color=MUTED,
             linespacing=1.2)
    row_text(ax, X0 - L, yy, "Default constants", ha="left")
    row_text(ax, x_rho, yy, signed(round(rho_default, 3)), ha="right")
    yy += ROW + GAP
    for head, const, items in groups:
        row_text(ax, X0 - L, yy, head, ha="left")
        ax.plot([0, 0], [yy + 0.5 * ROW, yy + (len(items) + 0.5) * ROW], color="#9AA0A6", lw=LW_MIN, zorder=1)
        for lab, key in items:
            yy += ROW
            r = v[(const, key)]
            ax.plot([r.delta_rho_ci95_lo, r.delta_rho_ci95_hi], [yy, yy], color=GREY_IQR, lw=1.2,
                    solid_capstyle="butt", zorder=2)
            ax.plot(r.delta_rho, yy, "o", ms=4.8, mfc=GREYS[0], mec="white", mew=0.5, zorder=3)
            row_text(ax, -2.5, yy, lab, ha="right")
            row_text(ax, x_rho, yy, f"−{abs(r.rho_seed0_r):.3f}", ha="right")
            row_text(ax, x_n, yy, f"{int(r.n_flows_N_changed)}", ha="right")
        yy += ROW + GAP
    assert yy - 1.5 * ROW - GAP <= H                 # the last row lies inside the plot area
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xticklabels(["0", "+0.2", "+0.4"])
    ax.set_xlabel(r"Change of $\rho$, $\Delta\rho$")
    panel_title(fig, "c", X0 - 6.0, top, r"$\rho$ under changed constants")


def main():
    boot = source("SuppFig5_a")                      # the 29 flows, in the order of sigma1
    assert len(boot) == N_FLOWS and (np.diff(boot.sigma1_original.values) >= 0).all()
    assert set(boot.flow) == set(FLOW_IDS) and set(boot.family) == set(FAMILY_LETTERS)
    sb = source("SuppFig5_b")
    sc = source("SuppFig5_c")                        # one row per changed constant
    orig = sb[sb.series == "original sensors"].iloc[0]
    assert abs(float(sc.rho_default_seed0_r.iloc[0]) - orig.rho_seed0_r) < 1e-9

    fig = new_figure(FIG_H)
    bottom_a = panel_a(fig, boot)
    top_bc = bottom_a + BC_GAP
    panel_b(fig, sb, top_bc)
    panel_c(fig, sc, top_bc)
    save(fig, "si/SuppFig5")


if __name__ == "__main__":
    main()
