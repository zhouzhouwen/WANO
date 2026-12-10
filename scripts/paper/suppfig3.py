"""Supplementary Fig. 3 - Test errors by flow and field (drawn from source_data/SuppFig3_{a,b,c}.csv).

a  velocity, b  pressure, c  temperature. One column per benchmark flow, grouped by family and ordered by sigma1
   within a family, shaded by its sigma1 band. In each column, two pairs of markers on a logarithmic error axis: the
   single network at equal GPU time (grey square) joined to WANO's split chain (purple circle), at the three
   interpolation Re (filled markers, left) and at the two extrapolation Re (open markers, right). Each marker is the
   geometric mean of the time-mean relative errors over those Re, at seed 0 and at the picked learning rates. The
   joining line is purple where the split chain has the lower error and grey where it has the higher one. A flow
   whose pressure is identically zero has an empty column in panel b (the note at the right of the panel title names
   these flows). The square is drawn larger than the circle, so its corners show where the two errors coincide. The
   three error axes have the same length per decade, so a joining line of a given length is the same error ratio in
   every panel. A thin vertical line separates two families in every panel. The families are named under panel c on
   bars of their colours.

    python scripts/paper/suppfig3.py    # writes si/SuppFig3.pdf and .png into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import (BAND_LABEL, BAND_ONE_NET, BAND_SPLIT, BANDS, FAMILY_COLOR, FAMILY_LABEL,  # noqa: E402
                        FAMILY_LETTERS, FIELD_LABEL, FIELD_SYMBOL, FLOW_IDS, FLOW_INFO, FS_TEXT, FS_TITLE, INK, LW,
                        LW_MIN, SINGLE, SINGLE_DARK, WANO, axes_mm, canvas_mm, flow_label, flow_labels, mm_to_fig,
                        new_figure, panel_letter, save, source, text_mm)

import numpy as np                                                   # noqa: E402
from matplotlib.legend_handler import HandlerTuple                    # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402
from matplotlib.patches import Patch                                  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter   # noqa: E402

BOTTOM = 13.0                    # below the plot area of panel c: flow names, family bars and names (mm)
LEFT, WIDTH = 17.0, 162.0        # plot areas: left edge and width (mm); 1 mm stays free at either side of the figure
TOP_A, PANEL_GAP = 21.0, 16.5    # top of panel a, distance from the bottom of a plot area to the top of the next (mm)
MM_PER_DECADE = 11.5             # the same in every panel, so that a line of a given length is the same error ratio
Y_TOP = 400.0                    # upper end of every error axis (%)
FAMILY_GAP = 0.5                 # extra space between two families, in flow columns
X_MARGIN = 0.45                  # space left of the first and right of the last flow column, in flow columns
DX = 0.23                        # offset of the interpolation (left) and extrapolation (right) pair in a column
MS_SINGLE, MS_WANO = 4.2, 3.7    # marker sizes (pt): the circle is drawn on top of the square and is the smaller of
#                                  the two, so the corners of the square show where the two errors coincide
MEW_SINGLE, MEW_WANO = 0.8, 0.9  # marker edge widths (pt)
GRID = "#D5D8DC"
TITLE_UP = 4.6                   # base line of a panel title above its plot area (mm)
FAMILY_BAR_LW = 1.6              # the bar of a family under panel c, in the colour of the family (pt)
BAND_FACE = {BANDS[0]: BAND_ONE_NET, BANDS[1]: "#FFFFFF", BANDS[2]: BAND_SPLIT}
PANELS = (("a", "u", 0.005), ("b", "p", 0.02), ("c", "th", 0.02))     # letter, field, lower end of the error axis (%)
SINGLE_NAME, WANO_NAME = "single network", "WANO split chain"       # the method column of the source data
KINDS = (("interpolation", -DX, True), ("extrapolation", +DX, False))   # re_kind, offset, filled marker


def column_positions():
    """x of each flow column: one unit per flow, FAMILY_GAP more between two families."""
    x, pos = 0.0, {}
    for i, fid in enumerate(FLOW_IDS):
        if i and FLOW_INFO[fid].family != FLOW_INFO[FLOW_IDS[i - 1]].family:
            x += FAMILY_GAP
        pos[fid] = x
        x += 1.0
    return pos


def marker_style(method: str, filled: bool) -> dict:
    """Line2D keywords of one marker: grey square (single network) or purple circle (WANO), filled or open."""
    if method == SINGLE_NAME:
        return dict(marker="s", ms=MS_SINGLE, mfc=SINGLE if filled else "white", mec=SINGLE_DARK, mew=MEW_SINGLE)
    return dict(marker="o", ms=MS_WANO, mfc=WANO if filled else "white", mec=WANO, mew=MEW_WANO)


def shade_columns(ax, pos, band):
    """Background tint of each flow column by its sigma1 band (runs of equal band within a family are one patch)."""
    runs = []
    for fid in FLOW_IDS:
        b, x = band[fid], pos[fid]
        if runs and runs[-1][0] == b and abs(runs[-1][2] + 0.5 - (x - 0.5)) < 1e-9:
            runs[-1][2] = x
        else:
            runs.append([b, x, x])
    for b, x0, x1 in runs:
        if b != BANDS[1]:
            ax.axvspan(x0 - 0.5, x1 + 0.5, color=BAND_FACE[b], lw=0, zorder=0)


def panel_height(y_low: float) -> float:
    return MM_PER_DECADE * np.log10(Y_TOP / y_low)


def family_gaps(pos):
    """x of the middle of the gap between two families."""
    return [pos[b] - 0.5 - 0.5 * FAMILY_GAP for a, b in zip(FLOW_IDS[:-1], FLOW_IDS[1:])
            if FLOW_INFO[a].family != FLOW_INFO[b].family]


def draw_panel(fig, cv, letter, field, y_low, df, pos, top, last):
    height = panel_height(y_low)
    ax = axes_mm(fig, LEFT, top, WIDTH, height)
    band = df.drop_duplicates("flow").set_index("flow").band.to_dict()
    assert set(band) == set(FLOW_IDS)
    shade_columns(ax, pos, band)
    decades = [d for d in (0.01, 0.1, 1.0, 10.0, 100.0) if y_low < d < Y_TOP]
    for y in decades:
        ax.axhline(y, color=GRID, lw=LW_MIN, zorder=0.5)
    for x in family_gaps(pos):                                       # one hairline between two families
        ax.axvline(x, color=GRID, lw=LW_MIN, zorder=0.5)

    err = df[df.has_field == 1].set_index(["flow", "re_kind", "method"]).error * 100.0      # percent
    for fid in FLOW_IDS:
        for kind, dx, filled in KINDS:
            if (fid, kind, SINGLE_NAME) not in err.index:
                continue                                            # no such field in this flow: empty column
            e_single, e_wano = err[(fid, kind, SINGLE_NAME)], err[(fid, kind, WANO_NAME)]
            x = pos[fid] + dx
            ax.plot([x, x], [e_single, e_wano], color=WANO if e_wano < e_single else SINGLE_DARK, lw=LW,
                    solid_capstyle="butt", zorder=2)
            ax.plot([x], [e_single], ls="none", zorder=3, **marker_style(SINGLE_NAME, filled))
            ax.plot([x], [e_wano], ls="none", zorder=4, **marker_style(WANO_NAME, filled))

    ax.set_yscale("log")
    ax.set_ylim(y_low, Y_TOP)
    ax.yaxis.set_major_locator(FixedLocator(decades))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(FixedLocator([m * d for d in (0.001, 0.01, 0.1, 1, 10, 100) for m in range(2, 10)]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Test error (%)")
    ax.yaxis.set_label_coords(-12.0 / WIDTH, 0.5)                    # the same distance from the axis in every panel
    xs = [pos[f] for f in FLOW_IDS]
    x_lo, x_hi = xs[0] - X_MARGIN, xs[-1] + X_MARGIN
    ax.set_xlim(x_lo, x_hi)
    ax.set_xticks(xs)
    ax.set_xticklabels([flow_label(f) for f in FLOW_IDS])
    ax.tick_params(axis="x", length=0, pad=3.5)

    panel_letter(fig, letter, 1.0, top - 7.2)
    text_mm(fig, LEFT, top - TITLE_UP, FIELD_LABEL[field], fontsize=FS_TITLE, va="baseline")
    absent = [f for f in FLOW_IDS if (f, KINDS[0][0], SINGLE_NAME) not in err.index]
    if absent:                                                       # why these columns are empty
        note = f"{FIELD_SYMBOL[field]} ≡ 0 in {flow_labels(absent, last=', and ')}"
        text_mm(fig, LEFT + WIDTH, top - TITLE_UP, note, ha="right", va="baseline")

    if last:                                                         # the families under the flow names
        def x_mm(x):
            return LEFT + WIDTH * (x - x_lo) / (x_hi - x_lo)

        y_bar, y_text = top + height + 7.6, top + height + 9.0
        for fam in FAMILY_LETTERS:
            x = [pos[f] for f in FLOW_IDS if FLOW_INFO[f].family == fam]
            x0, x1 = x_mm(x[0] - 0.5), x_mm(x[-1] + 0.5)             # the whole width of the family's columns
            cv.plot([x0, x1], [y_bar, y_bar], color=FAMILY_COLOR[fam], lw=FAMILY_BAR_LW, solid_capstyle="butt")
            cv.text(0.5 * (x0 + x1), y_text, FAMILY_LABEL[fam], ha="center", va="top", fontsize=FS_TEXT, color=INK)
    return top + height


def draw_key(fig):
    """Methods and kinds of Reynolds number (first row), sigma1 bands (second row)."""
    def mark(method, filled):
        return Line2D([], [], ls="none", **marker_style(method, filled))

    handles = [(mark(SINGLE_NAME, True), mark(SINGLE_NAME, False)), (mark(WANO_NAME, True), mark(WANO_NAME, False)),
               (mark(SINGLE_NAME, True), mark(WANO_NAME, True)), (mark(SINGLE_NAME, False), mark(WANO_NAME, False))]
    labels = ["Single network", "WANO (split chain)", r"Interpolation $\mathrm{Re}$", r"Extrapolation $\mathrm{Re}$"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=mm_to_fig(fig, LEFT - 1.5, 0.6), ncol=4,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)}, handlelength=2.2, columnspacing=2.4,
               borderaxespad=0.0, fontsize=FS_TEXT)
    patches = [Patch(fc=BAND_FACE[b], ec="#B3B8BF", lw=LW_MIN, label=BAND_LABEL[b]) for b in BANDS]
    fig.legend(handles=patches, loc="upper left", bbox_to_anchor=mm_to_fig(fig, LEFT - 1.5, 5.4), ncol=3,
               handlelength=2.2, handleheight=0.9, columnspacing=2.4, borderaxespad=0.0, fontsize=FS_TEXT)


def main():
    pos = column_positions()
    plots = sum(panel_height(y_low) for _, _, y_low in PANELS)
    fig = new_figure(TOP_A + plots + (len(PANELS) - 1) * PANEL_GAP + BOTTOM)
    cv = canvas_mm(fig)                                              # the whole figure in mm: the output is 180 mm wide
    draw_key(fig)
    top = TOP_A
    for letter, field, y_low in PANELS:
        df = source(f"SuppFig3_{letter}")
        assert len(df) == 4 * len(FLOW_IDS) and (df.seed == 0).all()
        e = 100.0 * df[df.has_field == 1].error
        assert np.isfinite(e).all() and y_low < e.min() and e.max() < Y_TOP
        top = draw_panel(fig, cv, letter, field, y_low, df, pos, top, last=letter == PANELS[-1][0]) + PANEL_GAP
    save(fig, "si/SuppFig3")


if __name__ == "__main__":
    main()
