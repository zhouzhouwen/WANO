"""Supplementary Fig. 9 - Grids and convergence of the 15 DNS flows (drawn from source_data/SuppFig9_{a,b}.csv).

a  grid points per side at each of the nine Re (100 to 1,600). DNS2 and DNS3 share one grid sequence (open black
   hexagons), DNS1 has its own (grey hexagons), and DNS4 ... DNS15 use 256^2 at every Re (pale band).
b  convergence at the largest Re (1,600), one row per flow (DNS1 ... DNS15), the grid used at Re = 1,600 and the
   coarser grids compared beside the flow. Three columns on one logarithmic axis: the grid used against the coarser
   grids (dark: the next-coarser grid, which the acceptance criterion tests at the training sensors; grey: the grid two
   levels coarser of DNS2 and DNS3), against the finer 288^2 grid (DNS4 ... DNS15), and the time-step error estimate of
   the run used. Filled markers give the error metric at the 32 training sensors (field where the difference is
   largest), open markers at the 16,384 evaluation points; the two sit above and below the guide of a row because they
   nearly coincide. The time-step error is given at the sensors. The dashed lines mark the acceptance criterion 1e-4,
   drawn in every column for reference.

The figure is 160 mm wide, the text width of the Supplementary Information, so it prints at its own size.

    python scripts/paper/suppfig9.py    # writes si/SuppFig9 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import (DNS_IDS, EVENT, FS_LABEL, FS_TEXT, GREYS, INK, MUTED, PT_PER_MM, axes_mm,   # noqa: E402
                        flow_label, marker_size, new_figure, panel_letter, save, source, text_mm)

import matplotlib as mpl                                   # noqa: E402
import numpy as np                                         # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg    # noqa: E402
from matplotlib.lines import Line2D                        # noqa: E402
from matplotlib.mathtext import MathTextParser             # noqa: E402
from matplotlib.text import Text                           # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter   # noqa: E402
from matplotlib.transforms import Affine2D                 # noqa: E402

FIG_W = 160.0                                # figure width in mm (the 16 cm text width)
DARK = GREYS[1]                              # b: markers of the tested comparison, the finer grid and the time step
UNTESTED = GREYS[3]                          # b: markers of the grid two levels coarser
GUIDE = GREYS[5]                             # row guides of b
MS_FILLED, MS_OPEN = 4.2, 3.3                # markers of b (pt): the open one has a 0.9 pt edge
TICK_BASE, LABEL_BASE = 5.7, 10.4            # tick labels and axis label below the axis line (mm), as in the other
LETTER_DROP = 2.78                           # baseline of a panel letter below its top (mm), as panel_letter sets it
MATH = MathTextParser("path")
LADDER = {"upper": dict(color="#111111", mfc="white", mec="#111111", mew=0.9, ms=5.6),     # a: DNS2 and DNS3
          "lower": dict(color=MUTED, mfc=MUTED, mec="white", mew=0.5, ms=4.4)}             # a: DNS1
FLAT = dict(color="#D5D8DC", lw=3.4)         # a: DNS4 ... DNS15 at 256^2 at every Re
X_LIM = (1e-16, 1e-2)                        # b: common axis of the three columns
COLS = (("coarser grid", "Coarser grids"), ("finer grid", "Finer grid, 288$^{\\mathdefault{2}}$"),
        ("time step", "Time-step error"))


def squared(n) -> str:
    """n squared, the exponent as a mathtext superscript in the text font."""
    return f"{int(n)}$^{{\\mathdefault{{2}}}}$"


def exact_baselines(fig):
    """Keep the baseline of every label that holds mathematics exact in vector output (PDF, SVG). There matplotlib
    draws the glyphs of such a label ceil(h) - h points above its baseline (h: height of the typeset label in points,
    up to 0.35 mm), while a plain label and the raster output sit on the baseline, so the labels of a row would not
    line up in the PDF. Each label is lowered by that amount while a vector renderer draws it. Call once, before
    saving."""
    def patch(txt):
        draw = txt.draw

        def draw_exact(renderer):
            if isinstance(renderer, RendererAgg) or "$" not in txt.get_text():
                return draw(renderer)
            lift = MATH.parse(txt.get_text(), 72, txt.get_fontproperties()).glyphs[0][4]
            assert 0.0 <= lift < 1.0
            trans = txt.get_transform()
            txt.set_transform(trans + Affine2D().translate(0.0, -lift * renderer.points_to_pixels(1.0)))
            try:
                draw(renderer)
            finally:
                txt.set_transform(trans)
        txt.draw = draw_exact

    for txt in fig.findobj(Text):
        if "$" in txt.get_text():
            assert txt.get_rotation() == 0 and not txt.get_text().startswith(("$^", "$_"))
            patch(txt)


def bottom_axis_text(ax, height, label=None):
    """Tick labels (and the axis label) of the bottom axis on fixed baselines below the axis line (height: plot area,
    mm), so that labels with superscripts line up with plain ones."""
    ax.tick_params(axis="x", which="major", pad=TICK_BASE * PT_PER_MM - mpl.rcParams["xtick.major.size"])
    for t in ax.get_xticklabels():
        t.set_verticalalignment("baseline")
    if label:
        ax.set_xlabel(label, va="baseline")
        ax.xaxis.set_label_coords(0.5, -LABEL_BASE / height)


def panel_a(fig, grids, left, top, width, height):
    """Grid points per side at the nine Re."""
    by = {c: grids[grids.flow == c].sort_values("re_index") for c in DNS_IDS}
    Re = by["DNS1"].Re.to_numpy(float)
    assert np.allclose(Re, 100 * 2 ** (np.arange(9) / 2))
    n = {c: by[c].grid_points_per_side.to_numpy(int) for c in DNS_IDS}
    assert np.array_equal(n["DNS2"], n["DNS3"]) and not np.array_equal(n["DNS1"], n["DNS2"])
    flat = DNS_IDS[3:]
    assert all((n[c] == 256).all() for c in flat)
    ax = axes_mm(fig, left, top, width, height)
    ax.set_xscale("log")
    ax.set_yscale("log", base=2)
    ax.plot(Re, n[flat[0]], color=FLAT["color"], lw=FLAT["lw"], solid_capstyle="butt", zorder=2)
    for st, y, z in ((LADDER["upper"], n["DNS2"], 3), (LADDER["lower"], n["DNS1"], 3.5)):
        ax.plot(Re, y, color=st["color"], lw=1.0, marker="h", ms=marker_size("h", st["ms"]), mfc=st["mfc"],
                mec=st["mec"], mew=st["mew"], zorder=z)
    ax.text(560, 690, f"{flow_label('DNS2')}, {flow_label('DNS3')}", color="#111111", ha="right", va="bottom")
    ax.text(900, 360, flow_label("DNS1"), color=MUTED, ha="left", va="top")
    ax.text(1650, 268, f"{flow_label('DNS4')}–{flow_label('DNS15')}", color=GREYS[2], ha="right", va="bottom")
    ax.set_xlim(85, 1900)
    ax.set_ylim(225, 900)
    xt = [100, 200, 400, 800, 1600]
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v:,}" for v in xt]))
    ax.xaxis.set_minor_locator(FixedLocator(list(Re[1::2])))
    ax.xaxis.set_minor_formatter(NullFormatter())
    yt = [256, 384, 512, 768]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FixedFormatter([str(v) for v in yt]))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Grid points per side")
    bottom_axis_text(ax, height, "Reynolds number $\\mathrm{Re}$")


def glyph(ax, x, y, filled, color=DARK):
    """One marker of b: filled for the training sensors, open for the evaluation points."""
    if filled:
        ax.plot(x, y, "o", ms=MS_FILLED, mfc=color, mec="white", mew=0.5, zorder=3, clip_on=False)
    else:
        ax.plot(x, y, "o", ms=MS_OPEN, mfc="white", mec=color, mew=0.9, zorder=3, clip_on=False)


def panel_b(fig, conv, top):
    """Convergence at Re = 1,600: one row per flow, three columns on one logarithmic axis. `top` is the top of the
    panel (its letter). Returns the bottom of the plot area (mm)."""
    assert np.allclose(conv.Re, 1600) and (conv.criterion == 1e-4).all()
    assert tuple(conv.flow.drop_duplicates()) == DNS_IDS
    X_FLOW, X_USED, X_COARSE = 0.6, 13.2, 30.0
    X_AX, W_AX, GAP_AX = 50.0, 33.2, 5.0
    ROW, OFF, GROUP_GAP = 4.4, 1.0, 2.4          # row pitch, half split of a row, space after DNS3 (mm)
    BASE = 1.0                                   # baseline of a row label below the row centre (mm)
    y_head = top + 8.6                           # baseline of the column headers
    y0 = top + 12.2                              # top of the plot areas
    rows, y = [], 0.5 * ROW + 0.4
    for k, c in enumerate(DNS_IDS):
        if k == 3:
            y += GROUP_GAP
        g = conv[conv.flow == c]
        rows.append(dict(flow=c, y=y, g=g, used=int(g.grid_used.iloc[0])))
        y += ROW
    height = y - 0.5 * ROW + 0.4
    # header of the label columns
    for x, lab in ((X_FLOW, "Flow"), (X_USED, "Grid used"), (X_COARSE, "Coarser")):
        text_mm(fig, x, y_head, lab, va="baseline", color=MUTED)
    axes = []
    for j, (kind, title) in enumerate(COLS):
        x_ax = X_AX + j * (W_AX + GAP_AX)
        ax = axes_mm(fig, x_ax, y0, W_AX, height)
        ax.set_xscale("log")
        ax.set_xlim(*X_LIM)
        ax.set_ylim(height, 0.0)                 # mm below the top of the plot area
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        tr = ax.get_xaxis_transform()
        ax.plot([1e-4, 1e-4], [0.0, 1.0], transform=tr, color=EVENT, lw=0.6, ls=(0, (4, 2.6)), zorder=1)
        text_mm(fig, x_ax + W_AX / 2, y_head, title, ha="center", va="baseline", fontsize=FS_LABEL)
        for r in rows:
            ax.plot([0.0, 1.0], [r["y"], r["y"]], transform=ax.get_yaxis_transform(), color=GUIDE, lw=0.6,
                    zorder=0.5)
        xt = [1e-16, 1e-12, 1e-8, 1e-4]
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_major_formatter(FixedFormatter([f"$\\mathdefault{{10^{{{int(np.log10(v))}}}}}$" for v in xt]))
        ax.xaxis.set_minor_locator(FixedLocator([10.0 ** e for e in range(-16, -1) if 10.0 ** e not in xt]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        bottom_axis_text(ax, height, "Relative difference at $\\mathrm{Re}$ = 1,600" if j == 1 else None)
        axes.append(ax)
    for r in rows:
        g, yc = r["g"], r["y"]
        y_base = y0 + yc + BASE
        text_mm(fig, X_FLOW, y_base, flow_label(r["flow"]), va="baseline")
        text_mm(fig, X_USED, y_base, squared(r["used"]), va="baseline")
        coarse = g[g.comparison == "coarser grid"].sort_values("grid_compared", ascending=False)
        assert coarse.acceptance_test.iloc[0] == "yes" and (coarse.acceptance_test.iloc[1:] == "no").all()
        assert coarse.sensor_metric_worst_field.iloc[0] <= 1e-4                  # the acceptance test
        x_txt = X_COARSE
        for k, cr in enumerate(coarse.itertuples()):
            lab = squared(cr.grid_compared) + ("," if k < len(coarse) - 1 else "")
            t = text_mm(fig, x_txt, y_base, lab, va="baseline", color=INK if k == 0 else UNTESTED)
            x_txt += 9.3
            mark = DARK if k == 0 else UNTESTED
            glyph(axes[0], cr.sensor_metric_worst_field, yc - OFF, True, mark)
            glyph(axes[0], cr.evaluation_metric_worst_field, yc + OFF, False, mark)
        fine = g[g.comparison == "finer grid"]
        assert len(fine) == (0 if r["flow"] in DNS_IDS[:3] else 1)
        for fr in fine.itertuples():
            assert fr.grid_compared == 288 and fr.acceptance_test == "no"
            glyph(axes[1], fr.sensor_metric_worst_field, yc - OFF, True)
            glyph(axes[1], fr.evaluation_metric_worst_field, yc + OFF, False)
        step = g[g.comparison == "time step"]
        assert len(step) == 1 and len(g) == len(coarse) + len(fine) + 1
        glyph(axes[2], float(step.sensor_metric_worst_field.iloc[0]), yc, True)
    return y0 + height


def key(fig, x, y):
    """Key of b: markers and the dashed criterion line, one entry per line, the top left corner at (x, y) mm."""
    handles = [Line2D([], [], marker="o", ms=MS_FILLED, mfc=DARK, mec="white", mew=0.5, ls="none"),
               Line2D([], [], marker="o", ms=MS_OPEN, mfc="white", mec=DARK, mew=0.9, ls="none"),
               Line2D([], [], marker="o", ms=MS_FILLED, mfc=UNTESTED, mec="white", mew=0.5, ls="none"),
               Line2D([], [], color=EVENT, lw=0.6, ls=(0, (4, 2.6)))]
    labels = ["32 training sensors", "16,384 evaluation points", "Grid two levels coarser (DNS2, DNS3)",
              "Acceptance criterion"]
    fig.legend(handles, labels, loc="upper left", ncol=1, bbox_to_anchor=(x / FIG_W, 1 - y / FIG_H_MM[0]),
               borderaxespad=0, borderpad=0, handletextpad=0.5, handlelength=1.5, labelspacing=0.6,
               fontsize=FS_TEXT)


FIG_H_MM = [0.0]                              # set in main (the key places itself in figure fractions)


def main():
    grids = source("SuppFig9_a")
    conv = source("SuppFig9_b")
    assert tuple(grids.flow.drop_duplicates()) == DNS_IDS and set(conv.flow) == set(DNS_IDS)
    top_a, h_a = 6.0, 36.0
    top_b = top_a + h_a + 13.6
    rows_h = 0.8 + 15 * 4.4 + 2.4
    FIG_H_MM[0] = top_b + 12.2 + rows_h + LABEL_BASE + 1.6
    fig = new_figure(FIG_H_MM[0], FIG_W)
    panel_letter(fig, "a", 0.0, 0.6)
    panel_a(fig, grids, 15.0, top_a, 58.0, h_a)
    key(fig, 88.0, top_a + 9.5)
    panel_letter(fig, "b", 0.0, top_b)
    bottom = panel_b(fig, conv, top_b)
    assert abs(bottom - (top_b + 12.2 + rows_h)) < 1e-9
    exact_baselines(fig)
    save(fig, "si/SuppFig9")


if __name__ == "__main__":
    main()
