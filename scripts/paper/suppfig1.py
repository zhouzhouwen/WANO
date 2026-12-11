"""Supplementary Fig. 1 - Flow I6 through time (drawn from source_data/SuppFig1_{a,b,c}.csv.gz and SuppFig1_d.csv).

Flow I6 at the middle test Re = 200 at four instants (columns: t = 5.6, 18, 30.4 and T = 40), seed 0, picked learning
rate 2e-3 for both methods.

a  velocity: streamlines coloured by speed, from the same seeds for the reference (upper row) and WANO (lower row)
b  pressure and c  temperature: the periodic box with the octant nearest the viewer cut away, reference and WANO,
   with the light shading of the side faces that the other cut-away renders of the paper carry
   Under every column of a block, the relative error at that instant of WANO and of the single network at equal GPU
   time. The single network at equal GPU time is shown by its errors only. Every column has its own color scale,
   shared by its two renders (limits in the source data of panel d): the speed over the range of the lines drawn, the
   pressure centered on the mean of the reference, the temperature symmetric about zero. The four times head every
   block.
d  relative error of both methods against time (logarithmic axis) for the three field groups, with the four instants
   (dotted lines, rings on the curves) and the six amplitude switches (slender triangles, so that the switches
   0.7 time units apart stay separate)

    python scripts/paper/suppfig1.py    # writes si/SuppFig1.pdf and .png into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import (CMAP_PRESSURE, CMAP_SPEED, CMAP_TEMPERATURE, EVENT_ORANGE, FIELD_LABEL,  # noqa: E402
                        FIELD_SYMBOL, FS_TEXT, FS_TITLE, GREYS, INK, LW_MIN, METHOD_STYLE, SINGLE_DARK, WANO,
                        WANO_DARK, axes_mm, new_figure, panel_letter, save, signed, source, text_mm)

import numpy as np                                        # noqa: E402
from matplotlib.colors import Normalize                   # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402
from matplotlib.path import Path as MarkerPath            # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter   # noqa: E402

import render3d as r3                                     # noqa: E402

FIG_H = 233.0                    # figure height in mm (180 mm wide)
LABEL_X = 7.0                    # left edge of the block titles and row labels (mm)
LEFT = 36.0                      # left edge of the first render column: room for the row labels
PITCH = 35.5                     # distance between render columns
CUBE = 21.0                      # side of a render
ROW_GAP = 1.0                    # between the reference and the WANO render
HEAD = 6.0                       # title line of a block
ERR_GAP, ERR_PITCH = 3.0, 3.9    # error rows under the renders: first baseline offset and line pitch
BLOCK = 61.0                     # distance between the tops of two blocks
TOP = 1.0
BAR_W, BAR_H, BAR_DX = 1.6, 22.0, 1.8
CUT = 0.5                        # as in the source data: half of each edge is cut away
REFINE = 2                       # the patches of b and c are drawn on a grid this many times finer (cubic spline)
BLOCKS = (("a", "u", "velocity"), ("b", "p", "p"), ("c", "th", "th"))   # letter, field key, error group
D_LEFT, D_W, D_GAP, D_H = 17.0, 49.0, 6.5, 26.0                          # panel d: three plot areas
D_HEAD = 7.5                     # panel d: from the letter and title line down to the plot areas
Y_LIM = (0.3, 30.0)              # error axis of panel d (%)
RING = 3.0                       # rings at the four instants (pt)
SWITCH_H = 5.0                   # height of a switch triangle (pt)
# A downward triangle 0.4 times as wide as it is high (0.7 mm): narrower than the 0.86 mm between the switches at
# t = 5.2 and 5.9 on the 49 mm time axis, so that the six switches can be counted.
SLENDER = MarkerPath([(-0.2, 0.5), (0.2, 0.5), (0.0, -0.5), (-0.2, 0.5)], closed=True)


def time_label(t: float, horizon: float) -> str:
    return rf"$t$ = $T$ = {t:g}" if abs(t - horizon) < 1e-9 else rf"$t$ = {t:g}"


def percent(v: float) -> str:
    return f"{100.0 * v:.1f}%"


def nice_ticks(norm, symmetric: bool = False):
    """Two or three round tick values inside the limits of a colour scale."""
    if symmetric:
        a = max(v for v in (0.1, 0.2, 0.4, 0.5, 1.0, 1.5, 2.0) if v <= 0.97 * norm.vmax)
        return [-a, 0.0, a]
    ticks = MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(norm.vmin, norm.vmax)
    span = norm.vmax - norm.vmin
    ticks = [float(v) for v in ticks if norm.vmin + 0.02 * span <= v <= norm.vmax - 0.02 * span]
    if len(ticks) == 3 and max(len(signed(v)) for v in ticks) >= 5:   # long labels (−0.25): the outer two only, so
        ticks = [ticks[0], ticks[-1]]                                 # that the labels stay clear of the next column
    return ticks


def refine(patches: dict, k: int = REFINE) -> dict:
    """The patches of a cut-away box on a grid k times finer, so that no grid cell shows in print: the node values
    of the source data are interpolated by a cubic spline (render3d.resample)."""
    out = {}
    for name, q in patches.items():
        shape = tuple((m - 1) * k + 1 for m in q["V"].shape)
        out[name] = dict(q, V=r3.resample(q["V"], shape), **{c: r3.resample(q[c], shape, order=1) for c in "XYZ"})
    return out


def main():
    A, D = source("SuppFig1_a"), source("SuppFig1_d")
    tables = {"u": A, "p": source("SuppFig1_b"), "th": source("SuppFig1_c")}
    times = sorted(A.t.unique())
    horizon = float(D[D.element == "error_curve"].t.max())
    err = D[D.element == "error_at_instant"].set_index(["field", "method", "t"]).value
    lim = D[D.element.isin(["color_low", "color_high"])].set_index(["field", "t", "element"]).value
    bounds = r3.cube(2 * np.pi)
    mode = r3.settings("small", edge_lw=0.5, line_lw=0.8, margin_mm=0.3)
    fig = new_figure(FIG_H)

    # ── a to c: the fields at the four instants ──
    for b, (letter, key, group) in enumerate(BLOCKS):
        y0 = TOP + b * BLOCK
        y_ref, y_wano = y0 + HEAD, y0 + HEAD + CUBE + ROW_GAP
        y_err = y_wano + CUBE + ERR_GAP
        panel_letter(fig, letter, 1.0, y0)
        text_mm(fig, LABEL_X, y0 + 0.4, FIELD_LABEL[key], fontsize=FS_TITLE)
        text_mm(fig, LABEL_X, y_ref + CUBE / 2, "Reference", va="center")
        text_mm(fig, LABEL_X, y_wano + CUBE / 2, "WANO", va="center", color=WANO_DARK)
        text_mm(fig, LABEL_X, y_err, "Error, WANO", va="center", color=WANO_DARK)
        text_mm(fig, LABEL_X, y_err + ERR_PITCH, "Error, single network", va="center", color=SINGLE_DARK)
        cmap = {"u": CMAP_SPEED, "p": CMAP_PRESSURE, "th": CMAP_TEMPERATURE}[key]
        for j, t in enumerate(times):
            x = LEFT + j * PITCH
            text_mm(fig, x + CUBE / 2, y0 + 0.6, time_label(t, horizon), ha="center", fontsize=FS_TITLE)
            norm = Normalize(float(lim[group, t, "color_low"]), float(lim[group, t, "color_high"]))
            df = tables[key]
            df = df[df.t == t]
            for method, y in (("reference", y_ref), ("WANO", y_wano)):
                g = df[df.method == method]
                rect = (x, y, CUBE, CUBE)
                if key == "u":
                    r3.stream_box(fig, rect, r3.table_to_lines(g), bounds, cmap=cmap, norm=norm, mode=mode,
                                  max_lines=None)
                else:
                    r3.cutaway_box(fig, rect, refine(r3.table_to_patches(g)), bounds, cut=CUT, cmap=cmap, norm=norm,
                                   mode=mode)
            cb = r3.colorbar(fig, cmap, norm,
                             (x + CUBE + BAR_DX, y_wano - ROW_GAP / 2 - BAR_H / 2 + 1.5, BAR_W, BAR_H),
                             FIELD_SYMBOL["speed" if key == "u" else key], orientation="vertical", label_on="top",
                             ticks=nice_ticks(norm, symmetric=key == "th"))
            cb.ax.tick_params(length=1.8, pad=3.0)                # keeps a minus sign clear of its tick mark
            text_mm(fig, x + CUBE / 2, y_err, percent(err[group, "WANO", t]), ha="center", va="center",
                    color=WANO_DARK)
            text_mm(fig, x + CUBE / 2, y_err + ERR_PITCH, percent(err[group, "single network", t]), ha="center",
                    va="center", color=SINGLE_DARK)

    # ── d: the errors against time ──
    y_d = TOP + 3 * BLOCK + 1.0
    panel_letter(fig, "d", 1.0, y_d)
    curves = D[(D.element == "error_curve") & (D.t > 0)]          # the error is zero at t = 0 (the given state)
    switches = D[D.element == "switch"].t.to_numpy(float)
    for i, (_, key, group) in enumerate(BLOCKS):
        x_d = D_LEFT + i * (D_W + D_GAP)
        ax = axes_mm(fig, x_d, y_d + D_HEAD, D_W, D_H)
        text_mm(fig, x_d + D_W / 2, y_d + 0.4, FIELD_LABEL[key], ha="center", fontsize=FS_TITLE)   # as in a to c
        for t in times:                                           # a stem from the time axis up to the larger error
            top = 100.0 * max(err[group, m, t] for m in ("WANO", "single network"))
            ax.plot([t, t], [Y_LIM[0], top], color=GREYS[3], lw=LW_MIN, ls=(0, (1.5, 2.0)), zorder=1,
                    clip_on=False)
        for method in ("single network", "WANO"):
            st = METHOD_STYLE[method]
            c = curves[(curves.field == group) & (curves.method == method)].sort_values("t")
            ax.plot(c.t, 100.0 * c.value, color=st["color"], lw=1.1, zorder=3 if method == "WANO" else 2)
            ax.plot(times, [100.0 * err[group, method, t] for t in times], ls="none", marker="o", ms=RING,
                    mfc="white", mec=st["color"], mew=1.0, zorder=4, clip_on=False)
        ax.plot(switches, np.full(switches.shape, 1.06), ls="none", marker=SLENDER, ms=SWITCH_H, mfc=EVENT_ORANGE,
                mec="none", transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
        ax.set_yscale("log")
        ax.set_xlim(0.0, horizon)
        ax.set_ylim(*Y_LIM)
        ax.xaxis.set_major_locator(FixedLocator([0, 10, 20, 30, 40]))
        ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
        ax.yaxis.set_major_formatter(FuncFormatter(signed))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.minorticks_off()
        ax.set_xlabel("Time $t$")
        if i == 0:
            ax.set_ylabel("Relative error (%)")
        else:
            ax.tick_params(labelleft=False)
        if i == 0:
            handles = [Line2D([], [], color=WANO, lw=1.1, label="WANO"),
                       Line2D([], [], color=SINGLE_DARK, lw=1.1, label="Single network")]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=FS_TEXT,
                      handlelength=1.5, columnspacing=1.6, borderaxespad=0.1, labelcolor=INK)
    save(fig, "si/SuppFig1")


if __name__ == "__main__":
    main()
