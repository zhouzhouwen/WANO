#!/usr/bin/env python
r"""Supplementary Fig. 2: the plans of the 29 benchmark flows.

One column per flow family (panels a to e: P, I, T, S, O), one tile per flow, ordered downward by ascending sensor
index sigma1. A tile shows the sensed rate of change M(t) over its time mean <M> on the horizon [0, T] and, directly
under it, the plan: the planned windows as a strip of alternating purple bars, or one grey bar where sigma1 < 0.8 and
WANO trains a single network. Above the tile: the flow id (bold for a three-dimensional flow), sigma1 and, where WANO
splits, the window count N. The vertical axis is linear from zero with the tile's own range, and logarithmic (one
common range, lighter shading) in the tiles whose largest M/<M> exceeds LOG_ABOVE, which are the seven impulsive
flows.

Reads source_data/SuppFig2_a.csv ... SuppFig2_e.csv (written by figure_build/extract_suppfig2.py of the manuscript
folder from the release planner). Writes si/SuppFig2.pdf, .png and .tiff into the figure folder, as
$WANO_FIGURE_FORMATS asks.

    python scripts/paper/suppfig2.py
"""
from decimal import ROUND_HALF_UP, Decimal

import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

from wano_style import *  # noqa: F401,F403
from wano_style import (FAMILY_COLOR, FAMILY_MARKER, FAMILY_NAME, FS_LABEL, FS_LETTER, FS_TEXT, FS_TITLE, GREYS,
                        LW_MIN, WIDTH_MM, axes_mm, canvas_mm, flow_label, marker_size, new_figure, save, source,
                        text_mm, window_strip)

PANELS = (("a", "P"), ("b", "I"), ("c", "T"), ("d", "S"), ("e", "O"))
HEADER = {"P": "Periodic or\npulsating forcing"}          # the other family names fit on one line

# ---- layout (mm) -------------------------------------------------------------------------------------------------
X_LEFT = 7.4                       # left edge of column a (left of it: the shared axis label)
COL_GAP = 4.0                      # white space between two columns
COL_W = (WIDTH_MM - X_LEFT - 2.8 - 4 * COL_GAP) / 5
PITCH_X = COL_W + COL_GAP
TICK_ZONE = 7.4                    # tick labels of the vertical axis
PLOT_W = COL_W - TICK_ZONE
Y_HEAD = 5.3                       # common centre line of the panel letters and the family names (one or two lines)
Y_RULE = 11.4                      # coloured rule under a family name
Y_TILES = 14.6                     # top of the first row of tiles
PITCH_Y = 30.6
TITLE_BASE = 2.6                   # baseline of the flow id, sigma1 and N below the top of a tile
TITLE_H = 6.0                      # flow id, sigma1 and N above the plot area
PLOT_H = 13.0
STRIP_GAP, STRIP_H = 0.8, 2.3      # the plan under the plot area
AXIS_GAP = 0.6                     # time axis under the plan
N_ROWS = 7
H_FIG = Y_TILES + (N_ROWS - 1) * PITCH_Y + TITLE_H + PLOT_H + STRIP_GAP + STRIP_H + AXIS_GAP + 10.0

LOG_ABOVE = 15.0                   # logarithmic axis where the largest M/<M> exceeds this value
LOG_LIM = (1e-3, 1e2)
FILL_ALPHA = 0.30                  # shading under M/<M> in the family colour, linear tiles
FILL_ALPHA_LOG = 0.15              # lighter on the logarithmic tiles, where it reaches down to the floor of the axis
SEP_LW = 0.3                       # white separators of the plan strips (pt): thin, the narrowest windows stay visible
LIN_STEPS = (0.5, 1, 2, 3, 4, 5, 10, 20)


def two_decimals(v: float) -> str:
    """v with two decimals, rounded half up from the full value."""
    return str(Decimal(repr(float(v))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def linear_ticks(top: float):
    """Ticks from zero in the largest step that still gives two intervals below top."""
    step = max(s for s in LIN_STEPS if top // s >= 2)
    return np.arange(0.0, top + 1e-9, step)


def tile(fig, x0, y0, g, fam, last):
    """One flow: M(t)/<M> over [0, T], the plan under it, the id, sigma1 and N above it."""
    flow = g.flow.iloc[0]
    T, s1, n_plan = float(g["T"].iloc[0]), float(g.sigma1.iloc[0]), int(g.N_planned.iloc[0])
    single = bool(g.single_network.iloc[0])
    mon = g[g.layer == "M_over_Mmean"].sort_values("t")
    t, m = mon.t.to_numpy(float), mon.value.to_numpy(float)
    assert t[0] == 0.0 and abs(t[-1] - T) < 1e-9 and abs(m.mean() - 1.0) < 1e-8, flow

    xp = x0 + TICK_ZONE
    ax = axes_mm(fig, xp, y0 + TITLE_H, PLOT_W, PLOT_H)
    color = FAMILY_COLOR[fam]
    if m.max() > LOG_ABOVE:
        assert m.min() >= LOG_LIM[0] and m.max() <= LOG_LIM[1], flow
        ax.set_yscale("log")
        ax.set_ylim(*LOG_LIM)
        ax.fill_between(t, LOG_LIM[0], m, color=color, alpha=FILL_ALPHA_LOG, lw=0, zorder=1)
        ax.set_yticks([1e-2, 1e0, 1e2])
        ax.set_yticks([1e-3, 1e-1, 1e1], minor=True)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    else:
        top = 1.1 * float(m.max())
        ax.set_ylim(0, top)
        ax.fill_between(t, 0, m, color=color, alpha=FILL_ALPHA, lw=0, zorder=1)
        ax.set_yticks(linear_ticks(top))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.plot(t, m, color=GREYS[0], lw=LW_MIN, zorder=2, solid_joinstyle="round", solid_capstyle="round")
    ax.set_xlim(0, T)
    ax.set_xticks([0, T / 2, T])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.tick_params(axis="both", length=2.4, pad=2.2)
    ax.tick_params(axis="y", which="minor", length=1.5)
    ax.spines["bottom"].set_position(("outward", (STRIP_GAP + STRIP_H + AXIS_GAP) * PT_PER_MM))
    if last:
        ax.set_xlabel("Time $t$", labelpad=3.4)

    # the plan, between the plot area and the time axis
    tr = ax.get_xaxis_transform()
    ys, hs = -(STRIP_GAP + STRIP_H) / PLOT_H, STRIP_H / PLOT_H
    if single:
        row = g[g.layer == "single_network"]
        assert len(row) == 1 and n_plan == 1, flow
        window_strip(ax, [float(row.t.iloc[0]), float(row.t_end.iloc[0])], y=ys, h=hs, kind="single", transform=tr,
                     sep_lw=SEP_LW)
    else:
        win = g[g.layer == "WANO_window"].sort_values("k")
        cuts = np.r_[win.t.to_numpy(float), float(win.t_end.iloc[-1])]
        assert len(win) == n_plan and cuts[0] == 0.0 and abs(cuts[-1] - T) < 1e-9, flow
        assert np.allclose(win.t.to_numpy(float)[1:], win.t_end.to_numpy(float)[:-1], rtol=0, atol=1e-12), flow
        window_strip(ax, cuts, y=ys, h=hs, transform=tr, sep_lw=SEP_LW)

    text_mm(fig, x0, y0 + TITLE_BASE, flow_label(flow), fontsize=FS_TITLE, va="baseline")
    # the window count N belongs to a plan with windows: a single network (grey bar) carries sigma1 alone
    label = rf"$\sigma_1$ = {two_decimals(s1)}" + ("" if single else rf", $N$ = {n_plan}")
    text_mm(fig, xp + PLOT_W, y0 + TITLE_BASE, label, ha="right", va="baseline")
    return dict(flow=flow, sigma1=two_decimals(s1), N=None if single else n_plan, T=T,
                log=bool(m.max() > LOG_ABOVE))


def main():
    fig = new_figure(H_FIG)
    cv = canvas_mm(fig)
    printed = []
    for j, (letter, fam) in enumerate(PANELS):
        d = source(f"SuppFig2_{letter}")
        assert set(d.family) == {fam}
        x0 = X_LEFT + j * PITCH_X
        # letter and family name share one centre line, so a one-line name sits level with the two-line name of a
        text_mm(fig, x0, Y_HEAD, letter, fontsize=FS_LETTER, fontweight="bold", va="center")
        text_mm(fig, x0 + 5.6, Y_HEAD, HEADER.get(fam, FAMILY_NAME[fam]), fontsize=FS_TITLE, va="center",
                linespacing=1.15)
        mk = FAMILY_MARKER[fam]                   # the family marker starts the coloured rule
        cv.plot([x0 + 1.2], [Y_RULE], ls="none", marker=mk, ms=marker_size(mk, 5.4), mfc=FAMILY_COLOR[fam],
                mec="none", clip_on=False)
        cv.add_line(Line2D([x0 + 3.2, x0 + COL_W], [Y_RULE, Y_RULE], color=FAMILY_COLOR[fam], lw=1.4,
                           solid_capstyle="butt"))
        flows = list(dict.fromkeys(d.flow))
        assert flows == [f"{fam}{i + 1}" for i in range(len(flows))] and len(flows) <= N_ROWS
        for i, f in enumerate(flows):
            printed.append(tile(fig, x0, Y_TILES + i * PITCH_Y, d[d.flow == f], fam, last=i == len(flows) - 1))
    assert len(printed) == 29

    # shared label of the vertical axes, centred on the five rows that every column has
    y_mid = Y_TILES + 2 * PITCH_Y + TITLE_H + PLOT_H / 2
    text_mm(fig, 0.9, y_mid, r"Rate of change $M/\langle M\rangle$", rotation=90, va="center", ha="left",
            fontsize=FS_LABEL)

    # key of the plan strips, in the free space under column a
    kx, ky = X_LEFT, Y_TILES + 5 * PITCH_Y + TITLE_H + 4.0
    window_strip(cv, kx + np.array([0.0, 2.0, 3.1, 5.0, 5.9, 7.4]), y=ky, h=STRIP_H, sep_lw=SEP_LW)
    cv.text(kx + 9.0, ky + STRIP_H / 2, "Planned windows", fontsize=FS_TEXT, va="center", ha="left")
    window_strip(cv, [kx, kx + 7.4], y=ky + 5.6, h=STRIP_H, kind="single", sep_lw=SEP_LW)
    cv.text(kx + 9.0, ky + 5.6 + STRIP_H / 2, "Single network", fontsize=FS_TEXT, va="center", ha="left")

    save(fig, "si/SuppFig2")
    for p in printed:
        plan = "single network" if p["N"] is None else f"N = {p['N']:2d}"
        print(f"{p['flow']:3s} sigma1 = {p['sigma1']}  {plan:14s}  T = {p['T']:g}"
              + ("  logarithmic axis" if p["log"] else ""))


if __name__ == "__main__":
    main()
