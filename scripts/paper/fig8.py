"""Fig. 8 - The plan carries over to direct numerical simulations (drawn from source_data/Fig8_{a,b,c,d}).

Rows of a and b and strips of c: one DNS flow per sigma1 band, by ascending sigma1: DNS4 (torque-and-heat pulse,
sigma1 0.17, where WANO trains a single network over [0, T] and the split chain is the comparison), DNS1 (oscillating
heat source, 0.92) and DNS3 (decaying vortices, 1.72).
  a  temperature theta at one instant (t = T/2 in DNS4, the centre of its pulse; t = T/4 in DNS1 and DNS3; printed
     below the reference tile) and Re = 400 (the middle test Re): DNS reference with the 32 training sensors (key on
     the heading line), the split chain and the single network at equal GPU time (seed-0 weights), colour limits
     shared within a row. The number below each predicted tile is its relative error of theta at this instant, Re and
     seed, in percent.
  b  the plan read from the sensors: M / <M> on the planner grid with a dashed line at 1, and the split chain's windows
     (bars in two alternating shades, every other window shaded in the plot), with sigma1 and N. Below the bars of
     DNS4: WANO trains a single network there.
  c  relative test error (percent) against time, geometric mean over the 15 test pairs (5 test Re x 3 field groups),
     split chain and single network at equal GPU time, seed 0, the split chain's windows as a strip above each plot.
     The dotted vertical line of each strip marks the instant of a.
  d  the 15 DNS flows by sigma1 band (rows by ascending sigma1 within a band, the band's decision in its heading):
     error ratio r of the split chain to the single network at equal GPU time, three-seed geometric mean over all test
     pairs (black hexagons, value in the column r), the three seeds (black ticks on the line of their range) and the
     three-seed ratio of each field group (grey open markers); per band, the pooled ratio with the 95% interval of
     the two-level bootstrap (capped line). Values left of the line r = 1: splitting helps.
The DNS flows are two-dimensional, so their ids are printed in the regular weight (bold marks a 3D flow).
The source data hold the errors as fractions. Panels a and c print or plot 100 times these values.

    python scripts/paper/fig8.py        # Fig8.pdf and Fig8.png (and Fig8.tiff) in the figure folder (wano_style.py)
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math  # noqa: E402
import sys  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wano_style import (BAND_LABEL, BAND_ONE_NET, BAND_SPLIT, CMAP_TEMPERATURE, DNS_IDS, DNS_MARKER,  # noqa: E402
                        FS_LABEL, FS_TEXT, FS_TITLE, GREYS, INK, LW, LW_MIN, MUTED, REFERENCE, SINGLE_DARK, WANO,
                        WANO_DARK, WANO_PALE, axes_mm, flow_label, mm_to_fig, new_figure, panel_letter, save, signed,
                        source, text_mm, window_strip)

import matplotlib as mpl  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

FLOWS = ("DNS4", "DNS1", "DNS3")                    # rows of a-c: one flow per sigma1 band
ROW_TEXT = {"DNS4": "Torque-and-heat pulse", "DNS1": "Oscillating heat source", "DNS3": "Decaying vortices"}
METHODS = {"split": "split chain", "single": "single network at equal GPU time"}    # start of the method column
GROUPS = ("velocity", "p", "th")
FIELD_MARK = {"velocity": "o", "p": "s", "th": "^"}  # open grey markers of the field groups in d
FIELD_SYMBOL = {"velocity": r"$\mathbf{u}$", "p": r"$p$", "th": r"$\theta$"}
BANDS = ("<0.8", "0.8-1.2", ">=1.2")
BAND_SHADE = {"<0.8": BAND_ONE_NET, "0.8-1.2": "#FFFFFF", ">=1.2": BAND_SPLIT}
BAND_DECISION = {"<0.8": "WANO trains a single network", "0.8-1.2": "WANO splits", ">=1.2": "WANO splits"}
GUIDE_GREY = GREYS[3]                               # the lines at M / <M> = 1 (b) and at r = 1 (d)
FRAME_GREY = "#9AA0A8"
FIELD_GREY = GREYS[2]                               # markers of the field groups in panel d
RULE_GREY = GREYS[5]
PCT = 100.0                                         # a and c in percent (source data: fractions)

# ---------------------------------------------------------------------------------------------------------------
# layout, mm from the top left corner
# ---------------------------------------------------------------------------------------------------------------
S, GAP, ROW_GAP = 30.5, 1.2, 7.0                    # tiles of a; the row gap holds the error of each predicted tile
X_A = [10.5 + k * (S + GAP) for k in range(3)]
Y_TILE0 = 10.6                                      # below the heading line of a and the column headings
CB_W = 1.6
X_CB = X_A[2] + S + 1.2
BX, BW = 131.0, 45.0                                # b: M / <M> axes, one per row of a
BAR_H, BAR_GAP = 2.8, 1.0                           # window bars under each M axes
M_H = S - BAR_H - BAR_GAP
X_LETTER_B = 119.5
M_YLIM = {"DNS4": (18.0, [0, 5, 10, 15]), "DNS1": (3.8, [0, 1, 2, 3]), "DNS3": (2.6, [0, 1, 2])}

Y_LOW = Y_TILE0 + 3 * S + 2 * ROW_GAP + 13.4        # top of the lower block (panel letters c and d)
CX, CW, C_H, C_PITCH = 13.5, 55.0, 19.0, 25.5       # c: three strips
Y_C0 = Y_LOW + 8.5
C_YLIM = {"DNS4": (20, [0, 10, 20]), "DNS1": (35, [0, 10, 20, 30]), "DNS3": (60, [0, 20, 40, 60])}   # percent

X_LETTER_D = 82.0                                   # d: a table of the 15 flows by band
X_ID = 96.5                                        # right edge of the flow ids
X_S1 = 105.5                                        # right edge of the sigma1 column
DX0, DX1 = 108.0, 146.0                             # plot area of the ratios (log axis)
X_VAL = 148.0                                       # left edge of the value column r
X_SHADE0, X_SHADE1 = 84.0, 179.5                    # band shading
R_LIM = (0.32, 3.0)
ROW = 3.8                                          # mm per row of d
Y_D0 = Y_LOW + 5.6                                  # top of the axes of d (the cue row and the column headings)
BAND_GAP = 0.3                                     # rows between two bands


def tile_top(r: int) -> float:
    return Y_TILE0 + r * (S + ROW_GAP)


def strip_top(i: int) -> float:
    return Y_C0 + i * C_PITCH


def heading(fig, x, y, s):
    """A short heading on the baseline of the panel letter whose top left corner is at (x, y)."""
    return text_mm(fig, x + 5.0, y + 2.85, s, fontsize=FS_TITLE, va="baseline")


def nice_tick(v: float) -> float:
    """The largest of 1, 2, 2.5, 4, 5 x 10^k that does not exceed v."""
    e = 10.0 ** math.floor(math.log10(v))
    return max(m * e for m in (1, 2, 2.5, 4, 5) if m * e <= v * (1 + 1e-12))


def instant_text(t_over_T: float) -> str:
    q = Fraction(t_over_T).limit_denominator(16)
    assert abs(float(q) - t_over_T) < 1e-12
    return r"$t$ = $T$" if q == 1 else rf"$t$ = {q.numerator if q.numerator != 1 else ''}$T$/{q.denominator}"


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def load():
    """The plotted data of every panel, from source_data/Fig8_{a,b,c,d}."""
    a, b, c, d = (source(f"Fig8_{p}") for p in "abcd")
    assert tuple(a.flow.drop_duplicates()) == FLOWS and tuple(b.flow.drop_duplicates()) == FLOWS
    out = {}
    for flow in FLOWS:
        ga, gb, gc = (x[x.flow == flow] for x in (a, b, c))
        assert (ga.family == "DNS").all()
        meta = lambda g, layer: g[g.layer == layer].value.iloc[0]  # noqa: E731
        n = int(meta(ga, "grid"))
        fa = ga[ga.layer == "field"].sort_values(["i", "j"])
        assert len(fa) == n * n
        grid = {k: fa[k].to_numpy(float).reshape(n, n) for k in ("theta_reference", "theta_split_chain",
                                                                    "theta_single")}
        sens = ga[ga.layer == "sensor"].sort_values("i")
        w = gb[gb.layer == "split_chain_window"].sort_values("k")
        m = gb[gb.layer == "M_over_Mmean"].sort_values("t")
        z = dict(n=n, L=meta(ga, "box_length"), grid=grid, sx=sens.x.to_numpy(), sy=sens.y.to_numpy(),
                 Re=meta(ga, "Re"), t_a=meta(ga, "t_over_T"), err_a_split=meta(ga, "rel_error_theta_split_chain"),
                 err_a_single=meta(ga, "rel_error_theta_single"),
                 T=meta(gb, "T"), sigma1=meta(gb, "sigma1"), N=int(meta(gb, "N_windows")),
                 one_network=int(meta(gb, "wano_as_deployed")) == 1, band=gb[gb.layer == "band"].note.iloc[0],
                 edges=np.r_[w.t_start.to_numpy(), w.t_end.to_numpy()[-1]], tT=m.t_over_T.to_numpy(),
                 M=m.value.to_numpy())
        assert len(sens) == 32 and len(w) == z["N"] and abs(z["edges"][-1] / z["T"] - 1) < 1e-12
        assert abs(z["Re"] - 400.0) < 1e-9 and z["one_network"] == (z["sigma1"] < 0.8)
        mark = gc[gc.layer == "instant_of_panel_a"].t_over_T.to_numpy(float)   # the instant of a, marked in c
        assert len(mark) == 1 and abs(mark[0] - z["t_a"]) < 1e-12
        for key, start in METHODS.items():
            g = gc[(gc.layer == "gm_rel_error_15pairs") & gc.method.str.startswith(start)].sort_values("t")
            assert len(g) == 201
            z[f"curve_{key}"] = (g.t_over_T.to_numpy(), g.value.to_numpy())
        z["cuts"] = gc[gc.layer == "split_chain_cut"].sort_values("t").t_over_T.to_numpy()
        assert np.allclose(z["cuts"], z["edges"] / z["T"], rtol=0, atol=1e-12)     # b and c show the same windows
        out[flow] = z
    # panel d: every flow, by band and by ascending sigma1
    flows_d = {}
    fl = d[d.flow != "pooled"]
    assert sorted(fl.flow.unique()) == sorted(DNS_IDS)
    for flow, g in fl.groupby("flow", sort=False):
        three = g[g.statistic == "three-seed geometric mean"].set_index("group").r_split_over_single
        one = g[(g.statistic == "one seed") & (g.group == "all field groups")].sort_values("seed_index")
        r_seeds = one.r_split_over_single.to_numpy()
        assert len(r_seeds) == 3 and abs(np.exp(np.log(r_seeds).mean()) / three["all field groups"] - 1) < 1e-12
        flows_d[flow] = dict(sigma1=float(g.sigma1.iloc[0]), band=g.band.iloc[0], r=float(three["all field groups"]),
                             r_seeds=r_seeds, fields={k: float(three[k]) for k in GROUPS if k in three.index})
    pooled = {}
    for bd in BANDS:
        gp = d[(d.flow == "pooled") & (d.band == bd) & (d.statistic == "three-seed pooled ratio")].iloc[0]
        pooled[bd] = dict(r=float(gp.r_split_over_single), lo=float(gp.ci_low), hi=float(gp.ci_high),
                          n=int(gp.n_flows))
        members = [f for f, v in flows_d.items() if v["band"] == bd]
        assert len(members) == pooled[bd]["n"]
    return dict(flow=out, d=flows_d, pooled=pooled)


# ---------------------------------------------------------------------------------------------------------------
# panel a: temperature tiles
# ---------------------------------------------------------------------------------------------------------------
def draw_field(ax, arr, L, n, norm):
    """arr[i, j] at (x_i, y_j) = (i L / n, j L / n), pixel centres on the grid points of the periodic box."""
    dx = L / n
    ext = (-0.5 * dx, L - 0.5 * dx, -0.5 * dx, L - 0.5 * dx)
    im = ax.imshow(arr.T, origin="lower", extent=ext, cmap=CMAP_TEMPERATURE, norm=norm, interpolation="antialiased")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(LW_MIN)
        sp.set_color(FRAME_GREY)
    return im


def row_colorbar(fig, im, x, y, ticks):
    cax = axes_mm(fig, x, y, CB_W, S)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(LW_MIN)
    cb.set_ticks(ticks)
    cb.set_ticklabels([signed(t) for t in ticks])
    cb.ax.tick_params(length=2.2, width=LW_MIN, pad=1.5)
    cb.ax.minorticks_off()
    if cb.solids is not None:
        cb.solids.set_rasterized(True)
    return cb


def panel_a(fig, chk):
    panel_letter(fig, "a", 0.8, 0.4)
    heading(fig, 0.8, 0.4, r"Temperature at $\mathrm{Re}$ = 400, seed 0")
    cols = [(X_A[0], "DNS reference", INK), (X_A[1], "Split chain", WANO_DARK), (X_A[2], "Single network", SINGLE_DARK)]
    for x0, s_, col in cols:
        text_mm(fig, x0 + S / 2, Y_TILE0 - 1.2, s_, ha="center", va="bottom", color=col, fontsize=FS_LABEL)
    for r, flow in enumerate(FLOWS):
        z = chk["flow"][flow]
        L, n, gr = z["L"], z["n"], z["grid"]
        ref, spl, sng = gr["theta_reference"], gr["theta_split_chain"], gr["theta_single"]
        vth = float(max(np.abs(ref).max(), np.abs(spl).max(), np.abs(sng).max()))
        norm = Normalize(-vth, vth)
        y0 = tile_top(r)
        im = None
        for x0, arr in zip(X_A, (ref, spl, sng)):
            ax = axes_mm(fig, x0, y0, S, S)
            im = draw_field(ax, arr, L, n, norm)
            if x0 == X_A[0]:                         # the 32 training sensors, wrapped into the drawn periodic box
                dx = L / n
                sx = np.mod(z["sx"] + 0.5 * dx, L) - 0.5 * dx
                sy = np.mod(z["sy"] + 0.5 * dx, L) - 0.5 * dx
                ax.plot(sx, sy, ls="none", marker="o", ms=3.0, mfc=REFERENCE, mec="white", mew=LW_MIN, zorder=3,
                        clip_on=False)
                text_mm(fig, x0 + S / 2, y0 + S + 0.9, instant_text(z["t_a"]), ha="center", va="top", color=INK)
            else:                                    # the error of the predicted tile at this instant, in the gap below
                v, col = (z["err_a_split"], WANO_DARK) if x0 == X_A[1] else (z["err_a_single"], SINGLE_DARK)
                text_mm(fig, x0 + S / 2, y0 + S + 0.9, f"Relative error {PCT * v:.1f}%", ha="center", va="top",
                        color=col)
        a_th = nice_tick(0.92 * vth)                 # end ticks inside the bar
        row_colorbar(fig, im, X_CB, y0, [-a_th, 0.0, a_th])
        text_mm(fig, X_CB + CB_W / 2, y0 - 1.2, r"$\theta$", ha="center", va="bottom", fontsize=FS_LABEL)
        ym = y0 + S / 2                              # row label, rotated: flow name and what the flow is
        text_mm(fig, 2.7, ym, flow_label(flow), rotation=90, ha="center", va="center", fontsize=FS_LABEL)
        text_mm(fig, 6.7, ym, ROW_TEXT[flow], rotation=90, ha="center", va="center")
    # key of the dots, once, at the right end of the heading line of a
    dot = Line2D([], [], ls="none", marker="o", ms=3.0, mfc=REFERENCE, mec="white", mew=LW_MIN,
                 label="Training sensors")
    fig.legend(handles=[dot], loc="lower right", bbox_to_anchor=mm_to_fig(fig, X_A[2] + S, 0.4 + 3.35),
               borderaxespad=0.0, borderpad=0.0, handlelength=0.9, handletextpad=0.3, labelcolor=INK)


# ---------------------------------------------------------------------------------------------------------------
# panel b: the plan read from the sensors
# ---------------------------------------------------------------------------------------------------------------
def time_axis(ax, labels: bool):
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    if labels:
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel(r"Time $t/T$", labelpad=2.5)
    else:
        ax.tick_params(axis="x", labelbottom=False)


def panel_b(fig, chk):
    panel_letter(fig, "b", X_LETTER_B, 0.4)
    heading(fig, X_LETTER_B, 0.4, "The plan from the sensors")
    for r, flow in enumerate(FLOWS):
        z = chk["flow"][flow]
        e = z["edges"] / z["T"]
        y0 = tile_top(r)
        y_max, ticks = M_YLIM[flow]
        axm = axes_mm(fig, BX, y0, BW, M_H)
        for k, (s0, e0) in enumerate(zip(e[:-1], e[1:])):
            if k % 2 == 0:
                axm.axvspan(s0, e0, color=WANO_PALE, lw=0, zorder=0)
        axm.axhline(1.0, color=GUIDE_GREY, lw=0.7, ls=(0, (2.5, 2)), zorder=1)
        axm.plot(z["tT"], z["M"], color=REFERENCE, lw=LW, zorder=3, solid_joinstyle="round")
        assert z["M"].max() < 0.86 * y_max
        axm.set_xlim(0, 1)
        axm.set_ylim(0, y_max)
        axm.yaxis.set_major_locator(FixedLocator(ticks))
        axm.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        axm.tick_params(axis="x", bottom=False, labelbottom=False)
        axm.spines["bottom"].set_visible(False)
        axm.text(0.985, 0.955, rf"$\sigma_1$ = {z['sigma1']:.2f},  $N$ = {z['N']}", transform=axm.transAxes,
                 ha="right", va="top", fontsize=FS_TEXT)
        axb = axes_mm(fig, BX, y0 + M_H + BAR_GAP, BW, BAR_H)
        for sp in axb.spines.values():
            sp.set_visible(False)
        axb.set_yticks([])
        axb.set_xlim(0, 1)
        axb.set_ylim(0, 1)
        window_strip(axb, e, y=0.0, h=1.0, sep_lw=LW_MIN)
        if r == len(FLOWS) - 1:
            axb.tick_params(axis="x", length=3.2, width=LW_MIN, pad=2.0)
            time_axis(axb, True)
        else:
            axb.tick_params(axis="x", bottom=False, labelbottom=False)
        if z["one_network"]:                         # below the bars: what WANO trains in this band (sigma1 < 0.8)
            text_mm(fig, BX + BW + 2.0, y0 + S + 0.9, "WANO trains a single network", ha="right", va="top", color=MUTED)
    text_mm(fig, BX - 9.2, tile_top(1) + M_H / 2, r"Rate of change $M/\langle M\rangle$", rotation=90, ha="center",
            va="center", fontsize=FS_LABEL)


# ---------------------------------------------------------------------------------------------------------------
# panel c: the error against time
# ---------------------------------------------------------------------------------------------------------------
def panel_c(fig, chk):
    panel_letter(fig, "c", 0.8, Y_LOW)
    heading(fig, 0.8, Y_LOW, "Seed 0")
    for i, flow in enumerate(FLOWS):
        z = chk["flow"][flow]
        ax = axes_mm(fig, CX, strip_top(i), CW, C_H)
        window_strip(ax, z["cuts"], y=1.05, h=0.105, transform=ax.get_xaxis_transform(), sep_lw=LW_MIN)
        hi, ticks = C_YLIM[flow]
        for key, col, lw, zo in (("single", SINGLE_DARK, 1.1, 3), ("split", WANO, 1.2, 4)):
            t1, v = z[f"curve_{key}"]
            assert v.max() * PCT <= hi               # no curve leaves its strip
            ax.plot(t1, PCT * v, color=col, lw=lw, zorder=zo, solid_joinstyle="round")
        ax.axvline(z["t_a"], color=INK, lw=LW_MIN, ls=(0, (1.0, 2.2)), zorder=2)    # the instant of panel a
        ax.set_xlim(0, 1)
        ax.set_ylim(0, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        time_axis(ax, i == len(FLOWS) - 1)
        text_mm(fig, CX + CW + 2.0, strip_top(i) + C_H / 2, flow_label(flow), ha="left", va="center")
    text_mm(fig, CX - 9.3, strip_top(1) + C_H / 2, "Relative error (%)", rotation=90, ha="center", va="center",
            fontsize=FS_LABEL)
    handles = [Line2D([], [], color=WANO, lw=1.2, label="Split chain"),
               Line2D([], [], color=SINGLE_DARK, lw=1.1, label="Single network")]
    # key on the letter line after the heading, its text on the baseline of the heading
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=mm_to_fig(fig, 20.0, Y_LOW + 0.9), ncol=2,
               borderaxespad=0.0, borderpad=0.0, handlelength=1.4, handletextpad=0.5, columnspacing=1.0)


# ---------------------------------------------------------------------------------------------------------------
# panel d: the error ratios of the 15 flows by band
# ---------------------------------------------------------------------------------------------------------------
def d_rows(chk):
    """The rows of d from the top: ("cue",), ("band", b), ("flow", id), ("pooled", b); row positions in row units."""
    rows, y = [("cue", None, 0.0)], 1.0              # first row: the column headings sigma1 and r
    for k, bd in enumerate(BANDS):
        if k:
            y += BAND_GAP
        rows.append(("band", bd, y))
        y += 1.0
        members = sorted((f for f, v in chk["d"].items() if v["band"] == bd), key=lambda f: chk["d"][f]["sigma1"])
        for f in members:
            rows.append(("flow", f, y))
            y += 1.0
        rows.append(("pooled", bd, y))
        y += 1.0
    return rows, y


def panel_d(fig, chk):
    panel_letter(fig, "d", X_LETTER_D, Y_LOW)
    heading(fig, X_LETTER_D, Y_LOW, "Three seeds")
    rows, n_rows = d_rows(chk)
    y_lo, y_hi = -0.5, n_rows - 0.5
    D_H = (y_hi - y_lo) * ROW
    ax = axes_mm(fig, DX0, Y_D0, DX1 - DX0, D_H)
    ax.set_facecolor("none")                         # the band shading lies behind the axes
    ax.set_xscale("log")
    ax.set_xlim(*R_LIM)
    ax.set_ylim(y_hi, y_lo)                          # first row on top
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    y_mm = lambda y: Y_D0 + (y - y_lo) * ROW         # noqa: E731  (mm from the top of the figure)
    # band shading behind the whole table, and the line r = 1 through the rows of each band (not its heading)
    shade = fig.add_axes([0, 0, 1, 1], zorder=-1)
    shade.set_axis_off()
    shade.set_xlim(0, fig.get_size_inches()[0] * 25.4)
    shade.set_ylim(fig.get_size_inches()[1] * 25.4, 0)
    for bd in BANDS:
        ys = [y for kind, key, y in rows if key == bd or (kind == "flow" and chk["d"][key]["band"] == bd)]
        top, bot = y_mm(min(ys) - 0.5), y_mm(max(ys) + 0.5)
        if BAND_SHADE[bd] != "#FFFFFF":
            shade.add_patch(Rectangle((X_SHADE0, top), X_SHADE1 - X_SHADE0, bot - top, color=BAND_SHADE[bd], lw=0))
        first = min(y for kind, key, y in rows if kind == "flow" and chk["d"][key]["band"] == bd)
        ax.plot([1.0, 1.0], [first - 0.5, max(ys) + 0.5], color=GUIDE_GREY, lw=0.8, zorder=1, solid_capstyle="butt")
    x_one = DX0 + (DX1 - DX0) * math.log(1.0 / R_LIM[0]) / math.log(R_LIM[1] / R_LIM[0])
    for kind, key, y in rows:
        ym = y_mm(y)
        if kind == "cue":                            # the column headings
            text_mm(fig, X_S1, ym, r"$\sigma_1$", ha="right", va="center")
            text_mm(fig, X_VAL, ym, r"$r$", ha="left", va="center")
        elif kind == "band":
            p = chk["pooled"][key]
            text_mm(fig, X_SHADE0 + 1.2, ym, f"{BAND_LABEL[key]} ({p['n']} flows): {BAND_DECISION[key]}",
                    ha="left", va="center", fontsize=FS_TEXT)
        elif kind == "flow":
            v = chk["d"][key]
            rs, r = v["r_seeds"], v["r"]
            assert R_LIM[0] < min(min(rs), *v["fields"].values()) and max(max(rs), *v["fields"].values()) < R_LIM[1]
            for g, rg in v["fields"].items():        # three-seed ratio of each field group
                ax.plot([rg], [y], ls="none", marker=FIELD_MARK[g], ms=3.4 if g != "th" else 3.8, mfc="white",
                        mec=FIELD_GREY, mew=LW_MIN, zorder=2)
            ax.plot([rs.min(), rs.max()], [y, y], color=INK, lw=LW_MIN, zorder=3, solid_capstyle="butt")
            ax.plot(rs, [y] * 3, ls="none", marker="|", ms=3.6, mew=LW, color=INK, zorder=3)
            ax.plot([r], [y], ls="none", zorder=4, **{**DNS_MARKER, "ms": 5.6})
            text_mm(fig, X_ID, ym, flow_label(key), ha="right", va="center")
            text_mm(fig, X_S1, ym, f"{v['sigma1']:.2f}", ha="right", va="center")
            text_mm(fig, X_VAL, ym, f"{r:.2f}", ha="left", va="center")
        else:                                        # pooled ratio of the band with its 95% interval
            p = chk["pooled"][key]
            ax.errorbar([p["r"]], [y], xerr=[[p["r"] - p["lo"]], [p["hi"] - p["r"]]], fmt="none", ecolor=INK,
                        elinewidth=LW, capsize=2.2, capthick=LW, zorder=3)
            ax.plot([p["r"]], [y], ls="none", zorder=4, **{**DNS_MARKER, "ms": 6.6})
            text_mm(fig, X_S1, ym, "Pooled", ha="right", va="center")
            text_mm(fig, X_VAL, ym, f"{p['r']:.2f} [{p['lo']:.2f}, {p['hi']:.2f}]", ha="left", va="center")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1.0, 2.0]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([0.4, 0.6, 0.7, 0.8, 0.9, 1.5, 3.0]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    # the axis label, flanked by the side of r = 1 on which splitting helps or hurts
    y_lab = Y_D0 + D_H + 5.9
    text_mm(fig, x_one, y_lab, r"Error ratio $r$", ha="center", va="top", fontsize=FS_LABEL)
    text_mm(fig, x_one - 11.8, y_lab + 0.25, r"$\leftarrow$ Splitting helps", ha="right", va="top", color=MUTED)
    text_mm(fig, x_one + 11.8, y_lab + 0.25, r"Splitting hurts $\rightarrow$", ha="left", va="top", color=MUTED)
    # key of the markers, on the heading line
    hexagon = Line2D([], [], ls="none", **{**DNS_MARKER, "ms": 5.6})
    seeds = Line2D([], [], ls="none", marker="|", ms=3.6, mew=LW, color=INK)
    fields = [Line2D([], [], ls="none", marker=FIELD_MARK[g], ms=3.4 if g != "th" else 3.8, mfc="white",
                     mec=FIELD_GREY, mew=LW_MIN) for g in GROUPS]
    fig.legend(handles=[hexagon, seeds, *fields], labels=["All", "Seeds", *[FIELD_SYMBOL[g] for g in GROUPS]],
               loc="lower right", bbox_to_anchor=mm_to_fig(fig, X_SHADE1 - 1.0, Y_LOW + 3.35), ncol=5,
               borderaxespad=0.0, borderpad=0.0, handlelength=0.9, handletextpad=0.35, columnspacing=1.0,
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
    return y_mm(y_hi)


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
    chk = load()
    rows, n_rows = d_rows(chk)
    d_bottom = Y_D0 + n_rows * ROW
    fig = new_figure(max(strip_top(2) + C_H, d_bottom) + 11.0)
    panel_a(fig, chk)
    panel_b(fig, chk)
    panel_c(fig, chk)
    panel_d(fig, chk)
    for issue in layout_issues(fig):
        print("LAYOUT:", issue)
    save(fig, "Fig8")


if __name__ == "__main__":
    main()
