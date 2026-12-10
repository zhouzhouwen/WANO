"""Fig. 7 - Equal-load cuts prevent hand-off failures (drawn from source_data/Fig7_{a,b,c,d}.csv).

Panels
  a  Flow I5: rate of change M of the training sensors over its time mean against time, the eight forcing pulses
     (orange triangles, the last one shaded over +-2 standard deviations), and under the time axis the windows of
     WANO and of equal windows (N = 10 for both) with the stretch that each window trains past its cut (thin bars).
     The ninth equal window is outlined: it stops training inside the last pulse (labelled with the time).
  b  Flow I5, seed 0, both chains at learning rate 1e-3: final PDE loss of every window, drawn over the interval the
     window owns. The losses of the ninth and of the last equal window are printed.
  c  Flows I5 and I6, both chains at learning rate 2e-3: error of equal windows over that of WANO against time at
     three training seeds (solid, dashed and dotted lines), under strips of both chains' windows and the pulses as
     orange ticks (in I6 they switch the amplitudes). Outlined: the ninth equal window of I5 and the second of I6.
  d  Histogram of the window load over the mean load of its flow, for the windows of the flows that WANO splits,
     under WANO's equal-load cuts and under equal windows, with the shares within 10% of the mean.

The column k of the source data is the window index of Methods (window k owns [t_k, t_{k+1}], k = 0 to N - 1), so
the ninth window is k = 8.

    python scripts/paper/fig7.py        # Fig7.pdf and Fig7.png in the figure folder (wano_style.py)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wano_style import (EQUAL, EVENT_ORANGE, FS_TEXT, FS_TITLE, GREYS, INK, LW_MAX, LW_MIN, REFERENCE,  # noqa: E402
                        WANO, WANO_DARK, WANO_LIGHT, axes_mm, flow_label, mm_to_fig, new_figure, panel_letter,
                        save, source, text_mm, window_strip)

from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.path import Path as MarkerPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

FIG_H = 189.0
X0, X1 = 26.0, 177.0                       # left and right edge (mm) of the time axes of a and b
XW = X1 - X0
GRID_GREY = "#C4C8CE"
PULSE_TINT = "#F6DCC7"                     # light tint of EVENT_ORANGE: +-2 standard deviations of the last pulse
BAND_TINT = "#ECEEF1"                      # the band within 10% of the mean load in d
EQUAL_SHADES = (GREYS[2], GREYS[4])        # the two greys of the equal windows (window_strip)
WANO_SHADES = (WANO, WANO_LIGHT)
SEED_STYLE = (dict(ls="-", lw=1.0), dict(ls=(0, (3.4, 1.6)), lw=1.0), dict(ls=(0, (1.0, 1.3)), lw=1.2))
S_WANO, S_EQUAL = "WANO", "equal windows"  # the scheme column of the source data
PULSE = MarkerPath([(-0.27, 0.5), (0.27, 0.5), (0.0, -0.5), (-0.27, 0.5)])   # a narrow downward triangle: the
                                           # pulses of a (on the short time axes of c they are ticks, pulse_ticks)

Y_A = 0.0                                  # top (mm) of panel a
A_AX, A_H = 9.5, 25.0                      # top and height of the axes of a
A_STRIP = 47.0                             # top of the window strips of a
A_KEY_X = 28.0                             # the key "Forcing pulse" on the title line of a (mm)
Y_B = 67.0
B_AX, B_H = 73.5, 29.0
Y_C = 117.0                                # top of panels c and d
C_STRIP, C_STRIP_H = 124.0, 9.6            # window strips of c
C_AX, C_H = 135.5, 41.0
MM_PER_T = 0.84                            # both time axes of c on one scale
C_GAP = 5.5
D_X0, D_AX = 131.0, 124.0                  # left edge and top of the axes of d (they end with those of c)
BAR_H, OV_GAP, OV_H = 3.4, 0.55, 0.9       # window bars of a and their overlap bars (mm)


# ----------------------------------------------------------------------------------------------------------------
# data and the printed numbers
# ----------------------------------------------------------------------------------------------------------------
def load():
    return {p: source(f"Fig7_{p}") for p in "abcd"}


def power_of_ten(v: float, digits: int = 2) -> str:
    """v as m x 10^e with `digits` significant figures, in Arial (3.5 x 10^4)."""
    e = int(math.floor(math.log10(abs(v))))
    m = round(v / 10 ** e, digits - 1)
    return rf"{m:g} × $\mathdefault{{10^{{{e}}}}}$"


def sig(v: float, n: int = 3) -> str:
    """v to n significant figures (10.9, 1.63)."""
    dec = n - 1 - int(math.floor(math.log10(abs(v))))
    return f"{round(v, dec):.{max(dec, 0)}f}"


def plain(v, _pos=None) -> str:
    """Tick text of a logarithmic axis over few decades: 1, 10, 100."""
    return f"{v:g}"


def decade(v, _pos=None) -> str:
    """Tick text of a logarithmic axis over many decades: powers of ten, in Arial."""
    return rf"$\mathdefault{{10^{{{int(round(math.log10(v)))}}}}}$"


def numbers(d) -> dict:
    """Every number printed on the figure, and the values that fix its geometry, from the source data."""
    a, b, c, dd = (d[k] for k in "abcd")
    fa = a[a.layer.str.startswith("flow_")].set_index("layer").value
    N = int(fa["flow_N"])
    fl = b[b.layer == "final_pde_loss"]
    eq = fl[fl.scheme == S_EQUAL].set_index("k").final_pde_loss
    k_hit = int(a[a.layer == "highlight_equal_window_owned"].k.item())
    assert sorted(eq.index) == list(range(N)) and k_hit == N - 2
    sh = dd[dd.layer == "share_within_10pct"].set_index("scheme").value
    w = dd[dd.layer == "window_load_over_mean_load"]
    t_stop = float(a[a.layer == "highlight_equal_window_overrun"].t_end.item())
    out = dict(T=float(fa["flow_T"]), N=N, k_hit=k_hit, loss_hit=float(eq[k_hit]), loss_last=float(eq[N - 1]),
               t_stop=t_stop,
               share_wano=float(sh[S_WANO]), share_equal=float(sh[S_EQUAL]),
               n_windows=int((w.scheme == S_WANO).sum()), n_flows=int(w.flow.nunique()))
    assert out["n_windows"] == int(dd[dd.layer == "n_windows"].value.item())
    assert out["n_flows"] == int(dd[dd.layer == "n_flows"].value.item())
    for flow in ("I5", "I6"):
        fm = c[(c.flow == flow) & c.layer.str.startswith("flow_")].set_index("layer").value
        out[f"{flow}_T"] = float(fm["flow_T"])
    return out


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def strip_axes(fig, x, y, w, h, T):
    """A bare axes for window strips: x is time (0 to T), y is mm downward from its top."""
    ax = axes_mm(fig, x, y, w, h)
    ax.set_axis_off()
    ax.set_xlim(0, T)
    ax.set_ylim(h, 0)
    return ax


def title(fig, y, s, x=6.0):
    """A panel title on the baseline of its letter."""
    text_mm(fig, x, y + 2.85, s, fontsize=FS_TITLE, va="baseline")


def outline(ax, t0, t1, y, h, lw=LW_MAX, inner=False):
    """The outline of a window bar, as window_strip(highlight=) draws it in the other figures. With inner, a white
    hairline just inside keeps it clear of a bar of the darker shade (x is time, y is mm on a strip_axes)."""
    ax.add_patch(Rectangle((t0, y), t1 - t0, h, fc="none", ec=INK, lw=lw, zorder=6, clip_on=False,
                           joinstyle="miter"))
    if not inner:
        return
    fig = ax.figure
    per_t = ax.get_position().width * fig.get_figwidth() * 25.4 / abs(np.diff(ax.get_xlim())[0])   # mm per time
    g = 0.5 * lw * 25.4 / 72 + 0.09                              # mm from the bar edge to the middle of the hairline
    ax.add_patch(Rectangle((t0 + g / per_t, y + g), t1 - t0 - 2 * g / per_t, h - 2 * g, fc="none", ec="white",
                           lw=0.5, zorder=6.1, clip_on=False, joinstyle="miter"))


def pulse_marks(ax, times, y, size, transform=None, **kw):
    """The pulses as narrow orange triangles at height y."""
    times = np.asarray(times, float)
    return ax.plot(times, np.full(times.shape, y), ls="none", marker=PULSE, ms=size, mfc=EVENT_ORANGE, mec="white",
                   mew=0.4, clip_on=False, zorder=8, transform=transform if transform is not None else ax.transData,
                   **kw)


def pulse_ticks(ax, times, y0, y1):
    """The pulses as thin orange ticks from y0 to y1: events 0.6 mm apart stay apart."""
    for t in np.asarray(times, float):
        ax.plot([t, t], [y0, y1], color=EVENT_ORANGE, lw=0.8, solid_capstyle="butt", clip_on=False, zorder=8)


def time_axis(ax, T):
    ax.set_xlim(0, T)
    ax.set_xticks(np.arange(0, T + 1, 10))
    ax.set_xlabel(r"Time $t$")


# ----------------------------------------------------------------------------------------------------------------
# a: flow I5, the rate of change and the two chains
# ----------------------------------------------------------------------------------------------------------------
def panel_a(fig, d, num):
    a = d["a"]
    T = num["T"]
    m = a[a.layer == "M_over_Mmean"]
    pulses = a[a.layer == "pulse_center"].t.values
    shade = a[a.layer == "pulse_shaded_pm2std"].iloc[0]

    def chain(layer, scheme):
        g = a[(a.layer == layer) & (a.scheme == scheme)].sort_values("k")
        assert list(g.k.astype(int)) == list(range(num["N"]))
        return g

    panel_letter(fig, "a", 0.0, Y_A)
    title(fig, Y_A, f"Flow {flow_label('I5')}")
    # the key of the pulses on the title line, outside the time axis
    fig.add_artist(Line2D(*[[v] for v in mm_to_fig(fig, A_KEY_X, Y_A + 1.75)], transform=fig.transFigure,
                          ls="none", marker=PULSE, ms=7.0, mfc=EVENT_ORANGE, mec="none"))
    text_mm(fig, A_KEY_X + 1.6, Y_A + 2.85, "Forcing pulse", va="baseline")

    ax = axes_mm(fig, X0, A_AX, XW, A_H)
    ax.set_yscale("log")
    ax.set_ylim(0.13, 80)
    ax.axvspan(shade.t_start, shade.t_end, color=PULSE_TINT, lw=0, zorder=0)
    ax.plot(m.t.values, m.value.values, color=REFERENCE, lw=1.0, zorder=3, solid_joinstyle="round")
    pulse_marks(ax, pulses, 1.075, 7.0, transform=ax.get_xaxis_transform())
    ax.yaxis.set_major_locator(FixedLocator([1, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(plain))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"$M\,/\,\langle M\rangle$")
    time_axis(ax, T)

    # the two chains under the time axis: bars over the owned intervals, thin bars over the training past each cut
    y_w, y_e = 0.0, BAR_H + OV_GAP + OV_H + 2.2
    st = strip_axes(fig, X0, A_STRIP, XW, y_e + BAR_H + OV_GAP + OV_H, T)
    for scheme, y, kind, shades in ((S_WANO, y_w, "wano", WANO_SHADES), (S_EQUAL, y_e, "equal", EQUAL_SHADES)):
        own, trn = chain("window_owned", scheme), chain("window_training_interval", scheme)
        cuts = np.append(own.t_start.values, own.t_end.values[-1])
        assert np.allclose(own.t_end.values[:-1], own.t_start.values[1:])
        window_strip(st, cuts, y=y, h=BAR_H, kind=kind)
        for k, (e, t1) in enumerate(zip(own.t_end.values, trn.t_end.values)):
            if t1 > e + 1e-9:
                st.add_patch(Rectangle((e, y + BAR_H + OV_GAP), t1 - e, OV_H, fc=shades[k % 2], lw=0, zorder=3,
                                       clip_on=False))
    hit = a[a.layer == "highlight_equal_window_owned"].iloc[0]
    over = a[a.layer == "highlight_equal_window_overrun"].iloc[0]
    outline(st, hit.t_start, hit.t_end, y_e, BAR_H, inner=True)
    y_ov = y_e + BAR_H + OV_GAP
    st.add_patch(Rectangle((over.t_start, y_ov), over.t_end - over.t_start, OV_H, fc=EVENT_ORANGE,
                           lw=0, zorder=6, clip_on=False))
    # what the thin bars are, said once at the bar that matters: training past the cut ends inside the pulse
    assert f"{num['t_stop']:.1f}" == f"{num['t_stop']:g}"
    t_lab, y_lab = hit.t_end - 1.3, y_ov + OV_H + 2.6
    st.text(t_lab, y_lab, rf"Trains to $t$ = {num['t_stop']:g}, inside the pulse", ha="right", va="center",
            color=INK, fontsize=FS_TEXT, clip_on=False)
    st.plot([t_lab + 0.35, 0.5 * (over.t_start + over.t_end) - 0.1], [y_lab - 0.2, y_ov + OV_H + 0.35], color=INK,
            lw=LW_MIN, solid_capstyle="round", clip_on=False, zorder=8)
    st.add_patch(Rectangle((shade.t_start, -1.0), shade.t_end - shade.t_start, y_e + BAR_H + OV_GAP + OV_H + 2.0,
                           fc=EVENT_ORANGE, alpha=0.2, lw=0, zorder=7, clip_on=False))
    dx = -1.6 / XW * T
    st.text(dx, y_w + BAR_H / 2, "WANO", ha="right", va="center", color=WANO_DARK, fontsize=FS_TEXT)
    st.text(dx, y_e + BAR_H / 2, "Equal windows", ha="right", va="center", color=EQUAL, fontsize=FS_TEXT)


# ----------------------------------------------------------------------------------------------------------------
# b: flow I5, final PDE loss per window
# ----------------------------------------------------------------------------------------------------------------
def panel_b(fig, d, num):
    b = d["b"]
    T = num["T"]
    fl = b[b.layer == "final_pde_loss"]
    shade = b[b.layer == "pulse_shaded_pm2std"].iloc[0]
    panel_letter(fig, "b", 0.0, Y_B)
    title(fig, Y_B, f"Flow {flow_label('I5')}")
    ax = axes_mm(fig, X0, B_AX, XW, B_H)
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 3e5)
    ax.axvspan(shade.t_start, shade.t_end, color=PULSE_TINT, lw=0, zorder=0)
    for scheme, col in ((S_EQUAL, EQUAL), (S_WANO, WANO)):
        for r in fl[fl.scheme == scheme].itertuples():
            ax.plot([r.owned_start + 0.18, r.owned_end - 0.18], [r.final_pde_loss] * 2, color=col, lw=1.5,
                    solid_capstyle="butt", zorder=3)
    ax.yaxis.set_major_locator(FixedLocator([1e-2, 1, 1e2, 1e4]))
    ax.yaxis.set_major_formatter(FuncFormatter(decade))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Final PDE loss")
    time_axis(ax, T)
    eq = fl[fl.scheme == S_EQUAL].set_index("k")
    hit, last = eq.loc[num["k_hit"]], eq.loc[num["N"] - 1]
    ax.text(0.5 * (hit.owned_start + hit.owned_end), num["loss_hit"] * 2.4, sig(num["loss_hit"]), ha="center",
            va="bottom", color=EQUAL, fontsize=FS_TEXT)
    ax.text(last.owned_start - 0.25 - 0.9, num["loss_last"], power_of_ten(num["loss_last"]), ha="right",
            va="center", color=EQUAL, fontsize=FS_TEXT)
    handles = [Line2D([], [], color=EQUAL, lw=1.5), Line2D([], [], color=WANO, lw=1.5)]
    ax.legend(handles, ["Equal windows", "WANO"], loc="upper left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2,
              handlelength=1.8)


# ----------------------------------------------------------------------------------------------------------------
# c: error of equal windows over that of WANO against time, three seeds
# ----------------------------------------------------------------------------------------------------------------
def panel_c(fig, d, num):
    c = d["c"]
    panel_letter(fig, "c", 0.0, Y_C)
    bar = 3.2
    y_w, y_e = 2.6, 2.6 + bar + 0.8                      # mm from the top of the strip: WANO, equal windows
    y_tick = (0.1, 2.1)                                  # the pulses as ticks above the strip of WANO
    x0 = X0
    for flow in ("I5", "I6"):
        cc = c[c.flow == flow]
        T = num[f"{flow}_T"]
        w_mm = T * MM_PER_T
        st = strip_axes(fig, x0, C_STRIP, w_mm, C_STRIP_H, T)
        for scheme, y, kind in ((S_WANO, y_w, "wano"), (S_EQUAL, y_e, "equal")):
            cuts = cc[(cc.layer == "cut") & (cc.scheme == scheme)].sort_values("k").t.values
            window_strip(st, cuts, y=y, h=bar, kind=kind, sep_lw=0.6)
        hk = cc[cc.layer == "highlight_equal_window"].iloc[0]
        outline(st, hk.t_start, hk.t_end, y_e, bar, lw=1.0, inner=(flow == "I5"))
        pulse_ticks(st, cc[cc.layer == "pulse_center"].t.values, *y_tick)
        if flow == "I5":
            dx = -1.6 / w_mm * T
            st.text(dx, y_w + bar / 2, "WANO", ha="right", va="center", color=WANO_DARK, fontsize=FS_TEXT)
            st.text(dx, y_e + bar / 2, "Equal windows", ha="right", va="center", color=EQUAL, fontsize=FS_TEXT)

        ax = axes_mm(fig, x0, C_AX, w_mm, C_H)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 600.0)
        ax.axhline(1.0, color=GRID_GREY, lw=LW_MIN, zorder=1)
        curves = cc[cc.layer == "ratio_vs_time_equal_over_WANO"]
        lines = []
        for si, style in enumerate(SEED_STYLE):
            g = curves[curves.seed_index == si].sort_values("t")
            assert len(g) > 0 and g.value.between(0.5, 600.0).all()
            lines += ax.plot(g.t.values, g.value.values, color=INK, zorder=3, **style)
        ax.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
        ax.yaxis.set_major_formatter(FuncFormatter(plain))
        ax.yaxis.set_minor_locator(NullLocator())
        time_axis(ax, T)
        ax.text(0.04, 0.965, f"Flow {flow_label(flow)}", transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_TITLE)
        if flow == "I5":
            ax.set_ylabel("Error of equal windows\nover error of WANO", linespacing=1.15)
            ax.legend([tuple(lines)], ["Three seeds"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
                      loc="upper left", bbox_to_anchor=(0.03, 0.86), handlelength=5.0, borderaxespad=0.0)
        else:
            ax.tick_params(axis="y", labelleft=False)
        x0 += w_mm + C_GAP
    return x0 - C_GAP


# ----------------------------------------------------------------------------------------------------------------
# d: balance of the window loads over the flows that WANO splits
# ----------------------------------------------------------------------------------------------------------------
def panel_d(fig, d, num, x_letter):
    dd = d["d"]
    panel_letter(fig, "d", x_letter, Y_C)
    edges = np.round(np.arange(0.4, 3.4 + 1e-9, 0.1), 2)
    ax = axes_mm(fig, D_X0, D_AX, X1 - D_X0, C_AX + C_H - D_AX)
    ax.axvspan(0.9, 1.1, facecolor=BAND_TINT, lw=0, zorder=0)
    cnt = {}
    for sc in (S_WANO, S_EQUAL):
        h = dd[(dd.layer == "histogram_bin") & (dd.scheme == sc)].sort_values("bin_lo")
        assert np.allclose(h.bin_lo.values, edges[:-1]) and np.allclose(h.bin_hi.values, edges[1:])
        cnt[sc] = h.value.values.astype(int)
        assert cnt[sc].sum() == num["n_windows"]
    ax.stairs(cnt[S_WANO], edges, fill=True, color=WANO, alpha=0.88, lw=0, zorder=2)
    ax.stairs(cnt[S_EQUAL], edges, color=EQUAL, lw=1.0, zorder=3)
    for xb in (0.9, 1.1):
        ax.axvline(xb, color=INK, lw=LW_MIN, ls=(0, (2, 1.5)), zorder=4)
    ax.set_xlim(0.4, 3.4)
    ax.set_ylim(0, 132.0)
    ax.set_yticks([0, 40, 80, 120])
    ax.set_xticks([0.5, 1, 2, 3])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_xlabel(r"Window load $L_k\,/\,\langle L\rangle$")
    ax.set_ylabel("Number of windows")
    tx, dy = 1.22, 0.105
    kw = dict(transform=ax.get_xaxis_transform(), fontsize=FS_TEXT, va="top", ha="left")
    ax.text(tx, 0.985, "Within ±10%", color=INK, **kw)
    ax.text(tx, 0.985 - dy, f"WANO {100 * num['share_wano']:.1f}%", color=WANO_DARK, **kw)
    ax.text(tx, 0.985 - 2 * dy, f"Equal windows {100 * num['share_equal']:.1f}%", color=EQUAL, **kw)


def main():
    d = load()
    num = numbers(d)
    fig = new_figure(FIG_H)
    panel_a(fig, d, num)
    panel_b(fig, d, num)
    x_end = panel_c(fig, d, num)
    panel_d(fig, d, num, x_end + 4.0)
    save(fig, "Fig7")
    print("printed: loss of the ninth equal window", sig(num["loss_hit"]), "| last equal window",
          power_of_ten(num["loss_last"]), "| shares within 10%:", f"{100 * num['share_wano']:.1f}%",
          f"{100 * num['share_equal']:.1f}%", "|", num["n_windows"], "windows,", num["n_flows"], "flows (legend)")


if __name__ == "__main__":
    main()
