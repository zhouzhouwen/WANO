"""Fig. 6 - Splitting pays when it shrinks the learning target (drawn from source_data/Fig6_{a,b,c,d}).

Panels
  a  canonical signals with their sensor index sigma1: the learning target from t = 0, q(t) - q(0) (grey), and
     from a cut at T/2, q(t) - q(T/2) (purple; marked as about zero after the burst at T/4)
  b  size of the learning target along the horizon in the three-dimensional flows T6, I6 and I1: from t = 0 (the
     single network) and from each window start (the split chain), with sigma1 and the target-shrink factor F,
     and the definition of F as a displayed formula
  c  error ratio r (seed 0) against F for the 29 benchmark flows, with the least-squares fit of log r on log F and
     its crossing of r = 1, and the median and range of F per sigma1 band
  d  splitting (equal windows) against widening (width 512), each relative to the single network at the same steps,
     against sigma1, with the pooled ratios per sigma1 band (printed for the two outer bands); the two flows in
     which equal windows fail at a hand-off (I5 and I6, Fig. 7) are labeled

Panel b plots D(t; t_k), the size of the learning target at time t (the relative increment of wano/sigma.py): the
root-mean-square over the training Re, the training sensors and the field groups g of |q_g(t) - q_g(t_k)| / S_g(t),
with q_g the fields of group g (velocity, p, theta) and S_g their energy-floored scale. Its root-mean-square over
[a, b] is the target size I(a, b), and F = I(0, T) / sum_k (t_k+1 - t_k)/T I(t_k, t_k+1).

    python scripts/paper/fig6.py        # writes Fig6 into the figure folder ($WANO_FIGURE_DIR) in the formats
                                        # of $WANO_FIGURE_FORMATS (default pdf,png)
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU
sys.dont_write_bytecode = True

from pathlib import Path                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wano_style import (BAND_LABEL, BANDS, EQUAL, FAMILY_COLOR, FAMILY_LETTERS, FAMILY_MARKER, FS_TEXT,  # noqa: E402
                        INK, PT_PER_MM, REFERENCE, SINGLE, SINGLE_DARK, WANO, WANO_DARK, axes_mm, eq,
                        family_handles, flow_label, is_3d, marker_size, mm_to_fig, new_figure, panel_letter, save,
                        shade_bands, source, window_strip)

import matplotlib as mpl                          # noqa: E402
from matplotlib.lines import Line2D               # noqa: E402
from matplotlib.patches import Patch              # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, NullLocator  # noqa: E402
import numpy as np                                # noqa: E402
from scipy.stats import spearmanr                 # noqa: E402

# ------------------------------------------------------------------------------------------------ source data
SRC = {p: source(f"Fig6_{p}") for p in "abcd"}
BENCH = SRC["c"][SRC["c"].row_type == "flow"].reset_index(drop=True)          # the 29 flows, in one fixed order
_d = SRC["d"][SRC["d"].row_type == "flow"].set_index("flow")
for _c in ("equal_over_single", "width512_over_single"):
    BENCH[_c] = BENCH.flow.map(_d[_c])
assert len(BENCH) == 29 and BENCH.equal_over_single.notna().all()
S1 = r"$\sigma_1$"
MINUS = "−"
REF = dict(color="#9AA1AB", lw=0.6, zorder=0.6)   # r = 1 and F = 1 reference lines
B_FLOWS = ("T6", "I6", "I1")                      # panel b, edged in black in panel c
EDGE = 0.5                                        # white edge (pt) of the markers in c
BAND_COLOR = {"<0.8": SINGLE_DARK, "0.8-1.2": INK, ">=1.2": WANO_DARK}
D_MS = 4.2                                        # marker size (pt) of panel d: 16 markers share its middle band
D_LABELED = ("I5", "I6")                         # panel d: equal windows fail at a hand-off in these flows (Fig. 7)


def on_white(color, alpha):
    """Opaque colour that looks like `color` at `alpha` over white (the fills of panel a overlap)."""
    r_, g_, b_ = mpl.colors.to_rgb(color)
    return mpl.colors.to_hex([1 - alpha * (1 - r_), 1 - alpha * (1 - g_), 1 - alpha * (1 - b_)])


FILL_GREY = on_white(SINGLE, 0.42)
FILL_PURPLE = on_white(WANO, 0.62)


def pooled(col, sel):
    """Pair-weighted geometric mean exp(sum n_pairs log r / sum n_pairs): the pooling rule of the paper."""
    g = BENCH[sel]
    return float(np.exp((g.n_pairs * np.log(g[col])).sum() / g.n_pairs.sum()))


def log_axis(axis, ticks, labels=None, minor=True):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_ticklabels(labels if labels is not None else [f"{t:g}" for t in ticks])
    if minor:
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        axis.set_minor_formatter(NullFormatter())
    else:
        axis.set_minor_locator(NullLocator())


def f_text(F):
    """F as printed in the figure and the main text: one decimal from 1 upwards, two decimals below 1."""
    return f"{F:.1f}" if F >= 1 else f"{F:.2f}"


def display_fraction(fig, x, y, lhs, num, den, size=11.5, clear=(0.5, 0.75)):
    """The displayed formula lhs num / den, with its left end x mm from the left edge and its fraction bar y mm from
    the top edge of the figure. The three parts are set with eq() and the bar is drawn here, so that the ink of the
    numerator and of the denominator keeps clear[0] and clear[1] mm from the bar: inside one mathtext fraction the
    upper limit of a sum in the denominator comes within 0.2 mm of the bar. At 11.5 pt the scripts are 9.2 pt and the
    indices of the small fraction (scripts of scripts, 0.8 x 0.8) 7.4 pt. Returns the bar and the three texts."""
    from matplotlib.textpath import TextPath
    rend = fig.canvas.get_renderer()
    px = 25.4 / fig.dpi                                            # mm per pixel of the layout canvas
    lw = 0.062 * size                                              # rule thickness of mathtext (pt)
    half = 0.5 * lw / PT_PER_MM

    def ink(t):
        """Lowest and highest ink of a text above its baseline (mm)."""
        v = TextPath((0, 0), t.get_text(), size=size, prop=t.get_fontproperties()).vertices[:, 1]
        return v.min() / PT_PER_MM, v.max() / PT_PER_MM

    def put(tex, x_, y_, **kw):
        return eq(fig, x_, y_, tex, size=size, va="baseline", **kw)

    probe = put("=", x, y)
    lo, hi = ink(probe)
    axis = 0.5 * (lo + hi)                                         # the math axis, the middle of the equals sign
    probe.remove()
    t_lhs = put(lhs, x, y + axis)
    t_num, t_den = put(num, x, y, ha="center"), put(den, x, y, ha="center")
    width = max(t.get_window_extent(rend).width for t in (t_num, t_den)) * px
    x0 = x + t_lhs.get_window_extent(rend).width * px + 0.17 * size / PT_PER_MM      # a thin space after the "="
    t_num.set_position(mm_to_fig(fig, x0 + 0.5 * width, y - half - clear[0] + ink(t_num)[0]))
    t_den.set_position(mm_to_fig(fig, x0 + 0.5 * width, y + half + clear[1] + ink(t_den)[1]))
    (fx0, fy), (fx1, _) = mm_to_fig(fig, x0, y), mm_to_fig(fig, x0 + width, y)
    bar = fig.add_artist(Line2D([fx0, fx1], [fy, fy], transform=fig.transFigure, color=INK, lw=lw,
                                solid_capstyle="butt"))
    return bar, t_lhs, t_num, t_den


# ------------------------------------------------------------------------------------------------ layout (mm)
H_MM = 234.0
COL_X = (15.0, 73.5, 133.0)       # three columns of tiles (panels a and b)
COL_W = 45.0
Y_A, Y_B, Y_CD = 0.0, 71.0, 135.0   # tops of the panels
CX, CW = 26.0, 62.0               # plot area of panel c
DX, DW = 112.0, 58.0              # plot area of panel d
CD_TOP, CD_BOTTOM = 141.0, 223.0
D_TOP = 151.0                     # top of the plot area of panel d, below its key and band labels
D_KEY_X = DX                      # the key of panel d starts at the left edge of its plot area


# ================================================================================================ panel a
def panel_a(fig):
    a = SRC["a"]
    can = a[a.row_type == "curve"]
    cs = a[a.row_type == "signal"].set_index("signal")
    bursts = cs.loc[["burst_half_narrow", "burst_half", "burst_half_wide"], "sigma1"]
    specs = [  # signal drawn, name, sigma1 as printed: two rows of three
        ("steady_drift", "Steady drift", f"{cs.sigma1['steady_drift']:.2f}"),
        ("random_walk", "Random walk", f"{cs.sigma1_mean_400_draws['random_walk']:.2f}"),
        ("stationary_noise", "Stationary noise", f"{cs.sigma1_mean_400_draws['stationary_noise']:.2f}"),
        ("periodic", "Periodic", f"{cs.sigma1['periodic']:.2f}"),
        ("burst_quarter", r"Burst at $T/4$", f"{cs.sigma1['burst_quarter']:.2f}"),
        ("burst_half", r"Burst at $T/2$", f"{bursts.min():.2f}–{bursts.max():.2f}"),
    ]
    assert [s[2] for s in specs] == ["2.00", "1.42", "1.02", "1.00", "1.41", "0.20–0.46"], [s[2] for s in specs]
    assert [int(cs.N_planned[s[0]]) for s in specs] == [20, 14, 10, 10, 14, 1]
    assert (cs.loc[bursts.index, "N_planned"] == 1).all()

    rows_y = (Y_A + 13.0, Y_A + 42.5)      # top of the plot areas of the two rows
    h = 15.5
    axes = []
    for i, (sid, name, s1txt) in enumerate(specs):
        r, c = divmod(i, 3)
        ax = axes_mm(fig, COL_X[c], rows_y[r], COL_W, h)
        axes.append(ax)
        g = can[can.signal == sid].sort_values("t_over_T")
        t, q = g.t_over_T.to_numpy(), g.q.to_numpy()
        ih = int(np.argmin(np.abs(t - 0.5)))
        q0, qh = q[0], q[ih]
        m = t >= t[ih]
        # opaque fills: the purple target of the window that starts at T/2 covers the grey one where they overlap
        ax.fill_between(t, q0, q, color=FILL_GREY, lw=0, zorder=1)
        ax.fill_between(t[m], qh, q[m], color=FILL_PURPLE, lw=0, zorder=2)
        ax.plot([0, 1], [q0, q0], color=SINGLE_DARK, lw=0.6, zorder=2.5)
        ax.plot([0.5, 1], [qh, qh], color=WANO_DARK, lw=0.7, zorder=2.6)
        ax.plot(t, q, color=REFERENCE, lw=0.8, zorder=3)
        ax.axvline(0.5, color=WANO_DARK, lw=0.8, ls=(0, (2.5, 1.8)), zorder=2.7)
        lo, hi = min(q.min(), q0, qh), max(q.max(), q0, qh)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", r"$T/2$", r"$T$"])
        ax.text(0.0, 1.0 + 1.6 / h, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_TEXT,
                fontweight="bold", color=INK)
        ax.text(1.0, 1.0 + 1.6 / h, f"{S1} = {s1txt}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_TEXT, color=INK)
        if sid == "burst_quarter":
            # the signal is back at rest before the cut, so the target from the cut is zero: say so in its colour
            assert np.abs(q[m] - qh).max() < 1e-3 * (hi - lo)
            ax.text(0.75, qh + 0.09 * (hi - lo), "≈ 0", ha="center", va="bottom", fontsize=FS_TEXT,
                    color=WANO_DARK)
    # key of the fills, on the line of the panel letter
    hs = [Patch(fc=FILL_GREY, lw=0), Patch(fc=FILL_PURPLE, lw=0),
          Line2D([], [], color=WANO_DARK, lw=0.8, ls=(0, (2.5, 1.8)))]
    labs = [r"Target from $t$ = 0:  $q(t)-q(0)$", r"Target from a cut at $T/2$:  $q(t)-q(T/2)$", "Cut"]
    fig.legend(hs, labs, loc="upper left", bbox_to_anchor=(COL_X[0] / 180.0, 1.0 - (Y_A + 0.3) / H_MM), ncol=3,
               handlelength=1.5, handleheight=0.9, handletextpad=0.6, columnspacing=2.4, borderaxespad=0.0,
               borderpad=0.0, frameon=False)
    return axes


# ================================================================================================ panel b
def panel_b(fig):
    y0, h = Y_B + 22.0, 26.0
    tops = {"T6": 14.0, "I6": 1.8, "I1": 8.0}
    ticks = {"T6": [0, 7, 14], "I6": [0, 0.9, 1.8], "I1": [0, 4, 8]}
    expect = {"T6": ("4.61", 20, 20, "17.1"), "I6": ("1.22", 12, 12, "3.5"), "I1": ("0.32", 4, 1, "0.18")}
    axes = []
    for i, fid in enumerate(B_FLOWS):
        g = SRC["b"][SRC["b"].flow == fid]
        fr = g[g.row_type == "flow"].iloc[0]
        tr = g[g.row_type == "trace"].sort_values("t")
        wn = g[g.row_type == "window"].sort_values("window_k")
        T = float(fr["T"])
        x = tr.t_over_T.to_numpy()
        D0 = tr.target_size_single_network.to_numpy()
        Dw = tr.target_size_window.to_numpy()
        kw = tr.window_k.to_numpy().astype(int)
        te = np.r_[wn.window_start_t.to_numpy(), T]
        F = float(fr.F)
        # F from the source data alone: I(0, T) over the length-weighted mean window target
        assert abs(F / (fr.I_0_T / float((wn.length_share * wn.I_window).sum())) - 1) < 1e-9
        assert (f"{fr.sigma1:.2f}", int(fr.N_split_chain), int(fr.N_wano), f_text(F)) == expect[fid], fid
        assert is_3d(fid)
        top = tops[fid]
        assert max(D0.max(), Dw.max()) <= top
        ax = axes_mm(fig, COL_X[i], y0, COL_W, h)
        axes.append(ax)
        strip_lo, strip_h = -0.21 * top, 0.11 * top
        ax.set_ylim(strip_lo - 0.03 * top, top * 1.04)
        ax.set_xlim(0, 1)
        ax.axhline(0, color="#C4C8CE", lw=0.6, zorder=0.5)
        ax.plot(x, D0, color=SINGLE, lw=1.4, zorder=2, solid_capstyle="butt")
        for k in range(len(te) - 1):
            mk = kw == k
            ax.plot(x[mk], Dw[mk], color=WANO, lw=0.9, zorder=3)
        window_strip(ax, te / T, y=strip_lo, h=strip_h, sep_lw=0.6, zorder=2)      # windows of the split chain
        ax.spines["left"].set_bounds(0, top)
        ax.set_yticks(ticks[fid])
        ax.set_yticklabels([f"{v:g}" for v in ticks[fid]])
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", r"$T/2$", r"$T$"])
        ax.set_xlabel(r"Time $t$", labelpad=1.5)
        ax.text(0.0, 1.0 + 1.6 / h, f"{flow_label(fid)}:  {S1} = {fr.sigma1:.2f},  $F$ = {f_text(F)}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_TEXT, color=INK)
    # "target size" is the paper's term for I(a, b), the root-mean-square of this curve over a window
    axes[0].set_ylabel("Size of the\nlearning target", labelpad=2.0, linespacing=1.1)
    # key and the definition of F, between the panel letter and the tiles
    hs = [Line2D([], [], color=SINGLE, lw=1.4), Line2D([], [], color=WANO, lw=0.9),
          Patch(fc=WANO, lw=0)]
    labs = [r"Single network: target from $t$ = 0", r"Split chain: target from each window start $t_k$",
            "Windows of the split chain"]
    fig.legend(hs, labs, loc="upper left", bbox_to_anchor=(COL_X[0] / 180.0, 1.0 - (Y_B + 0.3) / H_MM), ncol=1,
               handlelength=1.5, handleheight=0.8, handletextpad=0.6, labelspacing=0.42, borderaxespad=0.0,
               borderpad=0.0, frameon=False)
    display_fraction(fig, COL_X[2] - 14.0, Y_B + 4.1, "F=", "I(0,T)",
                     r"\sum_{k=0}^{N-1}\,{\frac{t_{k+1}-t_k}{T}}\,I(t_k,t_{k+1})")
    return axes


# ================================================================================================ panel c
def panel_c(fig):
    strip_h, gap = 12.0, 4.0
    ax_m = axes_mm(fig, CX, CD_TOP, CW, strip_h)                 # F by sigma1 band
    ax = axes_mm(fig, CX, CD_TOP + strip_h + gap, CW, CD_BOTTOM - CD_TOP - strip_h - gap)
    F = BENCH.F.to_numpy()
    r = BENCH.r_seed0.to_numpy()
    stats = SRC["c"][SRC["c"].row_type == "spearman"].set_index("series")
    fit = SRC["c"][SRC["c"].row_type == "fit"].iloc[0]
    rho = spearmanr(np.log(F), np.log(r))
    slope, icpt = np.polyfit(np.log(F), np.log(r), 1)
    F_cross = float(np.exp(-icpt / slope))
    assert abs(slope - fit.b) < 1e-8 and abs(icpt - fit.a) < 1e-8 and abs(F_cross - fit.F_at_r_1) < 1e-8
    # rho from the flow rows; P, the exact permutation P of the source data, as the legend prints it
    assert abs(rho.statistic - stats.spearman_rho["log F with log r (seed 0)"]) < 1e-9
    assert f"{rho.statistic:.2f}" == "-0.83" and f"{stats.spearman_p['log F with log r (seed 0)']:.1e}" == "7.9e-08"
    assert (f"{F_cross:.2f}", f"{fit.F_at_r_1_ci_lo:.2f}", f"{fit.F_at_r_1_ci_hi:.2f}") == ("0.90", "0.58", "1.37")
    rho_sF = spearmanr(BENCH.sigma1, F)
    assert abs(rho_sF.statistic - stats.spearman_rho["sigma1 with F"]) < 1e-9
    assert f"{rho_sF.statistic:.2f}" == "0.89" and f"{stats.spearman_p['sigma1 with F']:.1e}" == "9.5e-10"
    xlim, ylim = (0.1, 40.0), (0.12, 5.0)
    ax.axhline(1, **REF)
    v_ref, = ax.plot([1, 1], ylim, **REF)                        # F = 1; shortened below to end above the family key
    xf = np.exp(np.linspace(np.log(0.14), np.log(26), 50))
    ax.plot(xf, np.exp(icpt + slope * np.log(xf)), color=INK, lw=1.0, zorder=2)
    # opaque faces in the family colours with white edges, and per family the white edges once more over its faces,
    # so that a marker partly behind another one of its family keeps its outline
    ms = 5.4
    for i, fam in enumerate(FAMILY_LETTERS):
        g = BENCH[BENCH.family == fam]
        mk = FAMILY_MARKER[fam]
        ax.scatter(g.F, g.r_seed0, s=marker_size(mk, ms) ** 2, marker=mk, c=FAMILY_COLOR[fam], edgecolors="white",
                   linewidths=EDGE, zorder=3 + 0.1 * i)
        ax.scatter(g.F, g.r_seed0, s=marker_size(mk, ms) ** 2, marker=mk, facecolors="none", edgecolors="white",
                   linewidths=EDGE, zorder=3.05 + 0.1 * i)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    log_axis(ax.xaxis, [0.1, 1, 10], ["0.1", "1", "10"])
    log_axis(ax.yaxis, [0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    ax.set_xlabel(r"Target-shrink factor $F$")
    ax.set_ylabel(r"Error ratio $r$")
    # the crossing of the fit with r = 1 (open circle) and its 95% interval
    ax.plot([fit.F_at_r_1_ci_lo, fit.F_at_r_1_ci_hi], [1.0, 1.0], color=INK, lw=1.2, zorder=5.5,
            solid_capstyle="butt")
    ax.plot([F_cross], [1.0], "o", ms=5.0, mfc="white", mec=INK, mew=1.0, zorder=6)
    t_rho = ax.text(0.985, 0.985, f"Spearman $\\rho$ = {MINUS}{abs(rho.statistic):.2f}\nfit crosses $r$ = 1 at "
                    f"$F$ = {F_cross:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=FS_TEXT,
                    color=INK, linespacing=1.35)
    # flows of panel b, drawn again on top with a black edge and labeled through leader lines in clear space
    lab = {"T6": ((27.0, 0.40), "center", "center"), "I6": ((6.8, 0.79), "center", "center"),
           "I1": ((0.135, 2.9), "center", "center")}
    for fid, ((tx, ty), ha, va) in lab.items():
        rr = BENCH[BENCH.flow == fid].iloc[0]
        assert rr.in_panel_b == "yes"
        mk = FAMILY_MARKER[rr.family]
        ax.scatter([rr.F], [rr.r_seed0], s=marker_size(mk, ms) ** 2, marker=mk, c=FAMILY_COLOR[rr.family],
                   edgecolors=INK, linewidths=0.9, zorder=5)
        ax.annotate(flow_label(fid), (rr.F, rr.r_seed0), xytext=(tx, ty), textcoords="data", fontsize=FS_TEXT,
                    color=INK, ha=ha, va=va, zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1.0, shrinkB=3.6))
    assert set(BENCH[BENCH.in_panel_b == "yes"].flow) == set(B_FLOWS)
    # family key in the empty lower left
    leg = ax.legend(handles=family_handles(ms=5.0, include_dns=False, letters=True), loc="lower left",
                    handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3, handlelength=1.2, borderpad=0.3,
                    frameon=True, fancybox=False)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(1.0)
    leg.set_zorder(2.5)
    fig.canvas.draw()
    key_top = ax.transData.inverted().transform((0, leg.get_window_extent().y1))[1]
    rho_bottom = ax.transData.inverted().transform((0, t_rho.get_window_extent().y0))[1]
    v_ref.set_ydata([key_top * 1.04, rho_bottom / 1.04])          # F = 1 between the family key and the text
    # median and range of F per sigma1 band on the F axis of the scatter
    bf = SRC["c"][SRC["c"].row_type == "band_F"].set_index("band")
    for j, band in enumerate(BANDS):
        g = BENCH[BENCH.band == band]
        med, lo, hi = float(g.F.median()), float(g.F.min()), float(g.F.max())
        assert np.allclose((med, lo, hi), (bf.F_median[band], bf.F_min[band], bf.F_max[band]), rtol=1e-9)
        assert len(g) == int(bf.n_flows[band])
        yv = 2 - j
        ax_m.plot([lo, hi], [yv, yv], color=BAND_COLOR[band], lw=1.2, solid_capstyle="butt")
        ax_m.plot([med], [yv], "o", ms=5.0, mfc=BAND_COLOR[band], mec="white", mew=0.6, zorder=3)
    assert [f"{bf.F_median[b]:.2f}" for b in BANDS] == ["0.26", "1.16", "7.87"]
    assert [int(bf.n_flows[b]) for b in BANDS] == [8, 8, 13]
    ax_m.axvline(1, **REF)
    ax_m.set_xscale("log")
    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(-0.6, 2.6)
    ax_m.set_yticks([2, 1, 0])
    ax_m.set_yticklabels([BAND_LABEL[b] for b in BANDS])
    for tl, b in zip(ax_m.get_yticklabels(), BANDS):
        tl.set_color(BAND_COLOR[b])
    ax_m.tick_params(axis="y", length=0, pad=4.0)
    ax_m.xaxis.set_major_locator(NullLocator())
    ax_m.xaxis.set_minor_locator(NullLocator())
    for sp in ("left", "top", "right", "bottom"):
        ax_m.spines[sp].set_visible(False)
    return ax, ax_m


# ================================================================================================ panel d
def panel_d(fig):
    ax = axes_mm(fig, DX, D_TOP, DW, CD_BOTTOM - D_TOP)
    xlim, ylim = (0.09, 5.0), (0.15, 14.0)        # the lowest sigma1 is 0.113
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    shade_bands(ax, *xlim)
    tr = ax.get_xaxis_transform()
    for band, xc in (("<0.8", (xlim[0] * 0.8) ** 0.5), (">=1.2", (1.2 * xlim[1]) ** 0.5)):
        ax.text(xc, 1.02, BAND_LABEL[band], transform=tr, ha="center", va="bottom", color=BAND_COLOR[band])
    ax.axhline(1, **REF)
    s = BENCH.sigma1.to_numpy()
    e_q = BENCH.equal_over_single.to_numpy()
    w_d = BENCH.width512_over_single.to_numpy()
    st = SRC["d"][SRC["d"].row_type == "spearman"].set_index("series")
    # rho from the flow rows; P, the permutation P of the source data (10^9 random pairings), as the paper prints it
    for col, v, rho_txt, p_txt in (("equal windows / single network", e_q, "-0.61", "6.5e-04"),
                                   ("width 512 / single network", w_d, "0.21", "0.27"),
                                   ("equal windows / width 512", e_q / w_d, "-0.64", "2.6e-04")):
        rr = spearmanr(s, np.log(v))
        row = st.loc[f"sigma1 with log({col})"]
        p = float(row.spearman_p)
        assert abs(rr.statistic - row.spearman_rho) < 1e-9
        assert (f"{rr.statistic:.2f}", f"{p:.2f}" if p >= 0.0995 else f"{p:.1e}") == (rho_txt, p_txt), (col, rr, p)
    # width 512 in the dark gray of its segments, which stays readable on the gray band
    ax.scatter(s, w_d, s=D_MS ** 2, marker="o", c=SINGLE_DARK, edgecolors="none", zorder=3)
    ax.scatter(s, e_q, s=D_MS ** 2, marker="o", facecolors="white", edgecolors=EQUAL, linewidths=0.9, zorder=4)
    # the two flows far above the rest: equal windows fail at a hand-off there (Fig. 7)
    top2 = BENCH.sort_values("equal_over_single", ascending=False).flow.iloc[:2].tolist()
    assert tuple(top2) == D_LABELED, top2
    for fid, tx, ha in zip(D_LABELED, (0.72, 1.80), ("right", "left")):         # label at sigma1 = tx, level leader
        rr = BENCH[BENCH.flow == fid].iloc[0]
        ax.annotate(flow_label(fid), (rr.sigma1, rr.equal_over_single), xytext=(tx, rr.equal_over_single),
                    textcoords="data", fontsize=FS_TEXT, color=INK, ha=ha, va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1.0, shrinkB=3.4))
    edges = {"<0.8": (xlim[0], 0.8), "0.8-1.2": (0.8, 1.2), ">=1.2": (1.2, xlim[1])}
    bp = SRC["d"][SRC["d"].row_type == "band_pooled"].set_index("band")
    val = {}
    for band, (a, b) in edges.items():
        sel = BENCH.band == band
        ge, gw = pooled("equal_over_single", sel), pooled("width512_over_single", sel)
        assert abs(ge - bp.equal_over_single_pooled[band]) < 1e-9
        assert abs(gw - bp.width512_over_single_pooled[band]) < 1e-9
        pad = 0.035
        xa, xb = a * np.exp(pad), b * np.exp(-pad)
        ax.plot([xa, xb], [gw, gw], color=SINGLE_DARK, lw=1.4, zorder=5, solid_capstyle="butt")
        ax.plot([xa, xb], [ge, ge], color=EQUAL, lw=1.4, ls=(0, (3.0, 1.6)), zorder=5, dash_capstyle="butt")
        val[band] = (f"{ge:.2f}", f"{gw:.2f}")
    assert val == {"<0.8": ("0.98", "0.56"), "0.8-1.2": ("1.09", "0.64"), ">=1.2": ("0.61", "0.79")}, val
    # pooled values of the two outer bands: in the free left part of the band sigma1 < 0.8, and right of the plot
    # area for the band sigma1 >= 1.2
    ge, gw = float(val["<0.8"][0]), float(val["<0.8"][1])
    ax.text(0.15, ge * 1.10, val["<0.8"][0], ha="center", va="bottom", color=EQUAL)
    ax.text(0.26, gw / 1.10, val["<0.8"][1], ha="center", va="top", color=SINGLE_DARK)
    ge, gw = float(val[">=1.2"][0]), float(val[">=1.2"][1])
    ax.text(xlim[1] * 1.04, ge * 0.97, val[">=1.2"][0], ha="left", va="center", color=EQUAL, clip_on=False)
    ax.text(xlim[1] * 1.04, gw * 1.03, val[">=1.2"][1], ha="left", va="center", color=SINGLE_DARK, clip_on=False)
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    log_axis(ax.xaxis, [0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    log_axis(ax.yaxis, [0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel(r"Sensor index $\sigma_1$")
    ax.set_ylabel("Error relative to the single network")
    hs = [Line2D([], [], ls=(0, (3.0, 1.6)), color=EQUAL, lw=1.4, marker="o", ms=D_MS, mfc="white", mec=EQUAL,
                 mew=0.9),
          Line2D([], [], ls="-", color=SINGLE_DARK, lw=1.4, marker="o", ms=D_MS, mfc=SINGLE_DARK, mec="none")]
    fig.legend(hs, ["Splitting: equal windows", "Widening: width 512"], loc="upper left",
               bbox_to_anchor=(D_KEY_X / 180.0, 1.0 - (Y_CD + 0.3) / H_MM), ncol=1, handlelength=2.6,
               handletextpad=0.6, labelspacing=0.42, borderaxespad=0.0, borderpad=0.0, frameon=False)
    return ax


# ================================================================================================ QA
def text_qa(fig):
    """Report text that overlaps other text or leaves the canvas, and markers under a text (window coordinates)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    items = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(rend)
        except Exception:
            continue
        if bb.width == 0 or bb.height == 0:
            continue
        items.append((t.get_text(), bb))
    bad = []
    for txt, bb in items:
        if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
            bad.append(f"outside canvas: {txt!r} {bb.bounds}")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            ov_w = min(a.x1, b.x1) - max(a.x0, b.x0)
            ov_h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ov_w > 0.5 and ov_h > 0.5:
                bad.append(f"overlap: {items[i][0]!r} x {items[j][0]!r}")
    boxes = [(txt, bb) for txt, bb in items if not txt.strip().startswith("$") or len(txt) > 3]
    for ax in fig.get_axes():
        leg = ax.get_legend()
        if leg is not None:
            boxes.append(("legend of " + (leg.get_texts()[0].get_text()[:20] if leg.get_texts() else "?"),
                          leg.get_window_extent(rend)))
        pts = []
        for coll in ax.collections:
            if isinstance(coll, mpl.collections.PathCollection) and len(coll.get_offsets()):
                pts.append(coll.get_offset_transform().transform(coll.get_offsets()))
        for ln in ax.get_lines():
            if ln.get_marker() not in (None, "None", "", " ") and len(ln.get_xydata()):
                pts.append(ln.get_transform().transform(ln.get_xydata()))
        if not pts:
            continue
        P = np.concatenate(pts)
        for txt, bb in boxes:
            inside = (P[:, 0] > bb.x0 - 2) & (P[:, 0] < bb.x1 + 2) & (P[:, 1] > bb.y0 - 2) & (P[:, 1] < bb.y1 + 2)
            if inside.any():
                bad.append(f"marker under text: {txt[:40]!r} ({int(inside.sum())} points)")
    return bad


def main():
    fig = new_figure(H_MM)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panel_d(fig)
    panel_letter(fig, "a", 0.0, Y_A)
    panel_letter(fig, "b", 0.0, Y_B)
    panel_letter(fig, "c", 0.0, Y_CD)
    panel_letter(fig, "d", 96.0, Y_CD)
    for s in text_qa(fig):
        print("QA:", s, file=sys.stderr)
    save(fig, "Fig6")


if __name__ == "__main__":
    main()
