"""Fig. 9 - Network, window and planning algorithm (drawn from source_data/Fig9_a.csv, Fig9_b.csv.gz, Fig9_c.csv).

The Methods figure, 180 mm wide, three panels read from top to bottom:
  a  the PI-DeepONet of one window: the branch takes the scaled logarithm of Re, the trunk the normalized position
     and window time through Fourier features and gated residual blocks (each with its skip connection); their
     outputs form the network output N_f, and the loss acts on the field that the window builds from it (panel b)
  b  the anatomy of one window, for flow I6 (window 6 of 12, split chain at its picked learning rate, seed 0, middle
     test Re): the temperature of the state handed over at t_k plus the gated, scaled network output at a time t
     inside the window equals the prediction at t, as three cut-away boxes under the terms of the window ansatz. The
     boxes stand above their instants on the time axis of the window, which shows the gate rising from 0 at the
     hand-off to 1 at the end of the training interval, the training interval reaching past the cut t_k+1 by 0.2 of
     the window length, and the networks of windows k - 1 and k with the weights carried over
  c  the plan before training as a flow chart with its equations and the median computing times over the benchmark
     flows; the sensor index decides between a single network and the split chain

Every number printed comes from the source data. The small curves inside the boxes of panel c are pictograms drawn
from closed-form expressions in this file.

    python scripts/paper/fig9.py        # writes Fig9 into the figure folder in the formats of WANO_FIGURE_FORMATS
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import *  # noqa: E402,F401,F403
from wano_style import source  # noqa: E402
import render3d as r3  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# source data
# ----------------------------------------------------------------------------------------------------------------
KA = source("Fig9_a").set_index("quantity")["value"].astype(float)
SB = source("Fig9_b")
SC = source("Fig9_c")
KB = SB[SB.element == "window"].set_index("quantity")["value"].astype(float)
KC = SC[SC.element == "constant"].set_index("quantity")["value"].astype(float)
TIMES = SC[SC.element == "planning_time"]


def num(x) -> str:
    """3000 -> '3,000', 0.25 -> '0.25', 48.0 -> '48'."""
    x = float(x)
    return f"{int(x):,}" if x.is_integer() else f"{x:g}"


N_BR_LAYERS, W_BR = num(KA["branch hidden layers"]), num(KA["branch width"])
N_BLOCKS, W_TR = num(KA["gated residual blocks"]), num(KA["trunk width"])
LATENT = num(KA["branch and trunk outputs per field"])
T_K, T_K1, T_END, T_SHOW = KB["t_k"], KB["t_k1"], KB["train_end"], KB["t"]
PHI_SHOW, OVERLAP = KB["phi"], KB["overlap"]
COEF, N_MIN, N_MAX = num(KC["count coefficient"]), num(KC["smallest window count"]), num(KC["largest window count"])
THR = num(KC["single-network threshold of sigma1"])
MS_SIGMA, MS_CUTS = KC["median time of sigma1 and N"], KC["median time of the cuts"]
N_FLOWS_TIMED = int(KC["benchmark flows of the timing"])
# the medians are those of the per-flow times of the table, over the benchmark flows
_med = TIMES.groupby("quantity")["value"].agg(lambda v: float(np.median(v.astype(float))))
assert TIMES.flow.nunique() == N_FLOWS_TIMED == len(FLOW_IDS) and set(TIMES.flow) == set(FLOW_IDS)
assert round(_med["time of sigma1 and N"], 1) == MS_SIGMA and round(_med["time of the cuts"], 1) == MS_CUTS
assert abs(T_END - (T_K1 + OVERLAP * (T_K1 - T_K))) < 1e-9 and OVERLAP == KC["training overlap (fraction of the "
                                                                              "window length)"]
assert abs(PHI_SHOW - 0.5 * (1 + KB["tau"])) < 1e-9

# formulas, written as in the other figures of the paper
F_NET = rf"\mathcal{{N}}_f=\frac{{1}}{{\sqrt{{{LATENT}}}}}\,\sum_{{i=1}}^{{{LATENT}}}b_{{f,i}}\,h_{{f,i}}+c_f"
F_LOSS = (r"\mathcal{L}=\lambda_{\mathrm{d}}\,\mathcal{L}_{\mathrm{data}}+\lambda_{\mathrm{b}}\,\mathcal{L}_{\mathrm{bc}}"
          r"+\lambda_{\mathrm{p}}\,\mathcal{L}_{\mathrm{pde}}")
F_A = r"A_{k,f}(\mathbf{x},\mathrm{Re})"
F_INC = r"\phi(\tau)\,s_{k,f}\,\mathcal{N}_f(\hat{\mu},\hat{\mathbf{x}},\tau)"
F_PRED = r"\hat{q}_f(\mathbf{x},t)"
F_GATE = r"\phi(\tau)=\frac{1+\tau}{2}"
F_PRESSURE = r"\hat{p}=s_{k,p}\,\mathcal{N}_p"
F_TARGET = (r"I(a,b)=\left[\,\left\langle\,\frac{\left|q(t)-q(a)\right|^{2}}{S^{2}(t)}\,\right\rangle_{t\in[a,b]}"
            r"\right]^{1/2}")
F_SIGMA = r"\sigma_1=\frac{I(0,T)}{\frac{1}{2}\left[\,I(0,T/2)+I(T/2,T)\,\right]}"
F_N = rf"N=\mathrm{{clip}}\left(\mathrm{{round}}({COEF}\,\sigma_1),\;{N_MIN},\;{N_MAX}\right)"
F_LOAD = r"\ell(t)=1+\frac{M(t)}{\langle M\rangle}"
F_C_LEFT = r"C(t)="                      # the cumulative load, set in pieces around a larger integral sign
F_C_RIGHT = r"\ell(t')\,\mathrm{d}t'"
F_J = (r"J=\sum_{k=0}^{N-1}\left(\frac{L_k-\langle L\rangle}{\langle L\rangle}\right)^{2}"
       r"+\alpha\sum_{k=1}^{N-1}\max\left(0,\ \frac{M(t_k)}{M_{\mathrm{loc}}(t_k)}-1\right)^{2}")

# ----------------------------------------------------------------------------------------------------------------
# canvas (mm from the top left corner, y downward)
# ----------------------------------------------------------------------------------------------------------------
YA0 = 0.0                    # top of panel a
YB0 = 50.5                   # top of panel b
YC0 = 142.0                  # top of panel c
H_MM = 235.0
fig = new_figure(H_MM)
cv = canvas_mm(fig)

EDGE = "#9AA0A6"             # box outlines
EDGE_SOFT = "#C4C8CE"
NET_FC = "#F3F4F6"           # boxes of the network
PLAN_FC, PLAN_EC = WANO_PALE, WANO_LIGHT
LINE = "#3F4650"             # connectors
RE_SHADES = ["#B3B8BF", "#7D858F", "#4A515A", "#111111"]   # the four training Re, low to high
OVERLAP_FC = "#A68FC8"       # training of window k beyond its cut: between the window colour and the pale one


def txt(x, y, s, fs=FS_TEXT, ha="left", va="center", color=INK, z=6, **kw):
    return cv.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, zorder=z, **kw)


def flow_arrow(p0, p1, color=LINE, lw=0.8, head=4.0, **kw):
    return arrow(cv, p0, p1, color=color, lw=lw, head=head, **kw)


def path_arrow(pts, color=LINE, lw=0.8, head=4.0):
    """Orthogonal connector through pts, with the head on the last segment."""
    pts = np.asarray(pts, float)
    if len(pts) > 2:
        cv.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, zorder=6, solid_capstyle="round",
                solid_joinstyle="round")
    return flow_arrow(tuple(pts[-2]), tuple(pts[-1]), color=color, lw=lw, head=head)


def node_column(x, yc, n, gap, fc="white", ec=LINE, ms=3.6):
    ys = yc + (np.arange(n) - 0.5 * (n - 1)) * gap
    cv.plot(np.full(n, x), ys, ls="none", marker="o", ms=ms, mfc=fc, mec=ec, mew=0.6, zorder=7)
    return ys


def curve(x0, y0, w, h, t, v, vmin=None, vmax=None, **kw):
    """A pictogram curve v(t) drawn in the box [x0, x0 + w] x [y0, y0 + h] mm (t from 0 to 1, v upward)."""
    vmin = np.min(v) if vmin is None else vmin
    vmax = np.max(v) if vmax is None else vmax
    X = x0 + np.asarray(t) * w
    Y = y0 + h - (np.asarray(v) - vmin) / (vmax - vmin) * h
    kw.setdefault("color", INK)
    kw.setdefault("lw", 0.9)
    cv.plot(X, Y, zorder=kw.pop("zorder", 4), solid_capstyle="round", **kw)
    return X, Y


def title(letter, y, text):
    panel_letter(fig, letter, 0.0, y)
    text_mm(fig, 6.0, y + 0.45, text, fontsize=FS_TITLE)


def mm_width(t):
    """Width of a text on the page (mm)."""
    return t.get_window_extent(fig.canvas.get_renderer()).width * 25.4 / fig.dpi


def blend(c, amount, to="white"):
    """The colour c mixed with `to` (amount 0: c, 1: to)."""
    a, b = np.array(mcolors.to_rgb(c)), np.array(mcolors.to_rgb(to))
    return tuple(a + (b - a) * amount)


# ================================================================================================================
# a  the PI-DeepONet of one window
# ================================================================================================================
title("a", YA0, "PI-DeepONet of one window")
YBR, YTR = YA0 + 17.5, YA0 + 37.5          # centre lines of the branch and of the trunk
IX0, IX1 = 2.0, 27.0                       # input boxes
NX0 = 33.0                                 # left edge of the two networks
XO = 88.0                                  # output layers of the branch and of the trunk

round_box(cv, IX0, YBR - 4.5, IX1 - IX0, 9.0, fc=NET_FC, ec=EDGE)
txt(0.5 * (IX0 + IX1), YBR, r"$\mathrm{Re}\ \rightarrow\ \hat{\mu}$", fs=FS_EQ, ha="center")
round_box(cv, IX0, YTR - 4.5, IX1 - IX0, 9.0, fc=NET_FC, ec=EDGE)
txt(0.5 * (IX0 + IX1), YTR, r"$(\mathbf{x},t)\ \rightarrow\ (\hat{\mathbf{x}},\tau)$", fs=FS_EQ, ha="center")

# --- branch: three tanh layers
NODE = dict(color=LINE, link=EDGE_SOFT, link_lw=0.5, node_pt=3.6)
BRX = NX0 + 5.0
flow_arrow((IX1, YBR), (BRX - 2.0, YBR))
nn_glyph(cv, BRX, YBR - 5.0, XO - BRX, 10.0, layers=(1, 4, 4, 4, 4), out_fc="#B3B8BF", **NODE)
txt(NX0, YBR - 9.3, "Branch", fs=FS_TITLE)
txt(NX0 + 13.5, YBR - 9.3, f"{N_BR_LAYERS} tanh layers of width {W_BR}", color=MUTED)
LX = XO + 2.2                              # labels of the two outputs
txt(LX, YBR, r"$b_{f,i}$", fs=FS_EQ)

# --- trunk: Fourier features, two gated residual blocks, each inside its skip connection
flow_arrow((IX1, YTR), (NX0, YTR))
FW = 16.0
round_box(cv, NX0, YTR - 6.0, FW, 12.0, fc=NET_FC, ec=EDGE)
txt(NX0 + FW / 2, YTR - 2.0, "Fourier", ha="center")
txt(NX0 + FW / 2, YTR + 2.0, "features", ha="center")
BLK_W, BLK_GAP = 9.0, 7.0
SKIP_OUT, SKIP_IN, SKIP_Y, SKIP_R = 3.0, 1.8, YTR + 8.0, 1.0   # the skip leaves and rejoins the main line


def skip_connection(xa, xb):
    """Skip connection around a block: from the arrow entering the block at xa, under the box, to the arrow leaving
    it at xb."""
    V = [(xa, YTR), (xa, SKIP_Y - SKIP_R), (xa, SKIP_Y), (xa + SKIP_R, SKIP_Y), (xb - SKIP_R, SKIP_Y), (xb, SKIP_Y),
         (xb, SKIP_Y - SKIP_R)]
    C = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    cv.add_patch(PathPatch(MPath(V, C), fc="none", ec=MUTED, lw=0.6, capstyle="round", zorder=5))
    flow_arrow((xb, SKIP_Y - SKIP_R), (xb, YTR + 0.25), color=MUTED, lw=0.6, head=3.2)
    cv.add_patch(Circle((xa, YTR), 0.38, fc=LINE, ec="none", zorder=7))


xb = NX0 + FW
for k in range(int(float(N_BLOCKS))):
    x0 = xb + BLK_GAP
    flow_arrow((xb, YTR), (x0, YTR))
    round_box(cv, x0, YTR - 6.0, BLK_W, 12.0, fc="white", ec=EDGE, radius=1.0)
    nn_glyph(cv, x0 + 2.4, YTR - 3.9, BLK_W - 4.8, 7.8, layers=(4, 4), **NODE)
    skip_connection(x0 - SKIP_OUT, x0 + BLK_W + SKIP_IN)
    xb = x0 + BLK_W
flow_arrow((xb, YTR), (XO - 0.9, YTR))
node_column(XO, YTR, 4, 2.6, fc="#B3B8BF")
txt(LX, YTR, r"$h_{f,i}$", fs=FS_EQ)
txt(NX0, YTR - 9.3, "Trunk", fs=FS_TITLE)
txt(NX0 + 11.0, YTR - 9.3, f"{N_BLOCKS} gated residual blocks of width {W_TR}", color=MUTED)

# --- product node, network output and loss
PX, PR = 104.0, 1.9
RX0, RX1 = 112.0, 176.0
RXC = 0.5 * (RX0 + RX1)
flow_arrow((LX + 7.5, YBR), (PX - PR, YBR))
path_arrow([(LX + 7.5, YTR), (PX, YTR), (PX, YBR + PR)])
cv.add_patch(Circle((PX, YBR), PR, fc="white", ec=LINE, lw=0.8, zorder=7))
cv.add_patch(Circle((PX, YBR), 0.42, fc=LINE, ec="none", zorder=8))
flow_arrow((PX + PR, YBR), (RX0, YBR))
round_box(cv, RX0, YBR - 7.0, RX1 - RX0, 14.0, fc=NET_FC, ec=EDGE)
eq(cv, RXC, YBR, F_NET, ha="center", zorder=6)
round_box(cv, RX0, YTR - 6.0, RX1 - RX0, 12.0, fc=PLAN_FC, ec=PLAN_EC)
eq(cv, RXC, YTR, F_LOSS, ha="center", zorder=6)
flow_arrow((RXC - 16.0, YBR + 7.0), (RXC - 16.0, YTR - 6.0))
txt(RXC - 13.5, 0.5 * (YBR + 7.0 + YTR - 6.0), r"field $\hat{q}_f$ of the window ($\mathsfbf{b}$)")

# ================================================================================================================
# b  the anatomy of one window (flow I6)
# ================================================================================================================
title("b", YB0, "Anatomy of one window")
X1, X2, X3 = 24.0, 62.0, 100.0            # centres of the three boxes; X1 is t_k and X3 the time shown
CUBE = 27.0
Y_EQ = YB0 + 9.0
Y_CUBE = YB0 + 12.0
Y_CB = Y_CUBE + CUBE                      # lower edge of the boxes
MM_PER_T = (X3 - X1) / (T_SHOW - T_K)


def xt(t):
    """Page position of a time on the axis of the window."""
    return X1 + (t - T_K) * MM_PER_T


X_K1, X_END = xt(T_K1), xt(T_END)

# --- the ansatz above the boxes, term by term
for x, tex in ((X1, F_A), (X2, F_INC), (X3, F_PRED), (0.5 * (X1 + X2), "+"), (0.5 * (X2 + X3), "=")):
    eq(cv, x, Y_EQ, tex, ha="center")

# --- the three cut-away boxes: temperature on one scale that holds every value drawn (the limits and ticks of the
# states handed over in Fig. 1c), each with its instant
surf = SB[SB.element == "surface"]
BOX = tuple((float(surf[a].min()), float(surf[a].max())) for a in "xyz")
TH_NORM, TH_TICKS = Normalize(-1.6, 1.6), [-1.5, 0, 1.5]
TH_RANGE = surf.groupby("part")["value"].agg(["min", "max"])
assert TH_NORM.vmin <= TH_RANGE["min"].min() and TH_RANGE["max"].max() <= TH_NORM.vmax, TH_RANGE   # no colour clipped
MODE = r3.settings("small", edge_lw=0.5)
for x, part, when in ((X1, "handed_over", r"at $t_k$"), (X2, "increment", r"at $t$"), (X3, "prediction", r"at $t$")):
    patches = r3.table_to_patches(surf[surf.part == part])
    r3.cutaway_box(fig, (x - CUBE / 2, Y_CUBE, CUBE, CUBE), patches, BOX, cut=0.5, cmap=CMAP_TEMPERATURE,
                   norm=TH_NORM, mode=MODE)
    txt(x - 2.6, Y_CB + 0.9, when, ha="right")
CBX = X3 + CUBE / 2 + 5.0
r3.colorbar(fig, CMAP_TEMPERATURE, TH_NORM, (CBX, Y_CUBE + 6.5, 1.6, CUBE - 10.0), FIELD_SYMBOL["th"],
            orientation="vertical", ticks=TH_TICKS, label_on="top")
# what the boxes show, and the pressure, which has no handed-over part
FLOW_B, RE_B = str(SB.flow.iloc[0]), float(SB.Re.iloc[0])
assert set(SB.flow) == {FLOW_B} and set(SB.Re) == {RE_B} and set(surf.field) == {"th"}
NX, NW = 130.0, 46.0
txt(NX, Y_CUBE + 2.6, rf"{FIELD_LABEL['th']}, flow {flow_label(FLOW_B)}, $\mathrm{{Re}}$ = {RE_B:g}")
round_box(cv, NX, Y_CUBE + 7.5, NW, 15.5, fc=NET_FC, ec=EDGE)
txt(NX + NW / 2, Y_CUBE + 11.0, "Pressure, free at the hand-off", ha="center")
eq(cv, NX + NW / 2, Y_CUBE + 18.0, F_PRESSURE, ha="center", zorder=6)

# --- the time axis of the window: gate, training interval, warm start
Y_G1 = Y_CB + 11.5                        # gate = 1
Y_G0 = Y_G1 + 16.5                        # gate = 0, the axis of the window time
Y_TI = Y_G0 + 7.6                         # bracket of the training interval
Y_S0, S_H = Y_G0 + 10.2, 4.6              # window strip
X_L, X_R = 1.0, 177.0                     # ends of the strip (windows k - 1 and k + 1 continue beyond)
cv.add_patch(Polygon([(X1, Y_G0), (X_END, Y_G0), (X_END, Y_G1)], closed=True, fc=WANO_PALE, ec="none", zorder=1))
cv.plot([X1, X_END], [Y_G0, Y_G1], color=WANO, lw=1.3, zorder=5, solid_capstyle="round")
cv.plot([X1, X_END], [Y_G0, Y_G0], color=INK, lw=0.6, zorder=4)            # window time axis
cv.plot([X_END, X_END], [Y_G0, Y_G1], color=INK, lw=0.6, zorder=4)          # gate axis
TAU_X = {tau: X1 + 0.5 * (tau + 1.0) * (X_END - X1) for tau in (-1.0, 0.0, 1.0)}
for tau, lab in ((-1.0, "−1"), (0.0, "0"), (1.0, "1")):
    cv.plot([TAU_X[tau]] * 2, [Y_G0, Y_G0 + 1.0], color=INK, lw=0.6, zorder=4)
    txt(TAU_X[tau], Y_G0 + 1.5, lab, ha="center", va="top")
txt(0.5 * (TAU_X[-1.0] + TAU_X[0.0]), Y_G0 + 3.0, r"Window time $\tau$", fs=FS_LABEL, ha="center")
for phi, lab in ((0.0, "0"), (1.0, "1")):
    y = Y_G0 + phi * (Y_G1 - Y_G0)
    cv.plot([X_END, X_END + 1.0], [y, y], color=INK, lw=0.6, zorder=4)
    txt(X_END + 2.6, y, lab, va="center")
txt(X_END + 7.6, 0.5 * (Y_G0 + Y_G1), r"Gate $\phi$", fs=FS_LABEL, rotation=90, ha="center")
eq(cv, 0.5 * (X_K1 + X_END) - 9.0, Y_G0 - 5.6, F_GATE, ha="center", zorder=6)
# the two instants of the boxes
Y_PHI = Y_G0 + PHI_SHOW * (Y_G1 - Y_G0)
DASH = (0, (2.2, 1.6))
cv.plot([X1, X1], [Y_CB + 0.6, Y_G0], color=LINE, lw=0.6, ls=DASH, zorder=3)
cv.plot([X3, X3], [Y_CB + 0.6, Y_S0], color=LINE, lw=0.6, ls=DASH, zorder=3)
cv.plot([X1], [Y_G0], "o", ms=4.0, mfc=WANO_DARK, mec="white", mew=0.6, zorder=8)
cv.plot([X3], [Y_PHI], "o", ms=4.0, mfc=WANO_DARK, mec="white", mew=0.6, zorder=8)
txt(X3 - 1.8, Y_PHI - 2.4, rf"$\phi$ = {PHI_SHOW:.2f}", ha="right", color=WANO_DARK)

# the training interval of window k: from t_k past the cut t_k+1
cv.plot([X1, X_END], [Y_TI, Y_TI], color=WANO_DARK, lw=0.7, zorder=4)
for x in (X1, X_END):
    cv.plot([x, x], [Y_TI - 1.0, Y_TI + 1.0], color=WANO_DARK, lw=0.7, zorder=4)
txt(0.5 * (X1 + X3), Y_TI, r"training interval of window $k$", ha="center", color=WANO_DARK, z=7,
    bbox=dict(fc="white", ec="none", pad=1.6))

# windows k - 1, k and k + 1; window k + 1 starts at t_k+1, where window k still trains (overlap)
FADE = 3.5


def strip(x0, x1, fc, label, color, fade=None, label_span=None):
    cv.add_patch(Rectangle((x0, Y_S0), x1 - x0, S_H, fc=fc, ec="none", zorder=3))
    if fade:                                      # the window continues beyond the stretch shown
        n = 56
        for i in range(n):                        # nested bands from the window colour to white, no seams
            d = FADE * (1.0 - i / n)
            xa = x0 if fade == "left" else x1 - d
            cv.add_patch(Rectangle((xa, Y_S0 - 0.05), d, S_H + 0.1, fc=blend(fc, (i + 1) / n), ec="none",
                                   zorder=3.2))
    a, b = label_span or (x0, x1)
    return txt(0.5 * (a + b), Y_S0 + S_H / 2, label, ha="center", va="center_baseline", color=color, z=7)


strip(X_L, X1, WANO_LIGHT, r"window $k-1$", INK, fade="left", label_span=(X_L + FADE, X1))
strip(X1, X_K1, WANO, r"window $k$", "white")
strip(X_K1, X_R, WANO_LIGHT, r"window $k+1$", INK, fade="right", label_span=(X_END, X_R - FADE))
cv.add_patch(Rectangle((X_K1 - 0.1, Y_S0 + S_H / 2), X_END - X_K1 + 0.1, S_H / 2, fc=WANO, ec="none", zorder=3.4))
cv.plot([X1, X1], [Y_S0, Y_S0 + S_H], color="white", lw=0.8, zorder=4)
cv.plot([X_K1, X_K1], [Y_S0, Y_S0 + S_H / 2], color="white", lw=0.8, zorder=4, solid_capstyle="butt")
Y_T = Y_S0 + S_H
for x, lab, ha, dx in ((X1, r"$t_k$", "center", 0.0), (X3, r"$t$", "center", 0.0), (X_K1, r"$t_{k+1}$", "center", 0.0),
                       (X_END, rf"$t_{{k+1}}+{OVERLAP:g}\,(t_{{k+1}}-t_k)$", "left", -1.0)):
    cv.plot([x, x], [Y_T, Y_T + 1.0], color=INK, lw=0.6, zorder=4)
    txt(x + dx, Y_T + 1.5, lab, ha=ha, va="top")
txt(0.5 * (X_K1 + X_END) + 0.4, Y_T + 1.5, "overlap", ha="center", va="top", color=WANO_DARK)

# warm start: the network of window k starts from the weights of window k - 1
GW, GH = DEEPONET_GLYPH_MM                # network pictogram (deeponet_glyph), the same in Fig. 1c
G_PREV = SINGLE_DARK                      # the network of window k - 1, already trained
g0 = deeponet_glyph(cv, X_L + 0.6, Y_G1, GW, GH, color=G_PREV)
g1 = deeponet_glyph(cv, X1 + 3.0, Y_G1, GW, GH, color=WANO)


def carried_over(p0, p1, rise, color=WANO_DARK, lw=0.9, head=(2.3, 1.2)):
    """Dashed arc from p0 to p1 that rises by `rise` mm, ending in a slim solid head at p1. A white casing breaks
    the lines that the arc crosses."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    c = 0.5 * (p0 + p1) - np.array([0.0, 2.0 * rise])                  # control point (y downward)
    s = np.linspace(0.0, 1.0, 200)[:, None]
    P = (1 - s) ** 2 * p0 + 2 * s * (1 - s) * c + s ** 2 * p1
    d = p1 - c
    d = d / np.hypot(*d)                                               # direction at the end
    n = np.array([-d[1], d[0]])
    base = p1 - head[0] * d
    keep = np.hypot(*(P - p1).T) >= head[0] - 0.05
    P = np.vstack([P[keep], base])
    cv.plot(P[:, 0], P[:, 1], color="white", lw=3.2, zorder=3.5, solid_capstyle="butt")
    cv.plot(P[:, 0], P[:, 1], color=color, lw=lw, ls=(0, (3, 2)), zorder=6, dash_capstyle="round")
    cv.add_patch(Polygon([p1, base + 0.5 * head[1] * n, base - 0.5 * head[1] * n], closed=True, fc=color, ec=color,
                         lw=0.3, joinstyle="miter", zorder=6.1))


Y_ARC = Y_G1 - 1.5                         # the arc ends clear of the nodes
carried_over((g0["top"][0], Y_ARC), (g1["top"][0], Y_ARC), rise=3.6)
txt(X1 + 2.4, Y_CB + 4.3, "weights carried over", color=WANO_DARK)

# ================================================================================================================
# c  the plan before training
# ================================================================================================================
title("c", YC0, "Plan before training")
LX0, LX1, CX0, CX1 = 9.0, 84.0, 92.0, 171.0           # left and right column
QB0, QB1 = YC0 + 6.5, YC0 + 15.0
round_box(cv, LX0, QB0, CX1 - LX0, QB1 - QB0, fc=NET_FC, ec=EDGE)
tt = np.linspace(0, 1, 200)
for i, c in enumerate(RE_SHADES):                      # sensor records at the four training Re (pictogram)
    v = 0.2 * i + 0.35 * np.sin(2 * np.pi * (1.3 * tt + 0.08 * i)) * np.exp(-0.6 * tt) + 0.5 * tt
    curve(LX0 + 2.0, QB0 + 1.5, 13.0, QB1 - QB0 - 3.0, tt, v, vmin=-0.4, vmax=1.4, color=c, lw=0.8)
txt(LX0 + 18.0, 0.5 * (QB0 + QB1), r"Sensor records $q(t)$ at the four training $\mathrm{Re}$ and their rate of "
    r"change $M(t)$", fs=FS_TITLE)

ROW_Y = (YC0 + 19.0, YC0 + 40.0, YC0 + 61.0)
ROW_H = (17.0, 17.0, 19.0)
ROW_END = tuple(y + h for y, h in zip(ROW_Y, ROW_H))
IC_W = 12.5                                            # pictogram width
TX = IC_W + 5.0                                        # text indent inside a box with a pictogram


def plan_box(x0, x1, row, name, tex, icon=True, size=FS_EQ):
    """A box of the plan: its name, its formula (tex, or a function that sets it at the given point; size in pt)
    and the area of its pictogram (x, y, w, h)."""
    y0, h = ROW_Y[row], ROW_H[row]
    round_box(cv, x0, y0, x1 - x0, h, fc=PLAN_FC, ec=PLAN_EC)
    xt_ = x0 + (TX if icon else 3.0)
    txt(xt_, y0 + 3.3, name, fs=FS_TITLE)
    yf = y0 + 5.8 + 0.5 * (h - 5.8) - 0.6
    if callable(tex):
        tex(xt_, yf)
    else:
        eq(cv, xt_, yf, tex, size=size, zorder=6)
    return (x0 + 2.2, y0 + 2.6, IC_W, h - 5.2)


def cumulative_load(x, y):
    """C(t), the integral of the load density, set in pieces: the integral sign one size up, with its limits."""
    yb = y + 0.95                                          # baseline of the line (the fraction bar is at y)
    t = eq(cv, x, yb, F_C_LEFT, va="baseline", zorder=6)
    x += mm_width(t) + 0.3
    t = eq(cv, x, y - 0.1, r"\int", size=18.5, va="center", zorder=6)
    w = mm_width(t)
    eq(cv, x + w - 0.2, y - 3.6, "t", size=FS_MIN, va="center", zorder=6)
    eq(cv, x + 0.45 * w, y + 3.7, "0", size=FS_MIN, va="center", zorder=6)
    eq(cv, x + w + 1.1, yb, F_C_RIGHT, va="baseline", zorder=6)


t = np.linspace(0, 1, 400)
# --- left column: whether to split and into how many windows
ib = plan_box(LX0, LX1, 0, "Target size", F_TARGET)
qa = 0.3 + 0.8 * t + 0.15 * np.sin(2 * np.pi * 2.2 * t)
X, Y = curve(*ib, t, qa, vmin=0.1, vmax=1.25)
cv.fill_between(X, Y, Y[0], color=WANO_LIGHT, lw=0, zorder=2)
cv.plot([X[0], X[-1]], [Y[0], Y[0]], color=WANO_DARK, lw=0.7, ls=(0, (1.6, 1.0)), zorder=4)

ib = plan_box(LX0, LX1, 1, "Sensor index", F_SIGMA)
x0_, y0_, w_, h_ = ib
cv.add_patch(Rectangle((x0_, y0_ + 2.2), w_, 2.6, fc=SINGLE, ec="none", zorder=3))
cv.add_patch(Rectangle((x0_, y0_ + 7.0), w_ / 2 - 0.35, 2.6, fc=WANO, ec="none", zorder=3))
cv.add_patch(Rectangle((x0_ + w_ / 2 + 0.35, y0_ + 7.0), w_ / 2 - 0.35, 2.6, fc=WANO_LIGHT, ec="none", zorder=3))

WX0 = LX0 + 12.0                                       # the decision to split rests on sigma1 alone
ib = plan_box(WX0, LX1, 2, "Window count", F_N)
x0_, y0_, w_, h_ = ib
sg = np.linspace(0, 2.5, 600)
nn = np.clip(np.round(float(COEF) * sg), float(N_MIN), float(N_MAX))
cv.add_patch(Rectangle((x0_, y0_), w_ * float(THR) / 2.5, h_, fc="#DDE0E4", ec="none", zorder=2))
curve(x0_, y0_, w_, h_, sg / 2.5, nn, vmin=0, vmax=float(N_MAX), color=WANO, lw=1.1)
cv.plot([x0_, x0_ + w_], [y0_ + h_, y0_ + h_], color=INK, lw=0.6, zorder=4)


# --- right column: where to cut (the pictograms share one schematic rate of change)
def bursts(s):
    return 0.18 + 1.4 * np.exp(-0.5 * ((s - 0.2) / 0.025) ** 2) + 0.9 * np.exp(-0.5 * ((s - 0.55) / 0.04) ** 2) \
        + 1.8 * np.exp(-0.5 * ((s - 0.82) / 0.02) ** 2)


Mt = bursts(t)
load = 1 + Mt / Mt.mean()
Ct = np.concatenate([[0], np.cumsum(0.5 * (load[1:] + load[:-1]) * np.diff(t))])
N_ICON = 7
cuts = np.interp(np.arange(N_ICON + 1) * Ct[-1] / N_ICON, Ct, t)

ib = plan_box(CX0, CX1, 0, "Load density", F_LOAD)
x0_, y0_, w_, h_ = ib
X, Y = curve(*ib, t, load, vmin=0, vmax=load.max())
y_one = y0_ + h_ - 1.0 / load.max() * h_
cv.fill_between(X, Y, y_one, color=WANO_LIGHT, lw=0, zorder=2)             # share of the sensed change
cv.fill_between(X, y_one, y0_ + h_, color="#D5D8DC", lw=0, zorder=2)        # share of the elapsed time

ib = plan_box(CX0, CX1, 1, "Cumulative load", cumulative_load)
x0_, y0_, w_, h_ = ib
X, Y = curve(*ib, t, Ct, vmin=0, vmax=Ct[-1])
for k in range(1, N_ICON):
    yk = y0_ + h_ - k / N_ICON * h_
    xk = x0_ + cuts[k] * w_
    cv.plot([x0_, xk], [yk, yk], color=WANO_LIGHT, lw=0.6, zorder=3)
    cv.plot([xk, xk], [yk, y0_ + h_], color=WANO, lw=0.6, zorder=3)

plan_box(CX0, CX1, 2, r"Equal-load cuts $t_k$ that minimize", F_J, icon=False, size=FS_EQ - 0.5)   # the longest

# --- connectors: the sensor index decides between the single network and the split chain
CXL, CXR = 0.5 * (WX0 + LX1), 0.5 * (CX0 + CX1)
for cx in (CXL, CXR):
    flow_arrow((cx, QB1), (cx, ROW_Y[0]))
    for i in range(2):
        flow_arrow((cx, ROW_END[i]), (cx, ROW_Y[i + 1]))
Y_N = ROW_Y[2] + 0.5 * ROW_H[2]
flow_arrow((LX1, Y_N), (CX0, Y_N))
txt(0.5 * (LX1 + CX0), Y_N - 1.2, "$N$", fs=FS_EQ, ha="center", va="bottom")

# --- outcomes
OB0, OBH = ROW_END[2] + 4.0, 8.5
round_box(cv, LX0, OB0, LX1 - LX0, OBH, fc="#E9EBEE", ec=SINGLE_DARK)
round_box(cv, CX0, OB0, CX1 - CX0, OBH, fc=PLAN_FC, ec=WANO)
flow_arrow((0.5 * (LX0 + WX0), ROW_END[1]), (0.5 * (LX0 + WX0), OB0))     # from the sensor index, past the count
flow_arrow((CXR, ROW_END[2]), (CXR, OB0))
cv.add_patch(Rectangle((LX0 + 2.2, OB0 + OBH / 2 - 1.5), IC_W, 3.0, fc=SINGLE, ec="none", zorder=3))
txt(LX0 + TX, OB0 + OBH / 2, rf"$\sigma_1$ < {THR}: single network", fs=FS_TITLE)
for k in range(N_ICON):
    cv.add_patch(Rectangle((CX0 + 2.2 + cuts[k] * IC_W, OB0 + OBH / 2 - 1.5), (cuts[k + 1] - cuts[k]) * IC_W, 3.0,
                           fc=WANO if k % 2 == 0 else WANO_LIGHT, ec="white", lw=0.5, zorder=3))
txt(CX0 + TX, OB0 + OBH / 2, rf"$\sigma_1$ ≥ {THR}: split chain at the cuts $t_k$", fs=FS_TITLE)


# --- median computing times over the benchmark flows
def bracket(x, y0, y1, side, label):
    """Bracket along the boxes it times, with its label written along it (reading upward)."""
    d = 1.0 if side == "left" else -1.0
    cv.plot([x + d, x, x, x + d], [y0, y0, y1, y1], color=MUTED, lw=0.6, zorder=3)
    txt(x - 2.0 * d, 0.5 * (y0 + y1), label, ha="center", va="center", rotation=90)


bracket(LX0 - 3.0, ROW_Y[0], ROW_END[2], "left", f"Computing time, median {MS_SIGMA:g} ms")
bracket(CX1 + 3.0, ROW_Y[0], ROW_END[2], "right", f"Computing time, median {MS_CUTS:g} ms")

print("panel b: t_k %.4f, t %.4g, t_k+1 %.4g, training interval ends %.4f, phi %.3f" % (T_K, T_SHOW, T_K1, T_END,
                                                                                       PHI_SHOW))
print("panel b: temperature drawn %.2f to %.2f on the scale %.1f to %.1f; product node %.2f mm clear of the output "
      "nodes" % (TH_RANGE["min"].min(), TH_RANGE["max"].max(), TH_NORM.vmin, TH_NORM.vmax, min(g0["clear"],
                                                                                          g1["clear"])))
print("panel c: medians %.1f ms and %.1f ms over %d flows; bottom of the content at %.1f mm of %.0f"
      % (MS_SIGMA, MS_CUTS, N_FLOWS_TIMED, OB0 + OBH, H_MM))
for p in save(fig, "Fig9"):
    print(p)
