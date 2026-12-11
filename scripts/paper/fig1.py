"""Fig. 1 - Sparse sensor records plan the time windows before training (overview on flow I6).

Drawn only from source_data/Fig1_a.csv.gz, Fig1_b.csv, Fig1_c.csv.gz and Fig1_d.csv.gz. 180 mm wide, read from top
to bottom:
  a  inputs: the governing equations, the nine Re of the flow (4 training, 5 test), the 64 sensors in a 3D render of
     the flow at t = 0 (temperature on the far faces, streamlines of the initial velocity, the ringed sensor) and
     the records of the ringed sensor (w, p, theta) at the 4 training Re with the six switches
  b  the plan before training in three columns: whether to split (the sensor index sigma1 and its value for this
     flow), how many windows (the count rule N and its step curve with the flow marked) and where to cut (the load
     density with the equal-load cuts and the 12 windows)
  c  windowed training with warm start: the horizon with the 12 windows, and three consecutive windows drawn large.
     Each window is one PI-DeepONet (deeponet_glyph, the pictogram of Fig. 9b: branch network above trunk network,
     joined in a product node), the
     dashed arcs carry the weights to the next network, and at each cut the state handed over is drawn twice, as the
     end state of one window and the initial state of the next (the split chain's own prediction at that cut:
     temperature on the far faces, streamlines coloured by speed). A black arrow leads each initial state into the
     network of its window
  d  outputs: velocity (streamlines coloured by speed), pressure and temperature (box with the near octant cut away)
     predicted by the split chain at the middle test Re and t = T, and the relative errors at t = T of the split
     chain and of the single network at equal GPU time
The windows drawn large in c are the fifth to seventh of the 12, around the window that Fig. 9b takes apart. Their
widths are set by the drawing (networks and cubes), not by their lengths. The two time axes of a and b share one
extent, so the switch markers of the sensor records stand above those of the load density.

    python scripts/paper/fig1.py        # Fig1 in $WANO_FIGURE_DIR, formats from $WANO_FIGURE_FORMATS
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import *  # noqa: E402,F401,F403
from wano_style import source  # noqa: E402
import render3d as r3  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

warnings.filterwarnings("ignore", message="Glyph .* missing from font")

# ------------------------------------------------------------------------------------------------ source data
A_ = source("Fig1_a")
B_ = source("Fig1_b")
C_ = source("Fig1_c")
D_ = source("Fig1_d")


def el(df, name):
    return df[df.element == name]


def one(df, name, col="value"):
    return float(el(df, name)[col].iloc[0])


def faces_of(df):
    """{face: 2D array [i, j]} of a long face table."""
    out = {}
    for f, g in df.groupby("face"):
        n = int(g.i.max()) + 1
        a = np.full((n, n), np.nan)
        a[g.i.astype(int).values, g.j.astype(int).values] = g.value.values
        out[f] = a
    return out


def lines_of(df):
    return [(g[["x", "y", "z"]].to_numpy(float), g.value.to_numpy(float)) for _, g in df.groupby("line", sort=True)]


FLOW = str(B_[B_.element == "sigma1"].flow.iloc[0])
T_END = one(B_, "T")
SIG = one(B_, "sigma1")
N_WIN = int(one(B_, "N"))
THR = one(B_, "threshold")
I_TS = el(B_, "target_size")
I0T = float(I_TS[(I_TS.a == 0) & (I_TS.b == T_END)].value.iloc[0])
I0H = float(I_TS[(I_TS.a == 0) & (I_TS.b == T_END / 2)].value.iloc[0])
IHT = float(I_TS[(I_TS.a == T_END / 2) & (I_TS.b == T_END)].value.iloc[0])
assert abs(I0T / (0.5 * (I0H + IHT)) - SIG) < 1e-5 and N_WIN == int(np.clip(round(10 * SIG), 4, 20))
CUTS = el(C_, "cut_wano").sort_values("k").t.to_numpy(float)
assert len(CUTS) == N_WIN + 1 and np.allclose(CUTS, el(B_, "cut_wano").sort_values("k").t.to_numpy(float))
SWITCH = el(A_, "switch").t.to_numpy(float)
assert np.allclose(SWITCH, el(C_, "switch").t.to_numpy(float))
MS_SIG = one(B_, "planning_ms_sigma1_median")
MS_CUT = one(B_, "planning_ms_cuts_median")
N_SENS = len(el(A_, "sensor"))
MAG = el(C_, "magnified_window").sort_values("k")
K_MAG = [int(k) for k in MAG.k]                    # the three windows drawn large (counted from 0)
HAND = el(C_, "handoff").sort_values("k")
assert len(K_MAG) == 3 and [int(k) for k in HAND.k] == K_MAG[1:] and np.all(HAND.value == 0.0)
RENDER_D = el(D_, "render").iloc[0]
RE_D = float(RENDER_D.Re)
assert float(RENDER_D.t) == T_END and float(el(C_, "render").Re.iloc[0]) == RE_D
ERR_T = el(D_, "error_at_T").set_index(["method", "field"]).value

# ------------------------------------------------------------------------------------------------ canvas
H_MM = 235.0
fig = new_figure(H_MM)
cv = canvas_mm(fig)

GUIDE = "#C4C8CE"
RE_SHADES = ("#B3B8BF", "#8C939D", "#5F6670", "#1F2329")       # the 4 training Re, low to high
SW_GUIDE = "#EFC3A3"            # pale orange guide lines at the switches
STREAM_GREY = "#8C939D"         # streamlines of the initial velocity in a
BOX = r3.cube(2 * np.pi)
TH_NORM, TH_TICKS = Normalize(-0.8, 0.8), [-0.8, 0, 0.8]      # temperature at t = 0 (a) and at t = T (d)
X1 = 6.5                        # left edge of the panel titles and of the first column
TX0, TW = 133.0, 44.0           # the time axes of a (sensor records) and b (load density): one extent for both
MS_SWITCH_AXIS = 3.2            # switch markers on these two axes (pt): the pairs 0.8 and 1.1 mm apart stay distinct


def txt(x, y, s, size=FS_TEXT, **kw):
    """Text on the canvas at (x, y) mm, baseline anchored."""
    kw.setdefault("ha", "left")
    kw.setdefault("va", "baseline")
    kw.setdefault("color", INK)
    return cv.text(x, y, s, fontsize=size, **kw)


def header(letter, y, title):
    """Panel letter and title (FS_TITLE) on one line."""
    panel_letter(fig, letter, 0.8, y, zorder=40)
    txt(X1, y + 3.05, title, size=FS_TITLE)


def tidy(ax, xticks=None, yticks=None):
    ax.tick_params(length=2.6, pad=2.0)
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.patch.set_alpha(0)


def math_baseline_mm(t):
    """Height (mm from the top of the figure) of the baseline of the main line of a formula set by eq()."""
    renderer = fig.canvas.get_renderer()
    _, _, descent = renderer.get_text_width_height_descent(t.get_text(), t.get_fontproperties(), ismath=True)
    return H_MM - (t.get_window_extent(renderer).y0 + descent) / fig.dpi / MM


def switch_marks(x_of_t, y, size=4.2):
    """Orange down-triangles at the six switches, at height y (mm) of the canvas."""
    cv.plot([x_of_t(tc) for tc in SWITCH], [y] * len(SWITCH), ls="none", marker="v", ms=size, mfc=EVENT_ORANGE,
            mec="white", mew=0.4, zorder=8, clip_on=False)


# ================================================================================================ a  inputs
YA = 0.0
header("a", YA, "Inputs")
SUB_A = YA + 9.6                                   # baselines of the three column headings

# --- governing equations and the Reynolds numbers ------------------------------------------------------------------
txt(X1, SUB_A, "Governing equations")
eq(fig, X1, YA + 12.4, [
    r"\nabla\cdot\mathbf{u}=0",
    r"\partial_t\mathbf{u}+(\mathbf{u}\cdot\nabla)\,\mathbf{u}=-\nabla p+\frac{1}{\mathrm{Re}}\,\nabla^{2}\mathbf{u}"
    r"+\mathrm{Ri}\,\theta\,\mathbf{e}+\mathbf{f}",
    r"\partial_t\theta+\mathbf{u}\cdot\nabla\theta+N_{\mathrm{B}}^{2}\,(\mathbf{u}\cdot\mathbf{e})="
    r"\frac{1}{\mathrm{Re}\,\mathrm{Pr}}\,\nabla^{2}\theta+Q"], size=FS_EQ - 0.5, gap_mm=1.2)

re_tab = el(A_, "Re").sort_values("Re")
RX0, RX1, RY = 23.0, 59.0, YA + 42.4
lr0, lr1 = np.log(re_tab.Re.min()), np.log(re_tab.Re.max())


def re_x(r):
    return RX0 + (np.log(r) - lr0) / (lr1 - lr0) * (RX1 - RX0)


cv.plot([RX0 - 1.8, RX1 + 1.8], [RY, RY], color=INK, lw=LW_MIN, solid_capstyle="butt", zorder=2)
i_tr = 0
for r, role in re_tab[["Re", "role"]].itertuples(index=False):
    if role == "training":
        cv.plot(re_x(r), RY, "o", ms=5.0, mfc=RE_SHADES[i_tr], mec=INK, mew=0.6, zorder=4)
        txt(re_x(r), RY - 2.6, f"{r:.0f}", ha="center")
        i_tr += 1
    else:
        cv.plot(re_x(r), RY, "o", ms=5.0, mfc="white", mec=INK, mew=0.6, zorder=4)
        txt(re_x(r), RY + 5.2, f"{r:.0f}", ha="center")
txt(X1, RY - 2.6, "Training")
txt(X1, RY + 1.0, r"$\mathrm{Re}$")
txt(X1, RY + 5.2, "Test")

# --- 3D render of the flow at t = 0 with the sensors ------------------------------------------------------------------
RA = (70.0, YA + 11.2, 40.0, 33.0)
txt(RA[0] + RA[2] / 2, SUB_A, rf"Flow {flow_label(FLOW)} at $t$ = 0, {N_SENS} sensors", ha="center")
ax3 = r3.axes3d(fig, RA, BOX)
LIGHT_A = 0.3                                   # faces blended toward white so that the sensors read
r3.box_faces(ax3, faces_of(el(A_, "face_theta_t0")), cmap=CMAP_TEMPERATURE, norm=TH_NORM, lighten=LIGHT_A)
r3.draw_streamlines(ax3, lines_of(el(A_, "streamline_t0")), color=STREAM_GREY, lw=0.6, halo=0.0)
sens = el(A_, "sensor")
r3.sensors(ax3, sens[["x", "y", "z"]].to_numpy(float), size=8.0)
ring = sens[sens.role == "ringed"].iloc[0]
for lw_, col_ in ((2.2, "white"), (1.0, INK)):                  # black ring with a white halo
    ax3.scatter([ring.x], [ring.y], [ring.z], s=70, facecolors="none", edgecolors=col_, linewidths=lw_,
                depthshade=False, zorder=7)
r3.finish(ax3)
r3.colorbar_below(fig, RA, CMAP_TEMPERATURE, TH_NORM, FIELD_SYMBOL["th"], ticks=TH_TICKS, lighten=LIGHT_A,
                  frac=0.5, shift=2.0, gap=0.6)

# --- records of the ringed sensor at the 4 training Re -------------------------------------------------------------
ser = el(A_, "sensor_series")
re_train = sorted(ser.Re.unique())
SX0, SW = TX0, TW
S_H, S_GAP = 8.8, 2.2
S_Y = [YA + 14.0 + k * (S_H + S_GAP) for k in range(3)]
txt(SX0 + SW / 2, SUB_A, "Records of the ringed sensor", ha="center")
series_axes = []
for k, (f, y0) in enumerate(zip(("w", "p", "th"), S_Y)):
    ax = axes_mm(fig, SX0, y0, SW, S_H)
    for tc in SWITCH:
        ax.axvline(tc, color=SW_GUIDE, lw=LW_MIN, zorder=0.6)
    for c, r in zip(RE_SHADES, re_train):
        d = ser[(ser.field == f) & (ser.Re == r)].sort_values("t")
        ax.plot(d.t, d.value, color=c, lw=0.9, solid_joinstyle="round", zorder=3)
    ax.set_xlim(0, T_END)
    v = ser[ser.field == f].value
    pad = 0.08 * (v.max() - v.min())
    lo, hi = v.min() - pad, v.max() + pad
    ax.set_ylim(lo, hi)
    yt = [y for y in mticker.MaxNLocator(3, steps=[1, 2, 5, 10]).tick_values(lo, hi) if lo <= y <= hi]
    ax.set_yticks(yt[::2] if len(yt) > 2 else yt)            # at most two labels on an 8.8 mm axis
    ax.yaxis.set_major_formatter(signed)
    tidy(ax, xticks=[0, 10, 20, 30, 40])
    if k < 2:
        ax.set_xticklabels([])
    ax.set_ylabel({"w": "$w$", "p": "$p$", "th": r"$\theta$"}[f], labelpad=3.0, rotation=0, va="center", ha="right")
    series_axes.append(ax)
fig.align_ylabels(series_axes)
ax.set_xlabel(r"Time $t$", labelpad=1.5)
switch_marks(lambda t: SX0 + t / T_END * SW, S_Y[0] - 1.4, size=MS_SWITCH_AXIS)

# ================================================================================================ b  the plan
YB = 56.0
header("b", YB, "Plan before training")
txt(WIDTH_MM - 2.0, YB + 3.05, rf"median computing time {MS_SIG:.1f} ms ($\sigma_1$) and {MS_CUT:.1f} ms (cuts)",
    ha="right")
SUB_B = YB + 9.8                     # baselines of the three column headings
B2X, B3X = 67.0, 121.0               # left edges of the second and third columns

# --- whether to split ---------------------------------------------------------------------------------------------
txt(X1, SUB_B, "Whether to split")
eq(fig, X1, YB + 18.0, r"\sigma_1=\frac{I(0,T)}{\frac{1}{2}\left[\,I(0,T/2)+I(T/2,T)\,\right]}")
f_i6 = eq(fig, X1 + 7.0, YB + 32.0,
          rf"\sigma_1=\frac{{{I0T:.2f}}}{{\frac{{1}}{{2}}\left({I0H:.2f}+{IHT:.2f}\right)}}={SIG:.2f}", color=WANO_DARK)
txt(X1, math_baseline_mm(f_i6), f"{flow_label(FLOW)}:")        # the label stands on the main line of the formula
txt(X1, YB + 43.6, rf"Split where $\sigma_1$ ≥ {THR:g}")

# --- how many windows ---------------------------------------------------------------------------------------------
txt(B2X, SUB_B, "How many windows")
eq(fig, B2X, YB + 16.0, r"N=\mathrm{clip}\left(\mathrm{round}(10\,\sigma_1),\;4,\;20\right)")
b2 = axes_mm(fig, B2X + 9.0, YB + 22.6, 38.0, 16.6)
XMAX2 = 2.5
assert THR == BAND_EDGES[0]
shade_bands(b2, 0, XMAX2)            # the bands: sigma1 < 0.8 gray, 0.8 <= sigma1 < 1.2 white, sigma1 >= 1.2 lavender
rule = el(B_, "N_rule").sort_values("a")
for a_, b_, n_ in rule[["a", "b", "value"]].itertuples(index=False):
    b2.plot([a_, min(b_, XMAX2)], [n_, n_], color=SINGLE_DARK if n_ == 1 else WANO, lw=LW_MAX,
            solid_capstyle="butt", zorder=3)
steps = rule[rule.value > 1][["a", "b", "value"]].to_numpy(float)
for (a0, b0, n0), (a1, b1_, n1) in zip(steps[:-1], steps[1:]):
    b2.plot([b0, b0], [n0, n1], color=WANO, lw=LW_MAX, zorder=3)
b2.plot([0, SIG], [N_WIN, N_WIN], color=WANO_DARK, lw=LW_MIN, ls=(0, (1.5, 1.2)), zorder=2)
b2.plot(SIG, N_WIN, "o", ms=5.0, mfc=WANO, mec="white", mew=0.6, zorder=5)
b2.text(SIG + 0.16, N_WIN - 1.2, flow_label(FLOW), ha="left", va="top", color=WANO_DARK)
b2.set_xlim(0, XMAX2)
b2.set_ylim(0, 22)
tidy(b2, xticks=[0, 0.8, 1.2, 2.0], yticks=[1, N_WIN, 20])
b2.set_xticklabels(["0", "0.8", "1.2", "2"])
b2.set_xlabel(r"Sensor index $\sigma_1$", labelpad=1.5)
b2.set_ylabel(r"$N$", labelpad=3.0, rotation=0, va="center", ha="right")

# --- where to cut ---------------------------------------------------------------------------------------------------
txt(B3X, SUB_B, "Where to cut")
eq(fig, B3X, YB + 16.0, r"\ell(t)=1+\frac{M(t)}{\langle M\rangle}")
cv.plot([B3X + 29.4] * 2, [YB + 14.3, YB + 17.5], color=WANO, lw=LW_MIN, solid_capstyle="butt", zorder=3)   # key
txt(B3X + 31.0, YB + 16.9, "equal-load cuts", color=WANO_DARK)
CX0, CW = TX0, TW
LD_Y, LD_H = YB + 24.0, 12.8
ld = el(B_, "load_density").sort_values("t")
b3 = axes_mm(fig, CX0, LD_Y, CW, LD_H)
for tc in CUTS[1:-1]:
    b3.axvline(tc, color=WANO, lw=LW_MIN, zorder=2)
b3.semilogy(ld.t, ld.value, color=INK, lw=0.9, zorder=3)
b3.set_ylim(0.8, 60)
b3.set_xlim(0, T_END)
tidy(b3, xticks=[0, 10, 20, 30, 40], yticks=[1, 10])
b3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
b3.yaxis.set_minor_locator(mticker.NullLocator())
b3.tick_params(axis="x", length=0, pad=10.5)
b3.spines["bottom"].set_visible(False)
b3.set_ylabel(r"$\ell(t)$", labelpad=3.0, rotation=0, va="center", ha="right")
b3.set_xlabel(r"Time $t$", labelpad=1.5)
switch_marks(lambda t: CX0 + t / T_END * CW, LD_Y - 1.4, size=MS_SWITCH_AXIS)
window_strip(cv, CX0 + CUTS / T_END * CW, y=LD_Y + LD_H + 0.3, h=2.6, sep_lw=0.6)

# ================================================================================================ c  training
YC = 106.0
header("c", YC, "Windowed training with warm start: one PI-DeepONet per window")

# --- the horizon with the 12 windows ---------------------------------------------------------------------------------
QX0, QX1 = 30.0, 150.0
QY, QH = YC + 10.6, 4.0


def qx(t):
    return QX0 + t / T_END * (QX1 - QX0)


window_strip(cv, qx(CUTS), y=QY, h=QH)
switch_marks(qx, QY - 1.6)
txt(QX0 - 1.8, QY + QH / 2, r"$t$ = 0", ha="right", va="center")
txt(QX1 + 1.8, QY + QH / 2, r"$t$ = $T$", ha="left", va="center")
m0, m1 = qx(CUTS[K_MAG[0]]), qx(CUTS[K_MAG[-1] + 1])                    # the stretch drawn large
cv.add_patch(Rectangle((m0, QY), m1 - m0, QH, fc="none", ec=INK, lw=LW_MAX, zorder=4))

# --- three consecutive windows: networks, weights, states handed over ----------------------------------------------
GW, GH = DEEPONET_GLYPH_MM           # network pictogram (deeponet_glyph), the same in Fig. 9b
CS = 20.0                            # cube
A_OUT = 2.0                          # gap from the output arrow of a network to the end state of its window
A_IN = 6.0                           # room of the black arrow from an initial state to the network of its window
EQW = 6.0                            # room of the "=" between the two copies of a state
ARC_LIFT = 1.0                       # the weight arcs start and end this far above the networks
ZX0 = X1                             # the split chain starts under the panel title and ends at ZX1
CY = YC + 47.0                       # center line of the split chain
STEP = GW + A_OUT + CS + EQW + CS + A_IN                                     # from one network to the next
gx = [ZX0 + i * STEP for i in range(3)]
ex = [x_ + GW + A_OUT + CS + EQW / 2 for x_ in gx[:2]]                        # the two cuts
ZX1 = gx[2] + GW
assert abs(ZX1 - 177.5) < 1e-9, ZX1
ZY, ZH = YC + 22.6, 4.6              # the three windows as a bar (enlarged, widths set by the drawing)
window_strip(cv, [ZX0, ex[0], ex[1], ZX1], y=ZY, h=ZH,
             number=[r"window $k-1$", r"window $k$", r"window $k+1$"])
for xa, xb in ((m0, ZX0), (m1, ZX1)):
    cv.plot([xa, xb], [QY + QH + 0.5, ZY - 0.5], color=GUIDE, lw=LW_MIN, solid_capstyle="round", zorder=1)
for x_, lab in zip(ex, (r"$t_k$", r"$t_{k+1}$")):
    txt(x_, ZY - 1.3, lab, size=FS_LABEL, ha="center")


def weight_arc(p0, p1, rise=9.0):
    """The dashed purple arc that carries the weights from one network to the next: a parabola from p0 to p1 that
    rises `rise` mm above them, dashed up to a solid arrow head (the dash pattern of warm_arrow, with a head that
    the dashes do not break up)."""
    ctrl = np.array([0.5 * (p0[0] + p1[0]), min(p0[1], p1[1]) - 2 * rise])
    s = np.linspace(0, 1, 400)[:, None]
    xy = (1 - s) ** 2 * np.asarray(p0, float) + 2 * s * (1 - s) * ctrl + s ** 2 * np.asarray(p1, float)
    to_end = np.hypot(*(xy - xy[-1]).T)                  # distance to the tip (mm)
    line = xy[to_end >= 1.9]
    cv.plot(line[:, 0], line[:, 1], color=WANO_DARK, lw=LW, ls=(0, (3, 2)), dash_capstyle="butt", zorder=6)
    arrow(cv, tuple(xy[to_end >= 1.7][-1]), tuple(xy[-1]), color=WANO_DARK, lw=LW, head=5.0)


glyphs = [deeponet_glyph(cv, x_, CY - GH / 2, GW, GH) for x_ in gx]
for g0, g1 in zip(glyphs[:-1], glyphs[1:]):
    weight_arc((g0["top"][0] + 1.5, g0["top"][1] - ARC_LIFT), (g1["top"][0] - 1.5, g1["top"][1] - ARC_LIFT))
    txt(0.5 * (g0["top"][0] + g1["top"][0]), CY - 11.4, "weights carried over", ha="center", color=WANO_DARK)

TH_C, TH_C_TICKS = Normalize(-1.6, 1.6), [-1.5, 0, 1.5]      # temperature of the states handed over, as in Fig. 9b
SP_C = Normalize(0.0, 2.0)           # speed on their streamlines
LIGHT_C = 0.35                       # far faces blended this far toward white under the streamlines
names = ((r"end state of" "\n" r"window $k-1$", r"initial state of" "\n" r"window $k$"),
         (r"end state of" "\n" r"window $k$", r"initial state of" "\n" r"window $k+1$"))
for j, (k, x_e) in enumerate(zip(K_MAG[1:], ex)):
    th_f = faces_of(C_[(C_.element == "face_theta_handoff") & (C_.k == k)])
    lines = lines_of(C_[(C_.element == "streamline_handoff") & (C_.k == k)])
    vmax = max(np.abs(a).max() for a in th_f.values())
    smax = max(s.max() for _, s in lines)
    assert vmax <= TH_C.vmax and smax <= SP_C.vmax, (k, vmax, smax)          # no clipped colours
    for x0, lab in zip((x_e - EQW / 2 - CS, x_e + EQW / 2), names[j]):
        r3.stream_box(fig, (x0, CY - CS / 2, CS, CS), lines, BOX, norm=SP_C, mode="small", max_lines=None, back=th_f,
                      back_cmap=CMAP_TEMPERATURE, back_norm=TH_C, back_lighten=LIGHT_C)
        txt(x0 + CS / 2, CY + CS / 2 + 1.0, lab, ha="center", linespacing=1.25, va="top")
    txt(x_e, CY - 0.2, "=", size=13.5, ha="center", va="center")
    arrow(cv, (x_e + EQW / 2 + CS + 0.5, CY), (glyphs[j + 1]["left"][0] - 0.9, CY), lw=LW)    # into the next network
KY = CY + CS / 2 + 12.4              # the row under the split chain: what "=" hands over, and the two color scales
txt(ex[0] - EQW / 2 - CS, KY, r"=  $\mathbf{u}$ and $\theta$ handed over exactly, $p$ free")
r3.colorbar(fig, CMAP_TEMPERATURE, TH_C, (ex[1] - 19.0, KY - 2.0, 18.0, 1.6), FIELD_SYMBOL["th"], label_on="left",
            ticks=TH_C_TICKS, lighten=LIGHT_C)
r3.colorbar(fig, CMAP_SPEED, SP_C, (ex[1] + 8.0, KY - 2.0, 18.0, 1.6), FIELD_SYMBOL["speed"], label_on="left",
            ticks=[0, 1, 2])

# ================================================================================================ d  outputs
YD = 182.5
header("d", YD, rf"Outputs: {METHOD_NAME} at test $\mathrm{{Re}}$ = {RE_D:.0f}, $t$ = $T$")
RW, RH, RY0 = 36.0, 34.0, YD + 11.6
RXS = (5.0, 48.0, 91.0)
P_MEAN = one(D_, "reference_mean")
P_NORM, P_TICKS = Normalize(P_MEAN - 0.115, P_MEAN + 0.115), [-0.5, -0.4, -0.3]     # centred on the reference mean
SP_NORM, SP_TICKS = Normalize(0.75, 1.02), [0.8, 0.9, 1.0]
SL_D = lines_of(el(D_, "streamline_wano"))
P_D = r3.table_to_patches(el(D_, "patch_p_wano"))
TH_D = r3.table_to_patches(el(D_, "patch_theta_wano"))
for nm, norm in (("patch_p_wano", P_NORM), ("streamline_wano", SP_NORM), ("patch_theta_wano", TH_NORM)):
    v = el(D_, nm).value
    assert norm.vmin <= v.min() and v.max() <= norm.vmax, (nm, v.min(), v.max())     # no clipped colours
for x0, key in zip(RXS, ("u", "p", "th")):
    txt(x0 + RW / 2, YD + 10.4, FIELD_LABEL[key], ha="center")
    rect = (x0, RY0, RW, RH)
    if key == "u":
        r3.stream_box(fig, rect, SL_D, BOX, norm=SP_NORM, max_lines=None)
        r3.colorbar_below(fig, rect, CMAP_SPEED, SP_NORM, FIELD_SYMBOL["speed"], ticks=SP_TICKS, frac=0.5,
                          shift=2.5, gap=0.6)
    elif key == "p":
        r3.cutaway_box(fig, rect, P_D, BOX, cmap=CMAP_PRESSURE, norm=P_NORM)
        r3.colorbar_below(fig, rect, CMAP_PRESSURE, P_NORM, FIELD_SYMBOL["p"], ticks=P_TICKS, frac=0.5, shift=2.0,
                          gap=0.6)
    else:
        r3.cutaway_box(fig, rect, TH_D, BOX, cmap=CMAP_TEMPERATURE, norm=TH_NORM)
        r3.colorbar_below(fig, rect, CMAP_TEMPERATURE, TH_NORM, FIELD_SYMBOL["th"], ticks=TH_TICKS, frac=0.5,
                          shift=2.0, gap=0.6)

# --- relative errors at t = T ---------------------------------------------------------------------------------------
er = axes_mm(fig, 141.0, YD + 15.0, 34.0, 26.0)
rows = ("velocity", "p", "th")
BAR_H = 0.40
for i, g in enumerate(rows):
    for meth, color, dy in ((METHOD_NAME, WANO, -BAR_H / 2), ("single network", SINGLE, BAR_H / 2)):
        e = 100 * ERR_T[(meth, g)]
        er.barh(i + dy, e, height=BAR_H, color=color, lw=0, zorder=3)
        er.text(e + 0.35, i + dy, f"{e:.1f}", ha="left", va="center_baseline",
                color=WANO_DARK if meth == METHOD_NAME else SINGLE_DARK)
er.set_ylim(len(rows) - 0.45, -0.55)
er.set_xlim(0, 15)
tidy(er, xticks=[0, 5, 10, 15], yticks=range(len(rows)))
er.set_yticklabels([FIELD_SYMBOL["u"], FIELD_SYMBOL["p"], FIELD_SYMBOL["th"]], fontsize=FS_LABEL)
er.tick_params(axis="y", length=0, pad=3.0)
er.set_xlabel(r"Relative error at $t$ = $T$ (%)", labelpad=1.5)
for i, (lab, color) in enumerate(((METHOD_NAME, WANO), ("Single network", SINGLE))):
    yk = YD + 9.4 + 3.6 * i
    cv.add_patch(Rectangle((141.0, yk - 2.1), 3.2, 2.1, fc=color, ec="none", zorder=3))
    txt(145.4, yk, lab)

assert YD + 52.0 <= H_MM, (YD, H_MM)
save(fig, "Fig1")
