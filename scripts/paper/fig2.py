"""Fig. 2 - The plan at work on one flow (drawn from source_data/Fig2_a ... Fig2_d).

Flow I6, a three-dimensional Arnold-Beltrami-Childress flow whose amplitudes are switched by six forcing pulses at
irregular times. A 180 mm wide canvas, read from top to bottom:
  a  the temperature record of one sensor at the 4 training Re and the sensed rate of change M/<M> on the plan's 241
     times, with the six switches
  b  the target sizes of the whole horizon and of its two halves, the sensor index sigma1 written with these values,
     and the window count N
  c  the load density 1 + M/<M>, WANO's 12 windows and 12 equal windows, the equal window that holds three switches
     outlined
  d  the fields at t = T and the middle test Re: streamlines of the velocity coloured by speed, pressure and
     temperature on the box with its near octant cut away, for the reference, equal windows and WANO (both chains:
     12 windows, 36,000 training steps, learning rate 1e-3, seed 0), each row on one colour scale, with the relative
     error at t = T under each predicted box and the test errors of both chains in the headline

    python scripts/paper/fig2.py        # writes Fig2 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import *  # noqa: E402,F401,F403
from wano_style import source  # noqa: E402

import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

import render3d as r3  # noqa: E402

# ------------------------------------------------------------------------------------------------ data
SA, SB, SC, SD = (source(f"Fig2_{p}") for p in "abcd")
FLOW = "I6"
assert all(set(s.flow) == {FLOW} and set(s.family) == {FLOW_INFO[FLOW].family} for s in (SA, SB, SC, SD))


def el(df, name):
    return df[df.element == name]


def val(df, name):
    return float(el(df, name).value.iloc[0])


def pct(x, digits):
    """A fraction as a percentage with this many decimals, rounded half up from the full value."""
    from decimal import ROUND_HALF_UP, Decimal
    return str((Decimal(repr(float(x))) * 100).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


T = val(SB, "T")
SIG1, NWIN = val(SB, "sigma1"), int(val(SB, "N"))
I0T, I0H, IHT = (val(SB, e) for e in ("I(0,T)", "I(0,T/2)", "I(T/2,T)"))
assert abs(I0T / (0.5 * (I0H + IHT)) - SIG1) < 1e-9 and NWIN == int(np.clip(round(10 * SIG1), 4, 20))
T_SW = el(SA, "switch").sort_values("t").t.to_numpy(float)
RECORD = el(SA, "sensor_record")
TRAIN_RE = np.sort(RECORD.Re.unique())
MR = el(SA, "M_over_mean").sort_values("t")
LOAD = el(SC, "load_density").sort_values("t")
WIN_W = el(SC, "wano_window").sort_values("k")
WIN_E = el(SC, "equal_window").sort_values("k")
CUTS = np.append(WIN_W.t_start.to_numpy(float), T)
EQ_CUTS = np.append(WIN_E.t_start.to_numpy(float), T)
assert len(WIN_W) == len(WIN_E) == NWIN and np.allclose(T_SW, el(SC, "switch").sort_values("t").t)
CROWDED = int(WIN_E.n_switches.to_numpy().argmax())                 # index of the equal window with most switches
assert int(WIN_E.n_switches.iloc[CROWDED]) == 3
RUNS = el(SD, "run").set_index("source")
assert set(RUNS.n_windows) == {NWIN} and RUNS.steps.nunique() == 1 and RUNS.learning_rate.nunique() == 1
STEPS = int(RUNS.steps.iloc[0])
TEST = el(SD, "test_error").set_index("source").value
ERR_T = el(SD, "relative_error_at_T").set_index(["source", "field"]).value
RE_D, T_D = float(SD.Re.iloc[0]), float(SD.t.iloc[0])
assert SD.Re.nunique() == 1 and SD.t.nunique() == 1 and T_D == T

# ------------------------------------------------------------------------------------------------ style
T_NOTE = 11.4                                              # time at which a note names the curve of an axes
RE_GREYS = ("#B3B8BF", "#8C939D", "#5F6670", "#1F2329")    # training Re, low to high
MARK = 4.0                                                 # size (pt) of the triangles at the switches
X_YLAB = 8.2                                               # distance (mm) of the axis names of a and c from their axes
X0, WT = 16.5, 98.0                                        # left edge and width (mm) of the time axes of a and c
XB = 127.0                                                 # left edge (mm) of the title of panel b
XBC = XB + 7.0                                             # left edge (mm) of the bars and formulas of panel b
H_MM = 235.0

fig = new_figure(H_MM)
cv = canvas_mm(fig)


def time_axis(ax, labels=True):
    ax.set_xlim(0, T)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax.tick_params(labelbottom=labels)
    if labels:                                             # the axis name at the right end of the tick labels
        ax.annotate(r"Time $t$", (1.0, 0.0), xycoords="axes fraction", xytext=(7.0, -4.2), textcoords="offset points",
                    ha="left", va="top", fontsize=FS_LABEL, annotation_clip=False)


def guides(ax, y0=0.0, y1=1.0, zorder=0.6):
    """Thin orange lines at the switches, from y0 to y1 in axes fractions (beyond 0 and 1 they leave the plot area).
    One style in every axes of a and c."""
    for ts in T_SW:
        ax.plot([ts, ts], [y0, y1], transform=ax.get_xaxis_transform(), color=EVENT_ORANGE, lw=LW_MIN, zorder=zorder,
                clip_on=False, solid_capstyle="butt")


def text_runs(x, y, runs, fontsize=FS_TITLE):
    """Pieces of text set one after the other on one line from (x, y) in mm (top left), each with its own colour
    and weight: runs is a list of (text, keywords)."""
    renderer = fig.canvas.get_renderer()

    def width(s, **kw):
        t = fig.text(0, 0, s, fontsize=fontsize, **kw)
        w = t.get_window_extent(renderer).width / fig.dpi / MM
        t.remove()
        return w

    for s, kw in runs:
        kw = dict(kw)
        space = width("a a", **{k: v for k, v in kw.items() if k != "color"}) \
            - width("aa", **{k: v for k, v in kw.items() if k != "color"})
        lead, trail = len(s) - len(s.lstrip(" ")), len(s) - len(s.rstrip(" "))
        x += lead * space
        text_mm(fig, x, y, s.strip(" "), fontsize=fontsize, **kw)
        x += width(s.strip(" "), **{k: v for k, v in kw.items() if k != "color"}) + trail * space
    return x


# ================================================================================================================
# a  one sensor record and the sensed rate of change
# ================================================================================================================
HA1, GAP_A, HA2 = 11.5, 2.5, 16.5                          # heights (mm) of the two axes of a and the gap between them
panel_letter(fig, "a", 0.5, 0.5)
text_mm(fig, 7.0, 0.9, f"What the sensors record, flow {flow_label(FLOW)}", fontsize=FS_TITLE)
a1 = axes_mm(fig, X0, 8.0, WT, HA1)
a2 = axes_mm(fig, X0, 8.0 + HA1 + GAP_A, WT, HA2)
for c, re in zip(RE_GREYS, TRAIN_RE):
    d = RECORD[RECORD.Re == re].sort_values("t")
    a1.plot(d.t, d.value, color=c, lw=LW, solid_joinstyle="round", zorder=3)
time_axis(a1, labels=False)
a1.set_ylim(-1.45, 0.95)
a1.set_yticks([-1, 0])
a1.yaxis.set_major_formatter(signed)
a1.set_ylabel(r"$\theta$")
a1.text(T_NOTE, 0.84, "Sensor record", transform=a1.get_xaxis_transform(), ha="center", va="center",
        fontsize=FS_TEXT, color=INK)
guides(a1, y0=-(GAP_A + 0.3) / HA1)                         # through the gap into the axes below
event_marks(a1, T_SW, y=1.0 + 1.25 / HA1, color=EVENT_ORANGE, size=MARK)

guides(a2)
a2.plot(MR.t, MR.value, color=INK, lw=LW, zorder=3)
a2.set_yscale("log")
a2.set_ylim(0.1, 60)
a2.set_yticks([0.1, 1, 10])
a2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
a2.yaxis.set_minor_locator(mticker.NullLocator())
time_axis(a2)
a2.set_ylabel(r"$M/\langle M\rangle$")
a2.text(T_NOTE, 0.84, "Rate of change", transform=a2.get_xaxis_transform(), ha="center", va="center",
        fontsize=FS_TEXT, color=INK)

# ================================================================================================================
# b  target sizes, sensor index and window count
# ================================================================================================================
panel_letter(fig, "b", XB - 6.5, 0.5)
text_mm(fig, XB, 0.9, "Whether to split, into how many", fontsize=FS_TITLE)
BW, BH = 38.5, 4.2                                          # the horizon as a bar (mm)
YB = 13.0
kw_bar = dict(ha="center", va="center_baseline", fontsize=FS_TEXT, zorder=5)
round_box(cv, XBC, YB, BW, BH, fc=SINGLE, ec="none", radius=0.6)
cv.text(XBC + BW / 2, YB + BH / 2, f"{I0T:.2f}", color="white", **kw_bar)
for j, (v, fc, tc) in enumerate(((I0H, WANO, "white"), (IHT, WANO_LIGHT, INK))):
    round_box(cv, XBC + j * (BW / 2 + 0.3), YB + BH + 1.0, BW / 2 - 0.3, BH, fc=fc, ec="none", radius=0.6)
    cv.text(XBC + (j + 0.5) * BW / 2 + (0.15 if j else -0.15), YB + 1.5 * BH + 1.0, f"{v:.2f}", color=tc, **kw_bar)
cv.text(XBC + BW / 2, YB - 0.9, r"Target size $I(0,T)$", ha="center", va="bottom", fontsize=FS_TEXT)
for j, s in enumerate((r"$I(0,T/2)$", r"$I(T/2,T)$")):
    cv.text(XBC + (j + 0.5) * BW / 2, YB + 2 * BH + 2.0, s, ha="center", va="top", fontsize=FS_TEXT)
# four blocks spread over the height of a and c: the general formula in black, the values of this flow in purple
eq(fig, XBC, 38.5, r"\sigma_1=\frac{I(0,T)}{\frac{1}{2}\left[\,I(0,T/2)+I(T/2,T)\,\right]}")
eq(fig, XBC, 53.5, rf"\sigma_1=\frac{{{I0T:.2f}}}{{\frac{{1}}{{2}}\left({I0H:.2f}+{IHT:.2f}\right)}}={SIG1:.2f}",
   color=WANO_DARK)
eq(fig, XBC, 71.0, r"N=\mathrm{clip}\left(\mathrm{round}(10\,\sigma_1),\;4,\;20\right)")
eq(fig, XBC, 83.2, rf"N={NWIN}", color=WANO_DARK)

# ================================================================================================================
# c  load density and the windows of both chains
# ================================================================================================================
YC = 46.5
HC1 = 16.0
panel_letter(fig, "c", 0.5, YC)
text_mm(fig, 7.0, YC + 0.4, "Where the cuts fall", fontsize=FS_TITLE)
c1 = axes_mm(fig, X0, YC + 7.5, WT, HC1)
HS = 9.2                                                    # height (mm) of the axes of the two strips
c2 = axes_mm(fig, X0, YC + 7.5 + HC1 + 1.2, WT, HS, sharex=c1)
guides(c1, y0=-1.5 / HC1)
c1.fill_between(LOAD.t, 0.0, LOAD.value, color=WANO_PALE, lw=0, zorder=1)
c1.plot(LOAD.t, LOAD.value, color=WANO, lw=LW, zorder=3)
c1.set_ylim(0, 33)
c1.set_yticks([0, 10, 20, 30])
time_axis(c1, labels=False)
c1.tick_params(axis="x", which="both", length=0)
c1.set_ylabel(r"$1+M/\langle M\rangle$")
c1.text(T_NOTE, 0.84, "Load density", transform=c1.get_xaxis_transform(), ha="center", va="center",
        fontsize=FS_TEXT, color=WANO_DARK)
event_marks(c1, T_SW, y=1.0 + 1.25 / HC1, color=EVENT_ORANGE, size=MARK)
for ax in (a1, a2, c1):                                    # the three axis names of a and c on one line: their
    ax.yaxis.label.set_va("baseline")                       # baselines X_YLAB mm left of the axes (these axes
    ax.yaxis.set_label_coords(-X_YLAB / WT, 0.5)            # are placed by hand, so align_ylabels has no effect)

c2.set_ylim(HS, 0)                                          # mm, downward
c2.spines["left"].set_visible(False)
c2.set_yticks([])
window_strip(c2, CUTS, y=0.3, h=3.2)
window_strip(c2, EQ_CUTS, y=4.3, h=3.2, kind="equal", highlight=CROWDED)
for ts in T_SW:                                             # the guide lines of c1, over both strips
    c2.plot([ts, ts], [0.0, 7.7], color=EVENT_ORANGE, lw=LW_MIN, zorder=4.5, solid_capstyle="butt")
time_axis(c2)                                               # the strips end 1.7 mm above the axis, so the axis name
for y, lab, col in ((1.9, "WANO", WANO_DARK), (5.9, "Equal windows", INK)):       # stands apart from their names
    c2.annotate(lab, (1.0, y), xycoords=c2.get_yaxis_transform(), xytext=(7.0, 0), textcoords="offset points",
                ha="left", va="center", fontsize=FS_TEXT, color=col, annotation_clip=False)

# ================================================================================================================
# d  the fields at t = T and the middle test Re
# ================================================================================================================
YD = 88.8
CW = 39.0                                                   # side (mm) of the rectangle of each render
XC = (18.5, 68.5, 118.5)
X_BAR = XC[2] + CW + 5.0                                    # left edge (mm) of the colour bars
Y_ROW0, PITCH = YD + 14.6, CW + 5.0
panel_letter(fig, "d", 0.5, YD)
text_mm(fig, 7.0, YD + 0.4, f"Same window count ({NWIN}) and training steps ({STEPS:,}):", fontsize=FS_TITLE)
text_runs(7.0, YD + 4.8, [
    ("test error ", {}),
    (f"{pct(TEST['equal_windows'], 2)}%", dict(fontweight="bold")),
    (" with equal windows, ", {}),
    (f"{pct(TEST['wano'], 2)}%", dict(fontweight="bold", color=WANO)),
    (" with the cuts planned from the sensor records", {})])
text_mm(fig, X_BAR + 8.5, YD + 0.6, rf"Fields at $t$ = $T$, $\mathrm{{Re}}$ = {RE_D:g}", ha="right", fontsize=FS_TEXT)

COLS = (("reference", "Reference", INK), ("equal_windows", "Equal windows", INK), ("wano", "WANO", WANO_DARK))
BOX = r3.cube(2 * np.pi)
MODE = r3.settings("normal", margin_mm=0.5)                 # each box fills its rectangle up to 0.5 mm
P_MID = -0.41                                               # the mean of the reference pressure, the centre of its map
NORM = dict(velocity=Normalize(0.4, 1.05), p=Normalize(P_MID - 0.11, P_MID + 0.11), theta=Normalize(-0.7, 0.7))
CMAP = dict(velocity=CMAP_SPEED, p=CMAP_PRESSURE, theta=CMAP_TEMPERATURE)
ROWS = (("velocity", FIELD_LABEL["u"], FIELD_SYMBOL["speed"], [0.4, 0.6, 0.8, 1.0], "both"),
        ("p", FIELD_LABEL["p"], FIELD_SYMBOL["p"], [-0.5, -0.4, -0.3], "both"),
        ("theta", FIELD_LABEL["th"], FIELD_SYMBOL["th"], [-0.5, 0, 0.5], "both"))
STREAM = dict(back="#E3E6EA", lw=1.2, fade=0.2)             # a darker box and thicker lines than the defaults, so
PATCH = el(SD, "cutaway_patch")                             # that the yellow of the fast lines stands out
LINES = el(SD, "streamline")
p_ref = PATCH[(PATCH.source == "reference") & (PATCH.field == "p")].value
assert abs(float(p_ref.mean()) - P_MID) < 0.01, "the pressure map is centred on the mean of the reference"
CUT = 1.0 - float(PATCH[PATCH.inner == 1]["at"].iloc[0]) / (2 * np.pi)       # fraction of each edge cut away
REFINE = 3                                                  # drawn cells per cell of the stored 97-node patches


def refine(patches, k=REFINE):
    """The patches on k times as many cells per edge (positions linear, values by a cubic spline through the stored
    nodes), so that no cell shows as a step along a stripe in print. The source data keep the stored nodes."""
    out = {}
    for name, p in patches.items():
        shape = tuple(k * (s - 1) + 1 for s in p["V"].shape)
        out[name] = dict(p, V=r3.resample(p["V"], shape, order=3),
                         **{a: r3.resample(p[a], shape, order=1) for a in "XYZ"})
    return out


for j, (src, title, col) in enumerate(COLS):
    text_mm(fig, XC[j] + CW / 2, Y_ROW0 - 4.2, title, ha="center", fontsize=FS_TITLE, color=col,
            fontweight="bold" if src == "wano" else "normal")
for i, (field, label, symbol, ticks, extend) in enumerate(ROWS):
    y = Y_ROW0 + i * PITCH
    text_mm(fig, XC[0] - 7.5, y + CW / 2, label, rotation=90, ha="center", va="center", fontsize=FS_LABEL)
    for j, (src, _, col) in enumerate(COLS):
        rect = (XC[j], y, CW, CW)
        if field == "velocity":
            g = LINES[LINES.source == src].rename(columns={"value": "speed"})
            ax = r3.stream_box(fig, rect, r3.table_to_lines(g), BOX, norm=NORM[field], max_lines=40, labels=None,
                               mode=MODE, **STREAM)
        else:
            g = PATCH[(PATCH.source == src) & (PATCH.field == field)]
            ax = r3.cutaway_box(fig, rect, refine(r3.table_to_patches(g)), BOX, cut=CUT, cmap=CMAP[field],
                                norm=NORM[field], labels=None, mode=MODE)
        if j == 0:
            for t in r3.axis_labels(ax):                    # axis names on the reference only, after the fit
                t.set_clip_on(False)
        else:
            text_mm(fig, XC[j] + CW / 2, y + CW + 0.6, f"error at $t$ = $T$: {pct(ERR_T[(src, field)], 1)}%",
                    ha="center", color=col)
    yb, hb = y + 8.5, CW - 14.0                             # the colour bar of the row, its symbol above the end cap
    r3.colorbar(fig, CMAP[field], NORM[field], (X_BAR, yb, 1.8, hb), orientation="vertical", ticks=ticks,
                extend=extend)
    text_mm(fig, X_BAR + 0.9, yb - 0.05 * hb - 1.0, symbol, ha="center", va="bottom", fontsize=FS_LABEL)

save(fig, "Fig2")
