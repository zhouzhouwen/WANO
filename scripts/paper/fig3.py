"""Fig. 3 - Twenty-nine benchmark flows span five mechanisms of time dependence (source_data/Fig3_a.csv.gz, Fig3_b.csv).

180 x 235 mm, read top to bottom:
  a  six tiles, one flow per family and one DNS flow. Each tile names the flow and its family, gives its sensor index
     sigma1 and its plan (N windows or a single network), shows the flow at one instant (closed-form fields at one
     training Re, for DNS2 a snapshot of the simulation at the middle test Re) and, under the render, the sensed rate
     of change M(t)/<M> over [0, T] with WANO's windows (or the bar of WANO's single network) and the instant shown
     (a dot on the record with a dotted line through the strip; where the record rises above the dot right beside
     the instant, the line runs from the baseline to the dot only, so that it never doubles a peak).
       P5    periodic or pulsating   box: pressure about its box mean on the far faces, streamlines (a fast ring
                                     around a slow core)
       I1    impulsive events        pipe: temperature on the far wall and on the plane x = 0, axial speed on the
                                     inlet disk and as the profile that bulges from the outlet (the two fields
                                     are named at the render: theta at its top right, |u| under the outlet)
       T6    bulk translation       box: temperature on the far faces, streamlines, the sweep direction (arrow)
       S2    shear transients        box: temperature perturbation theta - y on the far faces, streamlines
       O5    onset or merger         two maps (before and after the onset of convection): temperature about the
                                     mean 0.5 of the two wall temperatures, streamlines
       DNS2  buoyant hot spot (DNS)  map: temperature, streamlines
     Streamlines are coloured by speed. Every field is scaled by its largest magnitude in the tile (O5: over its two
     maps), so the three colour bars of the key run from -max to max (speed: 0 to max).
  b  sigma1 of the 29 benchmark flows and the 15 DNS flows by family (logarithmic axis): open markers where WANO
     trains a single network (sigma1 < 0.8), bold ids for 3D flows, the number of flows per row. The three sigma1
     bands are tinted (gray: sigma1 < 0.8, white: 0.8 <= sigma1 < 1.2, lavender: sigma1 >= 1.2) and 0.8 and 1.2 are
     ticked. No threshold line crosses the rows, where it would run through ids. Markers that would hide each other
     move apart vertically. Filled markers carry a thin white edge, so two that touch on a row stay two shapes. Every
     flow keeps its id, on a line above or below its row and within 0.9 mm of its marker sideways (else a thin leader).
     A DNS flow is named by the number of its id (4 for DNS4). In the DNS row, the markers of the two clusters of three
     and more that would hide each other take three lanes one marker height apart (DNS_LANE), and the id of a
     marker in the middle lane stands beside it (DNS_SIDE).

    python scripts/paper/fig3.py        # writes Fig3 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import *  # noqa: E402,F401,F403
from wano_style import source  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize, to_rgba  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402

import render3d as r3  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------
A = source("Fig3_a")
B = source("Fig3_b")
TILES = ["P5", "I1", "T6", "S2", "O5", "DNS2"]          # one flow per family (P, I, T, S, O), then the DNS flow
A_BY_FLOW = {f: g for f, g in A.groupby("flow", sort=False)}


def rows_of(flow, element, field=None):
    g = A_BY_FLOW[flow]
    m = g.element == element
    if field is not None:
        m &= g.field == field
    return g[m]


def scal(flow, name):
    r = rows_of(flow, "scalar", name)
    assert len(r) == 1, (flow, name)
    return float(r.value.iloc[0])


def grid2(df):
    """Node values of a 2D grid table (columns i, j, value) as an array [i, j]."""
    i, j = df.i.to_numpy(int), df.j.to_numpy(int)
    out = np.full((i.max() + 1, j.max() + 1), np.nan)
    out[i, j] = df.value.to_numpy(float)
    return out


def lines_of(flow, scale, dim=3, t=None):
    """Streamlines of a tile: list of (points (k, dim), speed over the tile's largest speed)."""
    df = rows_of(flow, "streamline")
    if t is not None:
        df = df[np.isclose(df.t, t)]
    cols = ["x", "y", "z"][:dim]
    return [(g[cols].to_numpy(float), g.value.to_numpy(float) / scale) for _, g in df.groupby("line", sort=True)]


def bounds_of(flow):
    return tuple((scal(flow, f"bounds_{c}0"), scal(flow, f"bounds_{c}1")) for c in "xyz")


# ----------------------------------------------------------------------------------------------------------------
# canvas in millimetres (origin top left, y down) for text and glyphs
# ----------------------------------------------------------------------------------------------------------------
W_MM, H_MM = 180.0, 235.0
fig = new_figure(H_MM)
cv = canvas_mm(fig, zorder=40)
PT = 25.4 / 72                                       # mm per point
SIG = r"$\sigma_1$"
LIGHT = 0.25                                         # coloured faces and maps blended toward white (lines read on them)
UNIT = Normalize(-1.0, 1.0)                          # temperature and pressure over their largest magnitude
SP_NORM = Normalize(0.0, 1.0)                        # speed over its largest value
BOX_MODE = r3.settings("normal", n=256)              # box faces at 256 nodes per edge: smooth oblique colour bands
INSTANT_LS = (0, (1.6, 1.2))
INSTANT_LW, RECORD_LW = 0.8, 0.7                     # dotted line of an instant, line of the record M(t) (pt)
DOT_MS, DOT_MEW = 3.6, 0.5                           # dot of an instant on the record (pt)
DOT_R = (DOT_MS + DOT_MEW) / 2 * PT                  # its radius with the white edge (mm)
INSTANT_CLEAR = 0.3                                  # a line of an instant keeps this far (mm, just over its own
#                                                      width) from every part of the record above its dot
_rd = fig.canvas.get_renderer()


def text_box(t):
    """Extent (x0, x1, y0, y1) of a text in canvas mm."""
    bb = t.get_window_extent(_rd)
    (x0_, y0_), (x1_, y1_) = cv.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return (min(x0_, x1_), max(x0_, x1_), min(y0_, y1_), max(y0_, y1_))


def family_glyph(x, y, fam, ms=5.5):
    if fam == "DNS":
        cv.plot(x, y, ls="none", ms=marker_size("h", ms), **DNS_MARKER, zorder=50, clip_on=False)
    else:
        mk = FAMILY_MARKER[fam]
        cv.plot(x, y, ls="none", marker=mk, ms=marker_size(mk, ms), mfc=FAMILY_COLOR[fam], mec="white", mew=0.5,
                zorder=50, clip_on=False)


# ----------------------------------------------------------------------------------------------------------------
# a  gallery
# ----------------------------------------------------------------------------------------------------------------
panel_letter(fig, "a", 0.0, 0.0)
COL_X = (1.0, 61.0, 121.0)
ROW_Y = (1.0, 69.5)
TILE_W = 59.0
REND_DX, REND_W = 3.0, 54.0                          # render rectangle inside the tile
REND_DY, REND_H = 10.2, 39.5
STRIP_DX, STRIP_W = 13.5, 43.0                       # rate-of-change strip
STRIP_DY, STRIP_H = 52.6, 6.2
BAR_GAP, BAR_H = 0.6, 1.6


T6_UP, T6_DOWN = 1.1, 2.3                            # the render of T6 reaches above and below the common rectangle
I1_DOWN = 2.5                                        # the render of I1 starts this far below it
DNS_TILE_NAME = {"DNS2": "Buoyant hot spot"}          # a DNS tile is named by its flow, the others by their family


def tile_header(flow, x0, y0):
    fam = FLOW_INFO[flow].family
    family_glyph(x0 + 7.0, y0 + 2.4, fam)
    t = cv.text(x0 + 9.4, y0 + 2.4, flow_label(flow), fontsize=FS_TITLE, va="center_baseline", ha="left", color=INK)
    name = cv.text(text_box(t)[1] + 1.5, y0 + 2.4, DNS_TILE_NAME[flow] if fam == "DNS" else FAMILY_LABEL[fam],
                   fontsize=FS_TITLE, va="center_baseline", ha="left", color=INK)
    s1 = scal(flow, "sigma1")
    plan = "single network" if scal(flow, "single_network") else f"$N$ = {int(scal(flow, 'N_planned'))} windows"
    line2 = cv.text(x0 + 9.4, y0 + 6.7, f"{SIG} = {s1:.2f}, {plan}", fontsize=FS_TEXT, va="center_baseline",
                    ha="left", color=INK)
    return [t, name, line2]


TAG_LOW_DY = 48.1                                    # centre line of a second tag under the render (mm)


def field_tag(x0, y0, label, low=None):
    """Name of the coloured field of a tile, at the top right corner of its render. A tile with two colour maps
    (the pipe) names the second field under the render, at its right. Returns the texts."""
    out = [cv.text(x0 + TILE_W - 1.0, y0 + REND_DY + 0.2, label, fontsize=FS_TEXT, va="top", ha="right", color=INK)]
    if low:
        out.append(cv.text(x0 + TILE_W - 1.0, y0 + TAG_LOW_DY, low, fontsize=FS_TEXT, va="center", ha="right",
                           color=INK))
    return out


def canvas_points(ax, P):
    """Points (k, 3) of a render in canvas mm."""
    ax.apply_aspect()
    u_, v_, _ = proj3d.proj_transform(P[:, 0], P[:, 1], P[:, 2], ax.get_proj())
    return cv.transData.inverted().transform(ax.transData.transform(np.column_stack([u_, v_])))


INSTANT_LINES = []                                   # one record per instant drawn (checked after the tiles)


def gap_to_text(pts, t):
    """Least distance (mm) from canvas points (k, 2) to the box of a text."""
    bx0, bx1, by0, by1 = text_box(t)
    return float(np.hypot(np.maximum(0, np.maximum(bx0 - pts[:, 0], pts[:, 0] - bx1)),
                          np.maximum(0, np.maximum(by0 - pts[:, 1], pts[:, 1] - by1))).min())


def box_outline(ax, flow, n=41):
    """Points along the twelve edges of the box of a render, in canvas mm."""
    c = np.array(list(itertools.product(*bounds_of(flow))), float)
    s_ = np.linspace(0.0, 1.0, n)[:, None]
    edges = [a + s_ * (b - a) for a, b in itertools.combinations(c, 2) if np.count_nonzero(a != b) == 1]
    assert len(edges) == 12
    return canvas_points(ax, np.vstack(edges))


def strip(flow, x0, y0, instants, ylabel):
    """M(t)/<M> over [0, T] with WANO's windows (or WANO's single network) and the instants of the render."""
    T = scal(flow, "T")
    mon = rows_of(flow, "monitor")
    t, m = mon.t.to_numpy(float), mon.value.to_numpy(float)
    sx0, sy0 = x0 + STRIP_DX, y0 + STRIP_DY
    ax = axes_mm(fig, sx0, sy0, STRIP_W, STRIP_H)
    top = float(m.max())
    ymax = top * 1.06
    ax.fill_between(t, 0, m, color=GREYS[5], lw=0, zorder=1)
    ax.plot(t, m, color=GREYS[0], lw=RECORD_LW, zorder=2, solid_joinstyle="round")
    mm_t, mm_m = STRIP_W / T, STRIP_H / ymax                 # mm per unit of time and of M/<M>
    td = np.linspace(t[0], t[-1], 40 * (len(t) - 1) + 1)     # the record as drawn (straight between its samples)
    md = np.interp(td, t, m)
    for tr in instants:
        mr = float(np.interp(tr, t, m))
        dx = np.abs(td - tr) * mm_t                          # sideways distance of the record from the instant (mm)
        up = (md - mr) * mm_m                                # height of the record above the centre of the dot (mm)
        above = up > DOT_R                                   # the part of the record that shows above the dot
        if np.any(above & (dx < INSTANT_CLEAR)):             # a peak right beside the instant: a full-height line
            y_top = mr                                       # would double it, so the line stops at the dot
            ax.plot([tr, tr], [0.0, mr], color=INK, lw=INSTANT_LW, ls=INSTANT_LS, zorder=3, clip_on=False)
        else:
            y_top = (1.14 if mr > 0.8 * top else 1.0) * ymax     # above the strip only where the dot sits on a peak
            ax.plot([tr, tr], [0.0, y_top], color=INK, lw=INSTANT_LW, ls=INSTANT_LS, zorder=3, clip_on=False)
        ax.plot([tr], [mr], ls="none", marker="o", ms=DOT_MS, mfc=INK, mec="white", mew=DOT_MEW, zorder=4,
                clip_on=False)
        # no line of an instant within one line width of a part of the record that lies above its dot
        gap = np.hypot(dx, np.maximum(0.0, (md - y_top) * mm_m))[above]
        assert gap.size == 0 or gap.min() >= INSTANT_LW * PT, ("instant line on the record", flow, tr, gap.min())
        INSTANT_LINES.append(dict(flow=flow, t=float(tr), to_dot=bool(y_top == mr),
                                  clear_mm=float(gap.min()) if gap.size else float("inf")))
    ax.set_xlim(0, T)
    ax.set_ylim(0, ymax)
    ax.set_xticks([])
    ax.set_yticks([0, float(np.floor(top))])             # zero and the largest whole number below the peak
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.tick_params(axis="y", length=1.8, pad=1.2)
    ax.spines["bottom"].set_visible(False)
    if ylabel:
        cv.text(sx0 - 4.8, sy0 + STRIP_H / 2, r"$M/\langle M\rangle$", fontsize=FS_TEXT, va="center", ha="right",
                color=INK)
    yb = sy0 + STRIP_H + BAR_GAP
    cuts = sx0 + np.array([0.0, T]) / T * STRIP_W
    if scal(flow, "single_network"):
        window_strip(cv, cuts, y=yb, h=BAR_H, kind="single", sep="none", sep_lw=0)
    else:
        win = rows_of(flow, "window").sort_values("k")
        e = np.r_[win.t.to_numpy(float), win.t_end.to_numpy(float)[-1]]
        assert abs(e[0]) < 1e-12 and abs(e[-1] - T) < 1e-9 and len(e) == int(scal(flow, "N_planned")) + 1
        window_strip(cv, sx0 + e / T * STRIP_W, y=yb, h=BAR_H, sep="none", sep_lw=0)
    yl = yb + BAR_H + 2.1
    cv.text(sx0, yl, "0", fontsize=FS_TICK, va="center_baseline", ha="center", color=INK)
    cv.text(sx0 + STRIP_W, yl, f"$T$ = {T:.4g}", fontsize=FS_TICK, va="center_baseline", ha="right", color=INK)
    cv.text(sx0 + STRIP_W / 2, yl, r"$t$", fontsize=FS_TICK, va="center_baseline", ha="center", color=INK)


def render_box(flow, rect, field, cmap):
    """Streamlines by speed inside the open box, the scaled field on the three far faces."""
    faces = {f: grid2(g) for f, g in rows_of(flow, "face", field).groupby("face")}
    if field == "p":
        faces = {f: (v - scal(flow, "p_mean")) / scal(flow, "scale_p") for f, v in faces.items()}
    else:
        faces = {f: v / scal(flow, "scale_th") for f, v in faces.items()}
    return r3.stream_box(fig, rect, lines_of(flow, scal(flow, "scale_speed")), bounds_of(flow), norm=SP_NORM,
                         mode=BOX_MODE, back=faces, back_cmap=cmap, back_norm=UNIT, back_lighten=LIGHT,
                         max_lines=None, lw=0.9, fade=0.25)


def pipe_edges(ax, Lz):
    """Outline of the open pipe along the render's x axis over [0, Lz], as an opaque object shows it: the two
    silhouette lines, at the outlet the arc of the rim on the viewer's side (the rest lies behind the speed profile)
    and at the inlet the rim without the part behind the plane y = 0 of the render."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    th = np.linspace(0.0, 2 * np.pi, 721)
    toward = lambda a: r3.facing(ax, np.column_stack([np.zeros_like(a), np.cos(a), np.sin(a)]))      # noqa: E731
    th = th[int(np.argmin(toward(th)))] + th             # start at the farthest point: the near arc is one run
    arc = th[toward(th) >= 0.0]
    ring = lambda a, x_: np.column_stack([np.full(np.size(a), x_), np.cos(a), np.sin(a)])            # noqa: E731
    P = ring(th, 0.0)                                    # inlet rim: the sight line of a hidden point meets the plane
    d = r3.facing(ax, np.eye(3))                         # direction toward the viewer in data units
    with np.errstate(divide="ignore", invalid="ignore"):
        s_hit = -P[:, 1] / d[1]
        Q = P + s_hit[:, None] * d
        hidden = (s_hit > 1e-9) & (Q[:, 0] >= 0.0) & (Q[:, 0] <= Lz) & (np.abs(Q[:, 2]) <= 1.0)
    assert hidden[0] and hidden[-1], "the farthest point of the inlet rim is behind the plane"
    shown = np.flatnonzero(~hidden)
    segs = [P[run] for run in np.split(shown, np.flatnonzero(np.diff(shown) > 1) + 1) if len(run) > 1]
    segs += [ring(arc, Lz)]
    segs += [np.vstack([ring(a_, 0.0), ring(a_, Lz)]) for a_ in (arc[:1], arc[-1:])]
    col = Line3DCollection(segs, colors=r3.EDGE_COLOR, linewidths=r3.EDGE_LW)
    col.set_capstyle("round")
    col.set_joinstyle("round")
    ax.add_collection3d(col, autolim=False)
    col.set_zorder(r3.Z_FRONT_EDGES)
    col.set_clip_on(False)
    return col


def render_pipe(flow, rect):
    """The pipe on its side (flow from left to right): temperature on the far half of the wall and on the plane
    x = 0, the axial speed on the inlet disk, and the speed profile as a surface that bulges from the outlet by
    DOME radii at the largest speed of the tile."""
    DOME = 0.6
    Lz = scal(flow, "length")
    PB = ((0.0, Lz), (-1.0, 1.0), (-1.0, 1.0))           # render axes: (z, x, y) of the pipe
    ax = r3.axes3d(fig, rect, PB)
    sth, sw = scal(flow, "scale_th"), scal(flow, "scale_speed")
    r3.cylinder(ax, grid2(rows_of(flow, "pipe_wall")) / sth, radius=1.0, span=(0.0, Lz), axis="x", side="back",
                cmap=CMAP_TEMPERATURE, norm=UNIT, lighten=LIGHT)
    r3.plane(ax, grid2(rows_of(flow, "pipe_plane")).T / sth, axis="y", at=0.0, bounds=PB, cmap=CMAP_TEMPERATURE,
             norm=UNIT, lighten=LIGHT)
    r3.disk(ax, grid2(rows_of(flow, "pipe_disk")) / sw, radius=1.0, at=0.0, axis="x", cmap=CMAP_SPEED, norm=SP_NORM,
            zorder=1.2)
    prof = rows_of(flow, "pipe_profile").sort_values("i")
    s_ = np.linspace(0.0, 1.0, 161)                      # radial nodes crowd toward the wall, where the profile
    R, Th = np.meshgrid(1.0 - (1.0 - s_) ** 2, np.linspace(0, 2 * np.pi, 181), indexing="ij")     # falls to zero
    Wn = np.interp(R, prof.r.to_numpy(float), prof.value.to_numpy(float) / sw)
    Xd, Yd, Zd = Lz + DOME * Wn, R * np.cos(Th), R * np.sin(Th)
    r3.surface(ax, Xd, Yd, Zd, Wn, cmap=CMAP_SPEED, norm=SP_NORM, zorder=r3.Z_FRONT)
    pipe_edges(ax, Lz)
    r3.axis_triad(ax, labels=("$z$", "$x$", "$y$"), gap=0.55)
    dome = np.column_stack([Xd.ravel(), Yd.ravel(), Zd.ravel()])
    r3.fit_box(ax, margin_mm=1.0, box=False, points=np.vstack([r3.cylinder_points(1.0, (0.0, Lz), "x"), dome]))
    (Xw, Yw, Zw), _ = r3.cylinder_grid(1.0, (0.0, Lz), "x", n_theta=181, n_axial=41)
    ax.fig3_outline = np.vstack([np.column_stack([Xw.ravel(), Yw.ravel(), Zw.ravel()]), dome])   # all it covers
    return ax


def lines_2d(ax, lines, lw=0.8, halo=0.3):
    """Streamlines of a map coloured by speed, each over a dark halo (the look of the 3D renders)."""
    cmap = mpl.colormaps[CMAP_SPEED]
    segs, cols, lws = [], [], []
    for p, s in lines:
        sg = np.stack([p[:-1], p[1:]], axis=1)
        for c, w in ((np.tile(to_rgba(r3.HALO_COLOR), (len(sg), 1)), lw + halo),
                     (cmap(SP_NORM(0.5 * (s[:-1] + s[1:]))), lw)):
            segs.append(sg)
            cols.append(c)
            lws.append(np.full(len(sg), w))
    col = LineCollection(np.concatenate(segs), colors=np.concatenate(cols), linewidths=np.concatenate(lws),
                         capstyle="round", joinstyle="round", zorder=3, rasterized=True)
    ax.add_collection(col)


def map_axes(x, y, w, h, theta, extent):
    """A temperature map theta[ix, iy] over extent (x0, x1, y0, y1), framed, without ticks."""
    ax = axes_mm(fig, x, y, w, h)
    ax.imshow(r3.to_rgba(theta.T, CMAP_TEMPERATURE, UNIT, lighten=LIGHT), origin="lower", extent=extent,
              interpolation="bilinear", aspect="auto", zorder=1, rasterized=True)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(r3.EDGE_LW)
        s.set_color(r3.EDGE_COLOR)
        s.set_zorder(5)
    return ax


def axis_names_2d(x, y, w, h):
    cv.text(x + w / 2, y + h + 1.9, "$x$", fontsize=FS_TEXT, va="center", ha="center", color=INK)
    cv.text(x - 2.0, y + h / 2, "$y$", fontsize=FS_TEXT, va="center", ha="center", color=INK)


def render_onset(flow, x0, y0):
    """O5: the temperature and the streamlines before (upper map) and after (lower map) the onset of convection."""
    (bx0, bx1), (by0, by1) = [(scal(flow, f"bounds_{c}0"), scal(flow, f"bounds_{c}1")) for c in "xy"]
    w = 41.0
    h = w * (by1 - by0) / (bx1 - bx0)
    x = x0 + (TILE_W - w) / 2 + 1.0
    ref, sth, ssp = scal(flow, "th_ref"), scal(flow, "scale_th"), scal(flow, "scale_speed")
    y = y0 + REND_DY + 4.0
    for n in (1, 2):
        t = scal(flow, f"t_render_{n}")
        m = rows_of(flow, "map")
        ax = map_axes(x, y, w, h, (grid2(m[np.isclose(m.t, t)]) - ref) / sth, (bx0, bx1, by0, by1))
        lines_2d(ax, lines_of(flow, ssp, dim=2, t=t))
        cv.text(x, y - 1.8, f"$t$ = {t:g}", fontsize=FS_TEXT, va="center_baseline", ha="left", color=INK)
        if n == 2:
            axis_names_2d(x, y, w, h)
        y += h + 4.2


def render_dns(flow, x0, y0):
    L = scal(flow, "box_L")
    side = REND_H - 4.0
    x, y = x0 + (TILE_W - side) / 2 + 1.0, y0 + REND_DY + 0.4
    ax = map_axes(x, y, side, side, grid2(rows_of(flow, "map")) / scal(flow, "scale_th"), (0.0, L, 0.0, L))
    lines_2d(ax, lines_of(flow, scal(flow, "scale_speed"), dim=2))
    axis_names_2d(x, y, side, side)


def sweep_arrow(ax, flow, x0, y0):
    """The sweep velocity of T6 as an arrow in its projected direction, at the top left corner of the render."""
    sv = np.array([scal(flow, f"sweep_{c}") for c in "xyz"])
    c = np.array([np.mean(b) for b in bounds_of(flow)])
    ax.apply_aspect()
    P = np.array([c, c + sv])
    u_, v_, _ = proj3d.proj_transform(P[:, 0], P[:, 1], P[:, 2], ax.get_proj())
    F = cv.transData.inverted().transform(ax.transData.transform(np.column_stack([u_, v_])))
    d = (F[1] - F[0]) / np.linalg.norm(F[1] - F[0])
    start = np.array([x0 + 0.6, y0 + REND_DY + 4.2])
    cv.add_patch(FancyArrowPatch(tuple(start), tuple(start + 8.5 * d), arrowstyle="-|>", mutation_scale=8.0, lw=1.1,
                                 color=INK, zorder=45, shrinkA=0, shrinkB=0))
    return cv.text(start[0], start[1] + 2.6, "sweep", fontsize=FS_TEXT, va="center", ha="left", color=INK)


TAG = {"P5": r"$p-\bar{p}$", "I1": r"$\theta$: wall, axial plane",
       "T6": r"$\theta$", "S2": r"$\theta-y$", "O5": r"$\theta-\mathdefault{0.5}$", "DNS2": r"$\theta$"}
TAG_LOW = {"I1": r"$|\mathbf{u}|$: inlet, outlet profile"}       # the second colour map of the pipe
for n, flow in enumerate(TILES):
    x0, y0 = COL_X[n % 3], ROW_Y[n // 3]
    head = tile_header(flow, x0, y0)
    rect = (x0 + REND_DX, y0 + REND_DY, REND_W, REND_H)
    if flow == "P5":
        render_box(flow, rect, "p", CMAP_PRESSURE)
    elif flow == "I1":                               # the pipe starts I1_DOWN lower, under its field tag
        pipe_ax = render_pipe(flow, (rect[0], rect[1] + I1_DOWN, rect[2], rect[3] - I1_DOWN))
    elif flow == "T6":                               # a cube fills the height of its rectangle, not the width:
        rect = (rect[0], rect[1] - T6_UP, rect[2], rect[3] + T6_UP + T6_DOWN)       # it takes the free room
        t6_ax = render_box(flow, rect, "th", CMAP_TEMPERATURE)
        t6_sweep = sweep_arrow(t6_ax, flow, x0, y0)
    elif flow == "S2":
        render_box(flow, rect, "th_pert", CMAP_TEMPERATURE)
    elif flow == "O5":
        render_onset(flow, x0, y0)
    else:
        render_dns(flow, x0, y0)
    tags = field_tag(x0, y0, TAG[flow], TAG_LOW.get(flow))
    if flow == "I1":                                 # the two tags of the pipe stay clear of it (0.9 mm or more)
        pts = canvas_points(pipe_ax, pipe_ax.fig3_outline)
        for t_ in tags:
            assert gap_to_text(pts, t_) > 0.9, ("tag on the pipe", t_.get_text(), gap_to_text(pts, t_))
    if flow == "T6":                                 # the taller cube stays clear of the texts around it
        pts = box_outline(t6_ax, flow)
        gaps = {t_.get_text(): round(gap_to_text(pts, t_), 2) for t_ in head + tags + [t6_sweep]}
        assert min(gaps.values()) > 0.9, ("text on the cube of T6", gaps)
        assert pts[:, 1].max() < y0 + STRIP_DY - 0.8, ("cube of T6 on its strip", pts[:, 1].max())
        print("T6 cube: height", round(float(np.ptp(pts[:, 1])), 1), "mm, least distance to the texts (mm):", gaps)
    instants = ([scal(flow, "t_render_1"), scal(flow, "t_render_2")] if flow == "O5" else [scal(flow, "t_render")])
    strip(flow, x0, y0, instants, ylabel=(n % 3 == 0))

assert len(INSTANT_LINES) == 7                       # one instant per tile, two in O5
print("instant lines that stop at the dot:", [f"{r['flow']} t = {r['t']:g}" for r in INSTANT_LINES if r["to_dot"]])
print("full-height instant lines, least distance to the record above the dot (mm):",
      {f"{r['flow']} t = {r['t']:g}": round(r["clear_mm"], 2) for r in INSTANT_LINES if not r["to_dot"]})

# keys of panel a: the three colour scales and the glyphs of the strips
KEY_Y = 138.5
BAR_W = 32.0
for x, cmap, norm, label, ticks, names, light in (
        (8.0, CMAP_TEMPERATURE, UNIT, FIELD_LABEL["th"], [-1, 0, 1], ["−max", "0", "max"], LIGHT),
        (50.0, CMAP_PRESSURE, UNIT, r"Pressure $p-\bar{p}$", [-1, 0, 1], ["−max", "0", "max"], LIGHT),
        (92.0, CMAP_SPEED, SP_NORM, FIELD_LABEL["speed"], [0, 1], ["0", "max"], 0.0)):
    r3.colorbar(fig, cmap, norm, (x, KEY_Y, BAR_W, 2.0), label, ticks=ticks, ticklabels=names, lighten=light)
kx, ky = 135.0, KEY_Y + 1.0
window_strip(cv, kx + np.array([0, 1.6, 3.2, 4.8, 6.4]), y=ky - BAR_H / 2, h=BAR_H, sep="none", sep_lw=0)
cv.text(kx + 8.2, ky, "WANO’s windows", fontsize=FS_LEGEND, va="center_baseline", ha="left", color=INK)
ky += 4.4
window_strip(cv, kx + np.array([0, 6.4]), y=ky - BAR_H / 2, h=BAR_H, kind="single", sep="none", sep_lw=0)
cv.text(kx + 8.2, ky, "single network", fontsize=FS_LEGEND, va="center_baseline", ha="left", color=INK)
ky += 4.4
cv.plot([kx + 3.2, kx + 3.2], [ky - 1.7, ky + 1.7], color=INK, lw=INSTANT_LW, ls=INSTANT_LS, zorder=45)
cv.plot(kx + 3.2, ky, ls="none", marker="o", ms=DOT_MS, mfc=INK, mec="white", mew=DOT_MEW, zorder=46)
cv.text(kx + 8.2, ky, "instant shown", fontsize=FS_LEGEND, va="center_baseline", ha="left", color=INK)

# ----------------------------------------------------------------------------------------------------------------
# b  sigma1 of the benchmark by family
# ----------------------------------------------------------------------------------------------------------------
BY = 152.0
panel_letter(fig, "b", 0.0, BY)
AX_L, AX_R = 42.5, 165.0
XMIN, XMAX = 0.1, 5.2
AX_TOP = BY + 1.5
HEAD_H = 5.0                                         # band names inside the top of the plot area
MS_B = 5.5
MEW_B = 0.8                                          # coloured edge of an open marker (pt)
MEW_FILLED = 0.5                                     # white edge of a filled marker (pt): touching markers stay apart
MM_PER_DEC = (AX_R - AX_L) / np.log10(XMAX / XMIN)
LH = FS_TEXT * PT * 0.72                             # height of the capitals and digits of an id (mm)
TIER_GAP = 0.7                                       # between a marker and the line of ids above or below it
ID_GAP = 0.8                                         # smallest space between two ids on one line
ROW_PAD = 0.8
LEADER_FROM = 0.9                                    # sideways move of an id from which it gets a leader
TOUCH = 0.2                                          # markers may overlap by this much before they move apart
ROWS = list(FAMILY_LETTERS) + ["DNS"]
N_FLOWS_ROW = {"P": 5, "I": 7, "T": 6, "S": 6, "O": 5, "DNS": 15}    # flows per row of the strip
# The DNS row: the lanes of the markers of its two clusters of three and more (-1 above the centre line, 1 below,
# one marker height and LANE_GAP apart, so that markers of neighbouring lanes never touch) and the side of the id of
# each middle-lane marker of those clusters, which stands beside the marker (-1 left, 1 right)
DNS_LANE = {"DNS10": -1, "DNS1": 0, "DNS11": 1, "DNS12": 0, "DNS13": -1, "DNS2": -1, "DNS14": 0, "DNS15": 1}
DNS_SIDE = {"DNS1": -1, "DNS12": 1, "DNS14": -1}
LANE_GAP = 0.45                                      # between the markers of neighbouring lanes (mm)
SIDE_GAP = 0.5                                       # between a marker and an id beside it (mm)


def x_mm(s):
    return AX_L + np.log10(s / XMIN) * MM_PER_DEC


def half_extent(mk, ms, mew):
    m = MarkerStyle(mk)
    v = m.get_transform().transform(m.get_path().vertices)
    return (np.abs(v[:, 0]).max() * ms + mew / 2) * PT, (np.abs(v[:, 1]).max() * ms + mew / 2) * PT


def spread(centres, widths, gap):
    """Least movement of labels on one line so that neighbours keep `gap` between them: positions in the given
    order (pool-adjacent-violators on the centres)."""
    c = np.asarray(centres, float)
    w = np.asarray(widths, float)
    if len(c) < 2:
        return c.copy()
    off = np.r_[0.0, np.cumsum(0.5 * (w[:-1] + w[1:]) + gap)]         # x_i - off_i must not decrease
    blocks = [[v, 1] for v in (c - off)]
    merged = []
    for b in blocks:
        merged.append(b)
        while len(merged) > 1 and merged[-2][0] > merged[-1][0]:
            v1, n1 = merged.pop()
            v0, n0 = merged.pop()
            merged.append([(v0 * n0 + v1 * n1) / (n0 + n1), n0 + n1])
    return np.concatenate([np.full(n, v) for v, n in merged]) + off


def overlap(a, b, pad=0.0):
    return not (a[1] + pad <= b[0] or a[0] - pad >= b[1] or a[3] + pad <= b[2] or a[2] - pad >= b[3])


def id_text(flow):
    """The printed id of a flow: its id (bold where three-dimensional), for a DNS flow the number of its id."""
    return flow[3:] if flow_info(flow).family == "DNS" else flow_label(flow)


# markers of each row on its centre line; two markers that would hide each other move up and down
rows_b = []
for fam in ROWS:
    sub = (B[B.is_dns == 1] if fam == "DNS" else B[(B.is_dns == 0) & (B.family == fam)]).sort_values("sigma1")
    assert len(sub) == N_FLOWS_ROW[fam] and sorted(sub.flow) == sorted(flows_of(fam)), fam
    if fam != "DNS":                                     # a benchmark id is the rank of sigma1 in its family
        assert list(sub.flow) == list(flows_of(fam)), fam
    mk = FAMILY_MARKER[fam]
    ms = marker_size(mk, MS_B)
    hx, hy = half_extent(mk, ms, MEW_B)
    recs = [dict(flow=r.flow, s1=float(r.sigma1), x=x_mm(r.sigma1), dy=0.0, single=int(r.single_network) == 1,
                 lane=r.flow in DNS_LANE) for r in sub.itertuples()]
    for rec in recs:                                                 # the lanes of the DNS clusters
        rec["dy"] = DNS_LANE.get(rec["flow"], 0) * (2 * hy + LANE_GAP)
    pairs = sorted(zip(recs[:-1], recs[1:]), key=lambda ab: ab[1]["x"] - ab[0]["x"])
    for a_, b_ in pairs:                                             # closest neighbours first
        if b_["x"] - a_["x"] < 2 * hx - TOUCH and a_["dy"] == 0.0 and b_["dy"] == 0.0 and not (a_["lane"] or
                                                                                            b_["lane"]):
            a_["dy"], b_["dy"] = -(hy + 0.12), hy + 0.12
    for a_, b_ in itertools.combinations(recs, 2):                   # no two markers hide each other
        assert abs(a_["x"] - b_["x"]) >= 2 * hx - TOUCH or abs(a_["dy"] - b_["dy"]) >= 2 * hy, \
            ("markers hide each other", a_["flow"], b_["flow"])
    # ids: measured widths, then the cheapest choice of the line (above or below) of every id not set beside its marker
    for rec in recs:
        t = cv.text(0, 0, id_text(rec["flow"]), fontsize=FS_TEXT, ha="center", va="center_baseline", color=INK,
                    zorder=46)
        b = text_box(t)
        rec["text"], rec["w"] = t, b[1] - b[0]
    reach = max(abs(r["dy"]) for r in recs) + hy                     # marker extent above and below the centre line
    tiered = [r for r in recs if r["flow"] not in DNS_SIDE]
    best = None
    for choice in itertools.product((0, 1), repeat=len(tiered)):     # 0: above, 1: below
        if any((r["dy"] < 0 and c == 1) or (r["dy"] > 0 and c == 0) for r, c in zip(tiered, choice)):
            continue
        cost, pos = 0.35 * sum(choice), [None] * len(tiered)
        for tier in (0, 1):
            idx = [i for i, c in enumerate(choice) if c == tier]
            xs = spread([tiered[i]["x"] for i in idx], [tiered[i]["w"] for i in idx], ID_GAP)
            for i, xv in zip(idx, xs):
                pos[i] = xv
                cost += abs(xv - tiered[i]["x"]) ** 1.5
        if best is None or cost < best[0] - 1e-9:
            best = (cost, choice, pos)
    _, choice, pos = best
    for rec, c, xv in zip(tiered, choice, pos):
        rec["tier"], rec["lx"] = c, float(xv)
    for rec in recs:                                                 # an id beside its marker, on the marker's lane
        if rec["flow"] in DNS_SIDE:
            assert rec["dy"] == 0.0, rec["flow"]
            rec["tier"] = None
            rec["lx"] = rec["x"] + DNS_SIDE[rec["flow"]] * (hx + MEW_FILLED * PT + SIDE_GAP + rec["w"] / 2)
    up = reach + TIER_GAP + LH + ROW_PAD
    down = reach + ((TIER_GAP + LH) if any(choice) else 0.0) + ROW_PAD
    rows_b.append(dict(fam=fam, recs=recs, mk=mk, ms=ms, hx=hx, hy=hy, reach=reach, up=up, down=down))

y = AX_TOP + HEAD_H
for row in rows_b:
    row["yc"] = y + row["up"]
    y = row["yc"] + row["down"]
AX_BOT = y + 0.6
bax = axes_mm(fig, AX_L, AX_TOP, AX_R - AX_L, AX_BOT - AX_TOP)
bax.set_xscale("log")
bax.set_xlim(XMIN, XMAX)
bax.set_ylim(AX_BOT, AX_TOP)                         # y in canvas mm
shade_bands(bax, XMIN, XMAX)
for _ln in list(bax.lines):                          # the two threshold lines of shade_bands would run through ids:
    _ln.remove()                                     # the tints and the ticks at 0.8 and 1.2 mark the bands
bax.spines["left"].set_visible(False)
bax.set_yticks([])
bax.set_xticks([0.1, 0.2, 0.5, 0.8, 1, 1.2, 2, 5])
bax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v:g}"))
bax.xaxis.set_minor_locator(mticker.NullLocator())
bax.set_xlabel(r"Sensor index $\sigma_1$", labelpad=2.0)
cv.text(x_mm(np.sqrt(XMIN * 0.8)), AX_TOP + 2.6, "single network", ha="center", va="center_baseline",
        fontsize=FS_TEXT, color=MUTED, zorder=45)
cv.text(x_mm(0.8) + 1.2, AX_TOP + 2.6, "split →", ha="left", va="center_baseline", fontsize=FS_TEXT,
        color=WANO_DARK, zorder=45)
cv.text(AX_R + 9.0, AX_TOP + 2.6, "Flows", ha="center", va="center_baseline", fontsize=FS_TEXT, color=MUTED)
_bold = cv.text(6.0, AX_TOP + 2.6, "Bold id", ha="left", va="center_baseline", fontsize=FS_TEXT, fontweight="bold",
                color=MUTED)
cv.text(text_box(_bold)[1], AX_TOP + 2.6, ": 3D flow", ha="left", va="center_baseline", fontsize=FS_TEXT, color=MUTED)

boxes, marker_boxes = [], []
for row in rows_b:
    fam, yc, hx, hy = row["fam"], row["yc"], row["hx"], row["hy"]
    family_glyph(3.0, yc, fam)
    head = cv.text(6.0, yc, "DNS flows (4 = DNS4)" if fam == "DNS" else f"{fam}  {FAMILY_LABEL[fam]}", ha="left",
                   va="center_baseline", fontsize=FS_TEXT, color=INK)       # a DNS id is shown by its number
    assert text_box(head)[1] < AX_L - 1.0, ("row heading reaches the plot", fam)
    cv.text(AX_R + 9.0, yc, f"{len(row['recs'])}", ha="center", va="center_baseline", fontsize=FS_TEXT, color=INK)
    if row is not rows_b[0]:
        bax.axhline(yc - row["up"], color="white", lw=0.8, zorder=0.7)
    color = DNS_COLOR if fam == "DNS" else FAMILY_COLOR[fam]
    for rec in row["recs"]:
        ym = yc + rec["dy"]
        if rec["single"]:                                # open marker: white face, coloured edge
            bax.plot(rec["s1"], ym, ls="none", marker=row["mk"], ms=row["ms"], mfc="white", mec=color, mew=MEW_B,
                     zorder=5, clip_on=False)
            ring = 0.0
        else:                                            # filled marker: the colour reaches as far as the edge of an
            ring = MEW_FILLED * PT                       # open marker, and a white edge lies around it
            bax.plot(rec["s1"], ym, ls="none", marker=row["mk"], ms=row["ms"] + MEW_B + MEW_FILLED, mfc=color,
                     mec="white", mew=MEW_FILLED, zorder=5, clip_on=False)
        marker_boxes.append((rec["flow"], (rec["x"] - hx - ring, rec["x"] + hx + ring, ym - hy - ring,
                                           ym + hy + ring)))
        if rec["tier"] is None:                                        # beside the marker
            rec["text"].set_position((rec["lx"], ym))
            boxes.append((rec["flow"], (rec["lx"] - rec["w"] / 2, rec["lx"] + rec["w"] / 2, ym - LH / 2,
                                        ym + LH / 2)))
            continue
        sgn = -1.0 if rec["tier"] == 0 else 1.0
        ly = yc + sgn * (row["reach"] + TIER_GAP + LH / 2)             # centre of the id line
        rec["text"].set_position((rec["lx"], ly))
        boxes.append((rec["flow"], (rec["lx"] - rec["w"] / 2, rec["lx"] + rec["w"] / 2, ly - LH / 2, ly + LH / 2)))
        edge = ym + sgn * hy                                           # marker edge that faces the id
        near = ly - sgn * (LH / 2 + 0.25)                              # id edge that faces the marker
        if abs(rec["lx"] - rec["x"]) > LEADER_FROM:                    # the id moved sideways: a thin leader
            cv.plot([rec["x"], rec["lx"]], [edge + sgn * 0.15, near], color=GREYS[2], lw=LW_MIN, zorder=44,
                    solid_capstyle="round")

# no id touches another id, a marker or a vertical line of the plot area, and every flow has one
ROW_LINES_X = [float(x_mm(np.asarray(ln.get_xdata(), float)[0])) for ln in bax.lines
               if len(ln.get_xdata()) >= 2 and np.ptp(np.asarray(ln.get_xdata(), float)) == 0
               and ln.get_linestyle() not in ("None", "none", "", " ")]
assert sorted(f for f, _ in boxes) == sorted(ALL_FLOW_IDS) and len(boxes) == 44
for (fa, a_), (fb, b_) in itertools.combinations(boxes, 2):
    assert not overlap(a_, b_, 0.2), ("ids overlap", fa, fb)
for fa, a_ in boxes:
    for fb, b_ in marker_boxes:
        assert not overlap(a_, b_, 0.1), ("id on a marker", fa, fb)
    assert AX_L < a_[0] and a_[1] < AX_R, ("id outside the plot", fa)
    for xl in ROW_LINES_X:                           # 0.3 mm clear of a vertical line on either side
        assert not (a_[0] - 0.3 <= xl <= a_[1] + 0.3), ("id on a vertical line", fa, xl)

save(fig, "Fig3")
