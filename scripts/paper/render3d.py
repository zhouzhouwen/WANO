"""Three-dimensional renders of the flows for the figures in matplotlib (numpy, scipy, matplotlib, scikit-image).

    import numpy as np
    from wano_style import *                           # noqa: F401,F403
    import render3d as r3

    fig = new_figure(90)
    B = r3.cube(2 * np.pi)                             # ((x0, x1), (y0, y1), (z0, z1))
    ax = r3.axes3d(fig, (4, 4, 60, 60), B)            # rectangle in mm from the top left corner, the paper's view
    r3.box_faces(ax, theta, cmap=CMAP_TEMPERATURE, norm=tnorm, lighten=0.3)   # callable, 3D array or dict of faces
    r3.streamlines(ax, velocity, r3.seeds_jittered(B, 4), cmap=CMAP_SPEED, norm=snorm)
    r3.sensors(ax, xyz)
    r3.finish(ax)                                      # box edges and axis names, then the box fills the rectangle
    r3.colorbar(fig, CMAP_TEMPERATURE, tnorm, (10, 66, 40, 2.2), r"Temperature $\\theta$", lighten=0.3)
    save(fig, "FigN")

One call per render, for a figure with many cubes (mode="small" suits a cube 14 to 22 mm wide: thinner edges and
lines, coarser faces, no axis names):

    r3.field_box(fig, (10, 10, 20, 20), theta, B, cmap=CMAP_TEMPERATURE, norm=tnorm, mode="small")   # three faces
    r3.cutaway_box(fig, (36, 10, 20, 20), theta_volume, B, cmap=CMAP_TEMPERATURE, norm=tnorm, mode="small")
    r3.stream_box(fig, (62, 10, 20, 20), lines, B, norm=snorm, mode="small")          # streamlines by speed
    r3.colorbar_below(fig, (10, 10, 20, 20), CMAP_TEMPERATURE, tnorm, FIELD_SYMBOL["th"], ticks=[-0.8, 0, 0.8])

A pipe (flows P2 and I1: r <= 1, z in [0, 2]) instead of a box:

    ax = r3.axes3d(fig, rect, ((-1, 1), (-1, 1), (0, 2)))
    r3.cylinder(ax, wall_field, radius=1, span=(0, 2), axis="z", side="front", cmap=..., norm=...)
    r3.disk(ax, cap_field, radius=1, at=r3.visible_end(ax, (0, 2), "z"), axis="z", cmap=..., norm=...)
    r3.finish_cylinder(ax, 1, (0, 2), "z")            # outline, axis triad, fit to the cylinder

Public functions
- one-call renders: MODES, settings, field_box, cutaway_box, stream_box
- axes and view: VIEW, cube, view_vectors, setup, axes3d, bounds_of, eye_vector, depth, facing, faces_for
- colours: to_rgba, lighten_cmap, norm_for, log_norm, camera_light, face_brightness, colorbar, colorbar_below
- surfaces: surface, face_grid, slice_face, resample, sample_volume, box_faces, plane, cylinder_grid,
  cylinder_points, cylinder, disk, visible_end, cylinder_edges
- cut-away octant: cutaway_patches, draw_patches, cutaway, cutaway_edges, patches_to_table, table_to_patches
- lines: seeds_jittered, seeds_plane, velocity_from_grid, integrate_streamlines, draw_streamlines, streamlines,
  split_lines, pick_lines, lines_from_arrays, lines_to_table, table_to_lines
- isosurfaces: isosurface
- points, edges, labels and layout: sensors, box_edges, axis_labels, axis_triad, fit_box, finish, finish_cylinder

Conventions
- Data coordinates throughout. The box aspect follows the data ranges (equal scaling) unless setup() gets another.
- All views share VIEW (elevation 22 deg, azimuth -55 deg) with an orthographic camera and no panes, grid or ticks.
- Every coloured artist is rasterized (1200 dpi inside the PDF at save time), so the PDF keeps vector text, front box
  edges and sensor dots around raster renders. Clipping is off, so a render may use its whole rectangle (fit_box).
- Occlusion: matplotlib sorts polygons by depth inside one artist only. Between artists the order is the zorder,
  which the helpers set: back faces and back walls 1, back edges 1.5, cut planes and isosurfaces 2, front walls and
  caps 2.5, streamlines 3, sensors 6, front edges and axis names 8-9. Streamlines are sorted far to near among
  themselves. split_lines separates the parts in front of and behind an opaque cut.
- side="back" draws the three faces (or the half wall of a cylinder) that face away from the viewer, as the inside of
  an open box behind the streamlines. side="front" draws those facing the viewer, as an opaque block.
- Faces of a box are named x0, x1, y0, y1, z0, z1 (x0 is x = x_min). A face array is indexed [i, j] along the two
  remaining coordinates in xyz order, as a 3D array field[ix, iy, iz] sliced at that face. 3D arrays hold node
  values that span the box, first and last nodes on the faces.
- lighten (faces, walls) blends colours toward white so that streamlines read on them. Give the colour bar the same
  lighten.
- shade (faces of a box, cut-away) darkens the two side faces a little so that the box reads as a solid. The top face
  keeps the colours of the colour bar. fade (streamlines) lightens the far lines for depth.
- Text of a render (axis names, colour bars) follows wano_style: 9.5 pt, colour-bar labels 10.5 pt.
- Call finish() (or fit_box) last: artists added afterwards are clipped to matplotlib's centred square, and view or
  aspect changes undo the fit.
"""
from __future__ import annotations

import itertools

import matplotlib as mpl
import numpy as np
from matplotlib import cm
from matplotlib import colors as mcolors
from matplotlib.colors import LightSource, Normalize
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

import wano_style as ws

VIEW = dict(elev=22.0, azim=-55.0, roll=0.0)
EDGE_COLOR = "#2B2B2B"
EDGE_LW = 0.6
HALO_COLOR = "#1A1A1A"
FACES = ("x0", "x1", "y0", "y1", "z0", "z1")
_AXIS = {"x": 0, "y": 1, "z": 2}
_CROSS = {0: (1, 2), 1: (2, 0), 2: (0, 1)}           # cross-section axes of a cylinder along x, y, z
Z_BACK, Z_BACK_EDGES, Z_MID, Z_FRONT, Z_LINES, Z_SENSORS, Z_FRONT_EDGES = 1, 1.5, 2, 2.5, 3, 6, 8
SHADE = dict(top=1.0, left=0.94, right=0.86, inner=0.93)      # brightness of the faces of a shaded box
BACK_COLOR = "#F3F4F6"                                        # neutral inside of an open box behind streamlines
MODES = {
    # a render of 30 mm or more: axis names, 128 nodes per face edge
    "normal": dict(n=128, edge_lw=EDGE_LW, line_lw=1.0, halo=0.4, sensor=9.0, margin_mm=1.0,
                   labels=("$x$", "$y$", "$z$"), max_lines=None),
    # a cube 14 to 22 mm wide among many: no axis names, thinner edges and lines, 64 nodes per face edge
    "small": dict(n=64, edge_lw=0.4, line_lw=0.7, halo=0.25, sensor=3.5, margin_mm=0.4, labels=None, max_lines=28),
}


def settings(name="normal", **over):
    """The settings of a render mode ("normal" or "small", or a dictionary of settings) with overrides."""
    base = dict(MODES["normal"])
    base.update(MODES[name] if isinstance(name, str) else name)
    base.update({k: v for k, v in over.items() if v is not None})
    return base


# ----------------------------------------------------------------------------------------------- axes and view
def cube(length: float = 1.0, origin: float = 0.0):
    """Bounds ((x0, x1), (y0, y1), (z0, z1)) of a cube."""
    return tuple((float(origin), float(origin + length)) for _ in range(3))


def view_vectors(elev: float = VIEW["elev"], azim: float = VIEW["azim"], roll: float = VIEW["roll"]):
    """Unit vectors (right, up, eye) of the camera in matplotlib's normalized box coordinates: right and up span the
    screen and eye points from the box centre toward the viewer (as Axes3D computes them)."""
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    eye = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(eye, right)
    if roll:
        r = np.deg2rad(roll)
        right, up = np.cos(r) * right - np.sin(r) * up, np.sin(r) * right + np.cos(r) * up
    return right, up, eye


def setup(ax, bounds, view=None, proj: str = "ortho", focal_length: float | None = None, aspect=None,
          zoom: float = 1.0):
    """Prepare an Axes3D for a render: limits = bounds, box aspect = data ranges (or aspect), the shared view, an
    orthographic camera (proj="persp" with focal_length for perspective), no panes, grid, ticks or background, and
    the zorder of the artists as set by the helpers."""
    view = dict(VIEW, **(view or {}))
    b = np.asarray(bounds, float)
    ax.set_xlim(*b[0])
    ax.set_ylim(*b[1])
    ax.set_zlim(*b[2])
    aspect = np.asarray(b[:, 1] - b[:, 0] if aspect is None else aspect, float)
    ax.set_box_aspect(aspect, zoom=zoom)
    ax.view_init(elev=view["elev"], azim=view["azim"], roll=view.get("roll", 0.0))
    if proj == "ortho":
        ax.set_proj_type("ortho")
    else:
        ax.set_proj_type("persp", focal_length=focal_length or 0.35)
    ax.set_axis_off()
    ax.set_facecolor("none")
    ax.computed_zorder = False
    ax._r3 = dict(aspect=aspect, zoom=float(zoom), rect=None)
    return ax


def axes3d(fig, rect, bounds, **kw):
    """A render axes in the rectangle (x, y, w, h) in mm from the top left corner of the figure, set up as setup()
    does (keywords: view, proj, focal_length, aspect, zoom)."""
    return setup(ws.axes_mm(fig, *rect, projection="3d"), bounds, **kw)


def bounds_of(ax):
    return tuple(tuple(map(float, lim)) for lim in (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()))


def _state(ax):
    st = getattr(ax, "_r3", None)
    if st is None:
        b = np.asarray(bounds_of(ax))
        st = ax._r3 = dict(aspect=b[:, 1] - b[:, 0], zoom=1.0, rect=None)
    return st


def _scale(ax):
    """Box units per data unit along x, y and z."""
    b = np.asarray(bounds_of(ax))
    return np.asarray(_state(ax)["aspect"], float) / (b[:, 1] - b[:, 0])


def eye_vector(ax):
    return view_vectors(ax.elev, ax.azim, ax.roll)[2]


def depth(ax, points):
    """Nearness to the viewer of points (..., 3) in data coordinates (larger is nearer, up to a constant)."""
    return (np.asarray(points, float) * _scale(ax)) @ eye_vector(ax)


def facing(ax, normals):
    """Cosine-like measure of how much surfaces with these data-space normals (..., 3) face the viewer (> 0 faces
    the viewer)."""
    return (np.asarray(normals, float) / _scale(ax)) @ eye_vector(ax)


def faces_for(ax, side: str = "back"):
    """The three faces of the box that face away from the viewer (side="back", the inside of an open box) or toward
    the viewer (side="front", an opaque block), for example ["x0", "y1", "z0"]."""
    if side not in ("back", "front"):
        raise ValueError("side is 'back' or 'front'")
    eye = eye_vector(ax) / _scale(ax)
    out = []
    for i, c in enumerate("xyz"):
        toward = f"{c}1" if eye[i] > 0 else f"{c}0"
        away = f"{c}0" if eye[i] > 0 else f"{c}1"
        out.append(toward if side == "front" else away)
    return out


# ------------------------------------------------------------------------------------------------ colours
def to_rgba(values, cmap=None, norm=None, alpha: float = 1.0, lighten: float = 0.0):
    """RGBA of values through cmap and norm (default: the range of the values). NaN values become transparent.
    lighten blends the colours toward white by that fraction (to set a background apart from lines drawn on it)."""
    v = np.asarray(values, float)
    cmap = mpl.colormaps[cmap or ws.CMAP_SPEED] if not isinstance(cmap, mcolors.Colormap) else cmap
    norm = norm or Normalize(np.nanmin(v), np.nanmax(v))
    rgba = np.array(cmap(norm(v)), dtype=float)
    if lighten:
        rgba[..., :3] += (1.0 - rgba[..., :3]) * lighten
    rgba[..., 3] = np.where(np.isfinite(v), alpha, 0.0)
    return rgba


def lighten_cmap(cmap, fraction: float, n: int = 256):
    """The colormap blended toward white by fraction, for the colour bar of faces drawn with lighten=fraction."""
    base = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    rgba = base(np.linspace(0, 1, n))
    rgba[:, :3] += (1.0 - rgba[:, :3]) * fraction
    return mcolors.ListedColormap(rgba, name=f"{base.name}_light{fraction:g}")


def norm_for(values, symmetric: bool = False, percentile: float | None = None):
    """A Normalize over the finite values (their percentile range when percentile is given, for example 99.5), or
    one symmetric about zero for signed fields such as pressure."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    lo, hi = (np.percentile(v, [100 - percentile, percentile]) if percentile else (v.min(), v.max()))
    if symmetric:
        m = max(abs(lo), abs(hi))
        return Normalize(-m, m)
    return Normalize(lo, hi)


def log_norm(vmin: float, vmax: float):
    """A logarithmic colour scale for errors (colour bar ticks at the decades)."""
    return mcolors.LogNorm(vmin, vmax, clip=True)


def face_brightness(ax, face: str, shade=None) -> float:
    """Brightness of a face of the box in a shaded render: the horizontal face seen from above (or below) is "top",
    and of the two vertical faces the one further to the left on the page is "left", the other "right". shade is
    True (SHADE), a dictionary with these keys, or None or False for no shading (1.0)."""
    if not shade:
        return 1.0
    sh = dict(SHADE, **(shade if isinstance(shade, dict) else {}))
    i = _AXIS[face[0]]
    if i == 2:
        return sh["top"]
    right = view_vectors(ax.elev, ax.azim, ax.roll)[0]
    nrm = np.zeros(3)
    nrm[i] = 1.0 if face[1] == "1" else -1.0
    j = 1 - i                                                    # the other vertical face pair
    eye = eye_vector(ax)
    other = np.zeros(3)
    other[j] = 1.0 if eye[j] > 0 else -1.0
    if eye[i] * nrm[i] < 0:                                      # a back face: seen from inside, mirror the rule
        return sh["left"] if nrm @ right > other @ right else sh["right"]
    return sh["left"] if nrm @ right < other @ right else sh["right"]


def camera_light(ax=None, left: float = 0.55, up: float = 0.85, view=None):
    """A LightSource fixed to the camera: it shines from the viewer's upper left (left and up in units of the
    viewing direction), whatever the view."""
    if ax is not None:
        r, u, e = view_vectors(ax.elev, ax.azim, ax.roll)
    else:
        v = dict(VIEW, **(view or {}))
        r, u, e = view_vectors(v["elev"], v["azim"], v.get("roll", 0.0))
    d = e + up * u - left * r
    d /= np.linalg.norm(d)
    return LightSource(azdeg=90.0 - np.rad2deg(np.arctan2(d[1], d[0])), altdeg=np.rad2deg(np.arcsin(d[2])))


# ------------------------------------------------------------------------------------------------ surfaces
def _finish_artist(art, zorder, rasterized):
    art.set_zorder(zorder)
    art.set_rasterized(rasterized)
    art.set_clip_on(False)
    return art


def surface(ax, X, Y, Z, values=None, cmap=None, norm=None, color=None, alpha: float = 1.0, lighten: float = 0.0,
            brightness=None, zorder: float = Z_MID, rasterized: bool = True):
    """A coloured surface from node grids X, Y, Z (n x m): plot_surface with facecolors, each cell coloured by the
    mean of its four corner values (n x m) through cmap and norm, or by one colour. No edges and no antialiasing, so
    that no seams show between cells. brightness (scalar or n-1 x m-1) multiplies the colours (shading)."""
    X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
    if values is not None:
        v = np.asarray(values, float)
        vc = 0.25 * (v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:])
        fc = to_rgba(vc, cmap, norm, alpha, lighten)
    else:
        fc = np.empty(X[:-1, :-1].shape + (4,))
        fc[:] = mcolors.to_rgba(color or ws.WANO_LIGHT, alpha)
        if lighten:
            fc[..., :3] += (1.0 - fc[..., :3]) * lighten
    if brightness is not None:
        bri = np.asarray(brightness, float)
        fc[..., :3] = np.clip(fc[..., :3] * (bri[..., None] if bri.ndim else bri), 0, 1)
    fc = np.pad(fc, ((0, 1), (0, 1), (0, 0)), mode="edge")        # plot_surface reads cell (i, j) at node (i, j)
    art = ax.plot_surface(X, Y, Z, rstride=1, cstride=1, facecolors=fc, shade=False, linewidth=0,
                          antialiased=False)
    return _finish_artist(art, zorder, rasterized)


def face_grid(bounds, face: str, n=128):
    """Node grids X, Y, Z (n x n, or n = (ni, nj)) of a face of the box such as "x0" (x = x_min), indexed [i, j]
    along the two remaining coordinates in xyz order."""
    i = _AXIS[face[0]]
    b = np.asarray(bounds, float)
    others = [k for k in range(3) if k != i]
    ni, nj = (n, n) if np.isscalar(n) else n
    U, V = np.meshgrid(np.linspace(*b[others[0]], ni), np.linspace(*b[others[1]], nj), indexing="ij")
    xyz = [None, None, None]
    xyz[i] = np.full_like(U, b[i, 0] if face[1] == "0" else b[i, 1])
    xyz[others[0]], xyz[others[1]] = U, V
    return xyz


def slice_face(volume, face: str):
    """The 2D array of a face of a 3D array of node values field[ix, iy, iz] that spans the box."""
    return np.take(np.asarray(volume), 0 if face[1] == "0" else -1, axis=_AXIS[face[0]])


def resample(a, shape, order: int = 3):
    """A 2D (or 3D) array of node values resampled to `shape` nodes over the same span (spline of this order)."""
    a = np.asarray(a, float)
    if a.shape == tuple(shape):
        return a
    coords = np.meshgrid(*[np.linspace(0, s - 1, t) for s, t in zip(a.shape, shape)], indexing="ij")
    return ndimage.map_coordinates(a, coords, order=order if np.isfinite(a).all() else 0, mode="nearest")


def box_faces(ax, field, bounds=None, side: str = "back", faces=None, n: int = 128, cmap=None, norm=None,
              alpha: float = 1.0, lighten: float = 0.0, order: int = 3, zorder: float | None = None,
              rasterized: bool = True, shade=None):
    """A scalar field on three faces of the box (side "back" or "front", or the faces named in faces), at n nodes per
    edge. field is a callable f(x, y, z) on arrays, a 3D array of node values (nx, ny, nz) spanning the box (each face
    sliced from it and resampled with a spline of this order) or a dict face -> 2D array. shade darkens the side
    faces (face_brightness). Returns {face: artist}."""
    bounds = bounds or bounds_of(ax)
    faces = faces or faces_for(ax, side)
    zorder = zorder if zorder is not None else (Z_BACK if side == "back" else Z_FRONT)
    out = {}
    for f in faces:
        X, Y, Z = face_grid(bounds, f, n)
        if callable(field):
            V = np.broadcast_to(field(X, Y, Z), X.shape)
        elif isinstance(field, dict):
            V = resample(field[f], X.shape, order)
        else:
            V = resample(slice_face(field, f), X.shape, order)
        out[f] = surface(ax, X, Y, Z, V, cmap=cmap, norm=norm, alpha=alpha, lighten=lighten, zorder=zorder,
                         rasterized=rasterized, brightness=(face_brightness(ax, f, shade) if shade else None))
    return out


def sample_volume(volume, bounds, X, Y, Z, order: int = 3):
    """Values at the points (X, Y, Z) of a 3D array of node values (nx, ny, nz) that spans the box, by a spline of
    this order."""
    vol = np.asarray(volume, float)
    b = np.asarray(bounds, float)
    idx = [(np.asarray(c, float) - lo) / (hi - lo) * (s - 1) for c, (lo, hi), s in zip((X, Y, Z), b, vol.shape)]
    return ndimage.map_coordinates(vol, idx, order=order if np.isfinite(vol).all() else 0, mode="nearest")


# ------------------------------------------------------------------------------------------------ cut-away octant
def _near_far(bounds, view=None, ax=None):
    """The corner of the box nearest the viewer and the one farthest away, in data coordinates."""
    b = np.asarray(bounds, float)
    if ax is not None:
        eye = eye_vector(ax)
    else:
        v = dict(VIEW, **(view or {}))
        eye = view_vectors(v["elev"], v["azim"], v.get("roll", 0.0))[2]
    near = np.array([b[i, 1] if eye[i] > 0 else b[i, 0] for i in range(3)])
    far = np.array([b[i, 0] if eye[i] > 0 else b[i, 1] for i in range(3)])
    return near, far


def _cut_point(bounds, cut, near, far):
    c = np.broadcast_to(np.asarray(cut, float), (3,))
    if np.any(c <= 0) or np.any(c >= 1):
        raise ValueError("cut is the fraction of each edge that is cut away, between 0 and 1")
    return near + c * (far - near)


def cutaway_patches(field, bounds, cut=0.5, n: int = 128, view=None, ax=None, order: int = 3):
    """The visible surface of a box whose octant nearest the viewer is cut away, as rectangular patches with the
    field on them: two rectangles on each of the three outer faces (the face without the quarter that is cut away)
    and the three inner faces of the cut. cut is the fraction of each edge that is cut away (one number or one per axis),
    measured from the near corner. field is a callable f(x, y, z) on arrays or a 3D array of node values (nx, ny, nz)
    spanning the box. n is the number of nodes along a whole edge. The viewer is that of ax, or VIEW with the
    overrides in view. Returns {name: dict(axis, at, inner, X, Y, Z, V)} with names such as "x1a", "x1b" (outer face
    x = x_max) and "xc" (inner face normal to x), which patches_to_table writes as source data."""
    b = np.asarray(bounds, float)
    near, far = _near_far(b, view, ax)
    c = _cut_point(b, cut, near, far)
    L = b[:, 1] - b[:, 0]

    def nodes(i, lo, hi):
        return np.linspace(lo, hi, max(int(round((n - 1) * abs(hi - lo) / L[i])) + 1, 2))

    def patch(i, at, ru, rv, inner):
        j, k = [m for m in range(3) if m != i]
        U, V = np.meshgrid(nodes(j, *sorted(ru)), nodes(k, *sorted(rv)), indexing="ij")
        xyz = [None, None, None]
        xyz[i], xyz[j], xyz[k] = np.full_like(U, at), U, V
        vals = (np.broadcast_to(field(*xyz), U.shape).astype(float) if callable(field)
                else sample_volume(field, b, *xyz, order=order))
        return dict(axis="xyz"[i], at=float(at), inner=inner, X=xyz[0], Y=xyz[1], Z=xyz[2], V=np.array(vals))

    out = {}
    for i, a in enumerate("xyz"):
        j, k = [m for m in range(3) if m != i]
        tag = a + ("1" if near[i] == b[i, 1] else "0")
        out[tag + "a"] = patch(i, near[i], (far[j], c[j]), (far[k], near[k]), False)
        out[tag + "b"] = patch(i, near[i], (c[j], near[j]), (far[k], c[k]), False)
        out[a + "c"] = patch(i, c[i], (c[j], near[j]), (c[k], near[k]), True)
    return out


def draw_patches(ax, patches, cmap=None, norm=None, lighten: float = 0.0, shade=True, alpha: float = 1.0,
                 zorder: float = Z_FRONT, rasterized: bool = True):
    """Draw the patches of cutaway_patches (or of table_to_patches). With shade, the side faces are a little darker
    and the inner faces of the cut darker again (SHADE, or a dictionary with top, left, right and inner). The patches
    do not overlap on the page, so their order does not matter. Returns {name: artist}."""
    sh = dict(SHADE, **(shade if isinstance(shade, dict) else {})) if shade else None
    near, _ = _near_far(bounds_of(ax), ax=ax)
    b = np.asarray(bounds_of(ax), float)
    out = {}
    for name, p in patches.items():
        bri = None
        if sh:
            i = _AXIS[p["axis"]]
            bri = face_brightness(ax, p["axis"] + ("1" if near[i] == b[i, 1] else "0"), sh)
            if p.get("inner"):
                bri *= sh["inner"]
        out[name] = surface(ax, p["X"], p["Y"], p["Z"], p["V"], cmap=cmap, norm=norm, alpha=alpha, lighten=lighten,
                            brightness=bri, zorder=zorder, rasterized=rasterized)
    return out


def cutaway_edges(ax, cut=0.5, bounds=None, color: str = EDGE_COLOR, lw: float = EDGE_LW, inner_lw: float | None = None,
                  zorder: float = Z_FRONT_EDGES):
    """The edges of a box with its near octant cut away: the six whole edges of the silhouette, the three edges
    toward the near corner up to the cut, the six edges of the notch on the outer faces and the three inner edges
    that meet at the cut point (inner_lw, default lw). Returns the collection."""
    b = np.asarray(bounds or bounds_of(ax), float)
    near, far = _near_far(b, ax=ax)
    c = _cut_point(b, cut, near, far)
    outer, inner = [], []
    for i in range(3):
        j, k = [m for m in range(3) if m != i]

        def seg(vi0, vi1, vj, vk):
            p0, p1 = np.empty(3), np.empty(3)
            p0[i], p0[j], p0[k] = vi0, vj, vk
            p1[i], p1[j], p1[k] = vi1, vj, vk
            return np.stack([p0, p1])

        outer.append(seg(far[i], near[i], near[j], far[k]))       # whole edges of the visible faces
        outer.append(seg(far[i], near[i], far[j], near[k]))
        outer.append(seg(far[i], c[i], near[j], near[k]))         # the edge toward the near corner, up to the cut
        outer.append(seg(c[i], near[i], c[j], near[k]))           # the notch on the two outer faces along this axis
        outer.append(seg(c[i], near[i], near[j], c[k]))
        inner.append(seg(c[i], near[i], c[j], c[k]))              # inner edge from the cut point
    col = Line3DCollection(outer + inner, colors=color,
                           linewidths=[lw] * len(outer) + [lw if inner_lw is None else inner_lw] * len(inner))
    col.set_capstyle("round")
    ax.add_collection3d(col, autolim=False)
    return _finish_artist(col, zorder, rasterized=False)


def cutaway(ax, field, cut=0.5, bounds=None, n: int = 128, cmap=None, norm=None, lighten: float = 0.0, shade=True,
            edges: bool = True, edge_lw: float = EDGE_LW, order: int = 3):
    """A box with the octant nearest the viewer cut away, showing the field on the outer faces and inside
    (cutaway_patches, draw_patches and cutaway_edges). Call fit_box (or finish(ax, edges=False)) afterwards. Returns
    the patches."""
    b = bounds or bounds_of(ax)
    patches = cutaway_patches(field, b, cut=cut, n=n, ax=ax, order=order)
    draw_patches(ax, patches, cmap=cmap, norm=norm, lighten=lighten, shade=shade)
    if edges:
        cutaway_edges(ax, cut, b, lw=edge_lw)
    return patches


def patches_to_table(patches):
    """Patches as a long table (patch, axis, at, inner, i, j, x, y, z, value) for source data."""
    import pandas as pd
    rows = []
    for name, p in patches.items():
        I, J = np.meshgrid(np.arange(p["X"].shape[0]), np.arange(p["X"].shape[1]), indexing="ij")
        rows.append(pd.DataFrame({"patch": name, "axis": p["axis"], "at": p["at"], "inner": int(bool(p["inner"])),
                                  "i": I.ravel(), "j": J.ravel(), "x": p["X"].ravel(), "y": p["Y"].ravel(),
                                  "z": p["Z"].ravel(), "value": p["V"].ravel()}))
    return pd.concat(rows, ignore_index=True)


def table_to_patches(df):
    """The patches of a long table written by patches_to_table."""
    out = {}
    for name, g in df.groupby("patch", sort=False):
        shape = (int(g.i.max()) + 1, int(g.j.max()) + 1)
        g = g.sort_values(["i", "j"])
        out[name] = dict(axis=str(g.axis.iloc[0]), at=float(g["at"].iloc[0]), inner=bool(g.inner.iloc[0]),
                         X=g.x.to_numpy(float).reshape(shape), Y=g.y.to_numpy(float).reshape(shape),
                         Z=g.z.to_numpy(float).reshape(shape), V=g.value.to_numpy(float).reshape(shape))
    return out


def plane(ax, field, axis: str = "z", at: float | None = None, bounds=None, n=128, mask=None, cmap=None,
          norm=None, color=None, alpha: float = 1.0, lighten: float = 0.0, order: int = 3,
          zorder: float = Z_MID, rasterized: bool = True):
    """A cut through the box normal to axis at coordinate at (default the middle), coloured by field: a callable
    f(x, y, z), a 2D array of node values over the cut (indexed along the remaining coordinates in xyz order) or None
    with one colour. mask(x, y, z) -> bool keeps the cells where it is true, with a staircase edge (a circular cut of
    a pipe is smoother as disk(at=...))."""
    b = np.asarray(bounds or bounds_of(ax), float)
    i = _AXIS[axis]
    at = 0.5 * (b[i, 0] + b[i, 1]) if at is None else at
    bb = b.copy()
    bb[i] = (at, at)
    X, Y, Z = face_grid(bb, f"{axis}0", n)
    V = None
    if callable(field):
        V = np.array(np.broadcast_to(field(X, Y, Z), X.shape), float)
    elif field is not None:
        V = resample(field, X.shape, order)
    if mask is not None:
        keep = np.asarray(mask(X, Y, Z), bool)
        if V is None:
            V = np.zeros(X.shape)
            cmap = mcolors.ListedColormap([color or ws.WANO_LIGHT])
        V = np.where(keep, V, np.nan)
    return surface(ax, X, Y, Z, V, cmap=cmap, norm=norm, color=color, alpha=alpha, lighten=lighten, zorder=zorder,
                   rasterized=rasterized)


# ------------------------------------------------------------------------------------------------ cylinders
def _silhouette_angle(ax, axis: int):
    """Angle theta (radians, measured from the first cross-section axis) of the wall normal that faces the viewer
    most."""
    p, q = _CROSS[axis]
    e = eye_vector(ax) / _scale(ax)
    return float(np.arctan2(e[q], e[p]))


def cylinder_grid(radius: float, span, axis: str = "z", center=(0.0, 0.0), theta=(0.0, 2 * np.pi),
                  n_theta: int = 160, n_axial: int = 64):
    """Node grids X, Y, Z (n_theta x n_axial) of the wall r = radius of a cylinder along axis over span. Theta is
    measured from the first cross-section axis (y for a cylinder along x, z along y, x along z) toward the second."""
    a = _AXIS[axis]
    p, q = _CROSS[a]
    T, S = np.meshgrid(np.linspace(*theta, n_theta), np.linspace(*span, n_axial), indexing="ij")
    xyz = [None, None, None]
    xyz[a] = S
    xyz[p] = center[0] + radius * np.cos(T)
    xyz[q] = center[1] + radius * np.sin(T)
    return xyz, T


def cylinder_points(radius: float, span, axis: str = "z", center=(0.0, 0.0), n: int = 73):
    """Points (2n, 3) on both rims of a cylinder, for fit_box(points=..., box=False)."""
    (X, Y, Z), _ = cylinder_grid(radius, span, axis, center, (0.0, 2 * np.pi), n, 2)
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def _theta_range(ax, axis: str, side: str):
    t0 = _silhouette_angle(ax, _AXIS[axis])
    if side == "front":
        return t0 - np.pi / 2, t0 + np.pi / 2
    if side == "back":
        return t0 + np.pi / 2, t0 + 3 * np.pi / 2
    return 0.0, 2 * np.pi


def cylinder(ax, field=None, radius: float = 1.0, span=(0.0, 1.0), axis: str = "z", center=(0.0, 0.0),
             side: str = "front", n_theta: int = 160, n_axial: int = 128, cmap=None, norm=None, color=None,
             alpha: float = 1.0, lighten: float = 0.0, zorder: float | None = None, rasterized: bool = True):
    """The wall of a cylinder (a pipe of this radius along axis over span), coloured by field: a callable f(x, y, z),
    a 2D array (n_t x n_s) of node values at theta = 2 pi j / n_t (periodic) and n_s axial nodes over span, or None
    with one colour. side "front" draws the half wall facing the viewer (opaque pipe), "back" the far half seen from
    inside (open pipe, behind the content) and "full" the whole wall. Returns the artist."""
    th = _theta_range(ax, axis, side)
    (X, Y, Z), T = cylinder_grid(radius, span, axis, center, th, n_theta, n_axial)
    V = None
    if callable(field):
        V = np.broadcast_to(field(X, Y, Z), X.shape)
    elif field is not None:
        a = np.asarray(field, float)
        nt, ns = a.shape
        pad = 3
        ap = np.concatenate([a[-pad:], a, a[:pad]], axis=0)                       # periodic in theta
        ti = np.mod(T, 2 * np.pi) / (2 * np.pi) * nt + pad
        si = (np.linspace(0, ns - 1, n_axial)[None, :] * np.ones_like(T))
        V = ndimage.map_coordinates(ap, [ti, si], order=1, mode="nearest")
    zorder = zorder if zorder is not None else (Z_BACK if side == "back" else Z_FRONT)
    return surface(ax, X, Y, Z, V, cmap=cmap, norm=norm, color=color, alpha=alpha, lighten=lighten, zorder=zorder,
                   rasterized=rasterized)


def disk(ax, field=None, radius: float = 1.0, at: float = 0.0, axis: str = "z", center=(0.0, 0.0),
         n_r: int = 96, n_theta: int = 160, cmap=None, norm=None, color=None, alpha: float = 1.0,
         lighten: float = 0.0, zorder: float = Z_FRONT, rasterized: bool = True):
    """A disk normal to axis at coordinate at (an end cap or a cross-section of a pipe), coloured by field: a
    callable f(x, y, z), a 2D array (n_r x n_theta) on the polar grid (r from 0 to radius, theta from 0 to 2 pi
    inclusive, measured as in cylinder_grid) or None with one colour."""
    a = _AXIS[axis]
    p, q = _CROSS[a]
    R, T = np.meshgrid(np.linspace(0, radius, n_r), np.linspace(0, 2 * np.pi, n_theta), indexing="ij")
    xyz = [None, None, None]
    xyz[a] = np.full_like(R, at)
    xyz[p] = center[0] + R * np.cos(T)
    xyz[q] = center[1] + R * np.sin(T)
    V = None
    if callable(field):
        V = np.broadcast_to(field(*xyz), R.shape)
    elif field is not None:
        V = resample(field, R.shape, 1)
    return surface(ax, *xyz, V, cmap=cmap, norm=norm, color=color, alpha=alpha, lighten=lighten, zorder=zorder,
                   rasterized=rasterized)


def visible_end(ax, span, axis: str = "z"):
    """The end of a cylinder along axis over span whose cap faces the viewer."""
    n = np.zeros(3)
    n[_AXIS[axis]] = 1.0
    return span[1] if facing(ax, n) > 0 else span[0]


def cylinder_edges(ax, radius: float = 1.0, span=(0.0, 1.0), axis: str = "z", center=(0.0, 0.0),
                   side: str = "front", color: str = EDGE_COLOR, lw: float = EDGE_LW, n: int = 241,
                   zorder: float = Z_FRONT_EDGES, rasterized: bool = False):
    """Outline of a cylinder: the two silhouette lines and the rims. For side "front" (opaque pipe) the rim at the
    hidden end shows only its visible half. For "back" or "full" both rims are whole."""
    a = _AXIS[axis]
    p, q = _CROSS[a]
    t0 = _silhouette_angle(ax, a)

    def pts(theta, s):
        theta = np.atleast_1d(theta)
        s = np.broadcast_to(s, theta.shape)
        xyz = np.empty(theta.shape + (3,))
        xyz[..., a] = s
        xyz[..., p] = center[0] + radius * np.cos(theta)
        xyz[..., q] = center[1] + radius * np.sin(theta)
        return xyz

    segs = [pts(np.array([t0 + np.pi / 2] * 2), np.array(span)), pts(np.array([t0 - np.pi / 2] * 2), np.array(span))]
    near_end = visible_end(ax, span, axis)
    for s in span:
        if side == "front" and s != near_end:
            segs.append(pts(np.linspace(t0 - np.pi / 2, t0 + np.pi / 2, n // 2 + 1), s))
        else:
            segs.append(pts(np.linspace(0, 2 * np.pi, n), s))
    col = Line3DCollection(segs, colors=color, linewidths=lw)
    col.set_capstyle("round")
    ax.add_collection3d(col, autolim=False)
    return _finish_artist(col, zorder, rasterized)


# ------------------------------------------------------------------------------------------------ streamlines
def seeds_jittered(bounds, n=4, margin: float = 0.1, jitter: float = 0.8, rng=0):
    """Seed points on a jittered grid with n points per axis (int or 3-tuple) inside the box, margin as a fraction of
    each side and jitter as a fraction of the grid spacing."""
    rng = np.random.default_rng(rng)
    b = np.asarray(bounds, float)
    n = (n,) * 3 if np.isscalar(n) else tuple(n)
    axes = []
    for (lo, hi), k in zip(b, n):
        L = hi - lo
        c = lo + L * (margin + (1 - 2 * margin) * (np.arange(k) + 0.5) / k)
        axes.append((c, L * (1 - 2 * margin) / k))
    G = np.stack(np.meshgrid(*[c for c, _ in axes], indexing="ij"), axis=-1).reshape(-1, 3)
    d = np.array([h for _, h in axes])
    return G + (rng.random(G.shape) - 0.5) * jitter * d


def seeds_plane(bounds, axis: str = "z", at: float | None = None, n=4, margin: float = 0.12):
    """Seed points on a regular n x n grid (int or pair) in the plane axis = at (default the middle of the box),
    margin as a fraction of each side."""
    b = np.asarray(bounds, float)
    i = _AXIS[axis]
    j, k = [m for m in range(3) if m != i]
    nj, nk = (n, n) if np.isscalar(n) else n
    cj = b[j, 0] + (b[j, 1] - b[j, 0]) * (margin + (1 - 2 * margin) * (np.arange(nj) + 0.5) / nj)
    ck = b[k, 0] + (b[k, 1] - b[k, 0]) * (margin + (1 - 2 * margin) * (np.arange(nk) + 0.5) / nk)
    J, K = np.meshgrid(cj, ck, indexing="ij")
    P = np.empty((J.size, 3))
    P[:, i] = 0.5 * (b[i, 0] + b[i, 1]) if at is None else at
    P[:, j], P[:, k] = J.ravel(), K.ravel()
    return P


def velocity_from_grid(u, v, w, bounds, method: str = "linear"):
    """A velocity callable P (m, 3) -> (m, 3) from node arrays u, v, w (nx, ny, nz) spanning the box."""
    b = np.asarray(bounds, float)
    grids = [np.linspace(lo, hi, s) for (lo, hi), s in zip(b, np.shape(u))]
    f = [RegularGridInterpolator(grids, np.asarray(c, float), method=method, bounds_error=False, fill_value=None)
         for c in (u, v, w)]
    return lambda P: np.stack([g(P) for g in f], axis=-1)


def integrate_streamlines(velocity, seeds, bounds, step: float | None = None, length: float | None = None,
                          direction: str = "both", min_speed: float = 1e-9, min_points: int = 5):
    """Streamlines by RK4 integration of dx/ds = u/|u| (arclength s) from each seed, forward and backward, for
    length per direction (default 0.6 x the shortest side) with step (default 1/250 of the shortest side), stopping
    where a line leaves the box or |u| < min_speed. velocity is a vectorized callable P (m, 3) -> (m, 3) in data
    coordinates, for example the exact velocity. Returns a list of (points (k, 3), speed (k,)) per seed."""
    b = np.asarray(bounds, float)
    Lmin = float(np.min(b[:, 1] - b[:, 0]))
    step = step or Lmin / 250
    length = length or 0.6 * Lmin
    nsteps = max(int(np.ceil(length / step)), 1)
    step = length / nsteps                                                     # exact length per direction
    seeds = np.atleast_2d(np.asarray(seeds, float))

    def unit(P):
        U = np.asarray(velocity(P), float)
        s = np.linalg.norm(U, axis=-1)
        return U / np.maximum(s, 1e-300)[:, None], s

    def inside(P):
        return np.all((P >= b[:, 0] - 1e-12) & (P <= b[:, 1] + 1e-12), axis=-1)

    halves = {}
    for sign in ((1.0,) if direction == "forward" else (-1.0,) if direction == "backward" else (1.0, -1.0)):
        P = seeds.copy()
        alive = inside(P)
        track = [np.where(alive[:, None], P, np.nan)]
        for _ in range(nsteps):
            k1, s1 = unit(P)
            k2, _ = unit(P + 0.5 * sign * step * k1)
            k3, _ = unit(P + 0.5 * sign * step * k2)
            k4, _ = unit(P + sign * step * k3)
            Pn = P + sign * step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            alive &= inside(Pn) & (s1 >= min_speed)
            P = np.where(alive[:, None], Pn, P)
            track.append(np.where(alive[:, None], Pn, np.nan))
            if not alive.any():
                break
        halves[sign] = np.stack(track, axis=1)                                 # (m, steps + 1, 3)
    lines = []
    for i in range(len(seeds)):
        parts = []
        if -1.0 in halves:
            h = halves[-1.0][i]
            h = h[: _first_nan(h)]
            parts.append(h[::-1])
        if 1.0 in halves:
            h = halves[1.0][i]
            h = h[: _first_nan(h)]
            parts.append(h[1:] if parts else h)
        pts = np.concatenate(parts, axis=0) if parts else np.empty((0, 3))
        if len(pts) >= min_points:
            lines.append((pts, np.linalg.norm(np.asarray(velocity(pts), float), axis=-1)))
    return lines


def _first_nan(h):
    bad = ~np.isfinite(h).all(axis=-1)
    return int(np.argmax(bad)) if bad.any() else len(h)


def draw_streamlines(ax, lines, cmap=None, norm=None, color=None, lw: float = 0.8, halo: float = 0.4,
                     halo_color: str = HALO_COLOR, alpha: float = 1.0, zorder: float = Z_LINES,
                     rasterized: bool = True, fade: float = 0.0, taper: float = 0.0):
    """Streamlines as one Line3DCollection: each line is coloured along its length by the scalar given with its
    points (the speed) through cmap and norm, or in one colour, over a dark halo halo pt wider (halo=0 for none). The
    lines are drawn from the farthest to the nearest, each over its own halo, so nearer lines pass in front. For
    depth, fade blends the colours of the farthest parts toward white by that fraction and taper thins them by that
    fraction (both grow linearly from the nearest to the farthest corner of the box)."""
    if not lines:
        return None
    if fade or taper:
        corners = np.array(list(itertools.product(*np.asarray(bounds_of(ax), float))), float)
        dc = depth(ax, corners)
        d_lo, d_span = dc.min(), max(np.ptp(dc), 1e-12)
    cmap = mpl.colormaps[cmap or ws.CMAP_SPEED] if not isinstance(cmap, mcolors.Colormap) else cmap
    if norm is None and color is None:
        allv = np.concatenate([s for _, s in lines])
        norm = Normalize(allv.min(), allv.max())
    order = np.argsort([depth(ax, p).mean() for p, _ in lines])                # far to near
    segs, cols, lws = [], [], []
    halo_rgba = mcolors.to_rgba(halo_color, alpha)
    for i in order:
        p, s = lines[i]
        sg = np.stack([p[:-1], p[1:]], axis=1)
        if fade or taper:                                          # 0 at the nearest corner, 1 at the farthest
            far = 1.0 - np.clip((depth(ax, sg.mean(axis=1)) - d_lo) / d_span, 0.0, 1.0)
        w = lw * (1.0 - taper * far) if taper else np.full(len(sg), lw)
        if halo > 0:
            hc = np.tile(halo_rgba, (len(sg), 1))
            if fade:
                hc[:, :3] += (1.0 - hc[:, :3]) * (fade * far)[:, None]
            segs.append(sg)
            cols.append(hc)
            lws.append(w + halo)
        segs.append(sg)
        if color is not None:
            c = np.tile(mcolors.to_rgba(color, alpha), (len(sg), 1))
        else:
            c = to_rgba(0.5 * (s[:-1] + s[1:]), cmap, norm, alpha)
        if fade:
            c[:, :3] += (1.0 - c[:, :3]) * (fade * far)[:, None]
        cols.append(c)
        lws.append(w)
    col = Line3DCollection(np.concatenate(segs), colors=np.concatenate(cols), linewidths=np.concatenate(lws))
    col.set_capstyle("round")
    col.set_joinstyle("round")
    ax.add_collection3d(col, autolim=False)
    return _finish_artist(col, zorder, rasterized)


def streamlines(ax, velocity, seeds, bounds=None, cmap=None, norm=None, step: float | None = None,
                length: float | None = None, **kw):
    """integrate_streamlines then draw_streamlines (keywords go to draw_streamlines). Returns (artist, lines)."""
    lines = integrate_streamlines(velocity, seeds, bounds or bounds_of(ax), step=step, length=length)
    return draw_streamlines(ax, lines, cmap=cmap, norm=norm, **kw), lines


def split_lines(lines, axis: str, at: float):
    """The streamlines cut by the plane axis = at into the parts below and above it (two lists), so that the part
    behind an opaque cut can be drawn under it and the part in front over it."""
    i = _AXIS[axis]
    low, high = [], []
    for p, s in lines:
        side = p[:, i] >= at
        edges = np.flatnonzero(np.diff(side.astype(int))) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(p)]):
            if b - a >= 2:
                (high if side[a] else low).append((p[a:b], s[a:b]))
    return low, high


def pick_lines(lines, n: int | None, min_points: int = 8):
    """At most n of the streamlines, evenly spread over their order (the seed order), after dropping lines with fewer
    than min_points vertices. n=None keeps all."""
    keep = [ln for ln in lines if len(ln[0]) >= min_points]
    if n is None or len(keep) <= n:
        return keep
    idx = np.unique(np.round(np.linspace(0, len(keep) - 1, n)).astype(int))
    return [keep[i] for i in idx]


def lines_from_arrays(xyz, value, line):
    """Streamlines from flat arrays as the build data store them: vertices (m, 3), a value per vertex (the speed)
    and the line index of each vertex, vertices in order along each line."""
    xyz, value, line = np.asarray(xyz, float), np.asarray(value, float), np.asarray(line)
    out = []
    for k in np.unique(line):
        sel = line == k
        if sel.sum() >= 2:
            out.append((xyz[sel], value[sel]))
    return out


def lines_to_table(lines):
    """Streamlines as a long table (line, x, y, z, speed) for source data."""
    import pandas as pd
    rows = [pd.DataFrame({"line": i, "x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "speed": s})
            for i, (p, s) in enumerate(lines)]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["line", "x", "y", "z", "speed"])


def table_to_lines(df, value: str = "speed"):
    """The streamlines of a long table written by lines_to_table (or with another value column)."""
    return [(g[["x", "y", "z"]].to_numpy(float), g[value].to_numpy(float)) for _, g in df.groupby("line", sort=True)]


# ------------------------------------------------------------------------------------------------ isosurfaces
def isosurface(ax, volume, level: float, bounds=None, color=None, values=None, cmap=None, norm=None, light=None,
               ambient: float = 0.45, diffuse: float = 0.55, specular: float = 0.15, shininess: float = 24.0,
               alpha: float = 1.0, step_size: int = 1, upsample: int = 1, zorder: float = Z_MID,
               rasterized: bool = True):
    """The surface volume = level (marching cubes of scikit-image on node values (nx, ny, nz) spanning the box),
    drawn as triangles in one colour, or coloured by values (a 3D array of the same shape, read at the triangle
    centres) through cmap and norm, and shaded by a LightSource fixed to the camera (camera_light) with ambient,
    diffuse and specular terms, two-sided. upsample > 1 refines the volume by cubic splines first (smoother surface,
    more triangles), step_size > 1 coarsens the marching cubes. Returns the artist (None if the level is not
    crossed)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage import measure
    b = np.asarray(bounds or bounds_of(ax), float)
    vol = np.asarray(volume, float)
    if upsample > 1:
        vol = ndimage.zoom(vol, upsample, order=3, mode="nearest", grid_mode=False)
        if values is not None:
            values = ndimage.zoom(np.asarray(values, float), upsample, order=3, mode="nearest", grid_mode=False)
    if not (np.nanmin(vol) < level < np.nanmax(vol)):
        return None
    spacing = tuple((hi - lo) / (s - 1) for (lo, hi), s in zip(b, vol.shape))
    verts, faces, normals, _ = measure.marching_cubes(vol, level, spacing=spacing, step_size=step_size,
                                                      allow_degenerate=False)
    verts = verts + b[:, 0]
    tri = verts[faces]                                                         # (F, 3, 3)
    sc = _scale(ax)
    n = normals[faces].mean(axis=1) / sc                                       # normals to box coordinates
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    eye = eye_vector(ax)
    n *= np.where(n @ eye < 0, -1.0, 1.0)[:, None]                             # two-sided: face the viewer
    L = np.asarray((light or camera_light(ax)).direction, float)
    h = (L + eye) / np.linalg.norm(L + eye)
    lam = np.clip(n @ L, 0, 1)
    spec = np.clip(n @ h, 0, 1) ** shininess
    if values is not None:
        idx = ((tri.mean(axis=1) - b[:, 0]) / np.asarray(spacing)).T
        vals = ndimage.map_coordinates(np.asarray(values, float), idx, order=1, mode="nearest")
        base = to_rgba(vals, cmap, norm, alpha)
    else:
        base = np.tile(mcolors.to_rgba(color or ws.WANO_LIGHT, alpha), (len(tri), 1))
    rgb = base[:, :3] * (ambient + diffuse * lam)[:, None] + specular * spec[:, None]
    fc = np.column_stack([np.clip(rgb, 0, 1), base[:, 3]])
    col = Poly3DCollection(tri, facecolors=fc, edgecolors="none", linewidths=0, antialiased=False)
    ax.add_collection3d(col, autolim=False)
    return _finish_artist(col, zorder, rasterized)


# ------------------------------------------------------------------------------------------------ points, edges, labels
def sensors(ax, xyz, size: float = 9.0, color: str = ws.REFERENCE, edge: str = "white", lw: float = 0.6,
            zorder: float = Z_SENSORS, rasterized: bool = False, **kw):
    """Sensor positions (m, 3) as black dots with white edges (size in pt^2), drawn above the render."""
    P = np.atleast_2d(np.asarray(xyz, float))
    P = P[np.argsort(depth(ax, P))]                                            # far to near
    art = ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=size, c=color, edgecolors=edge, linewidths=lw,
                     depthshade=False, **kw)
    return _finish_artist(art, zorder, rasterized)


def box_edges(ax, bounds=None, side: str = "back", color: str = EDGE_COLOR, lw: float | None = None,
              zorder_back: float = Z_BACK_EDGES, zorder_front: float = Z_FRONT_EDGES):
    """The edges of the box as thin lines. side="back" (open box): the three edges at the far corner lie behind the
    content (rasterized with the render) and the nine others in front (vector). side="front" (opaque block): the
    three edges at the far corner are hidden. Returns (back, front) collections (back is None for side="front")."""
    lw = EDGE_LW if lw is None else lw
    b = np.asarray(bounds or bounds_of(ax), float)
    eye = eye_vector(ax) / _scale(ax)
    far = np.array([b[i, 0] if eye[i] > 0 else b[i, 1] for i in range(3)])
    back, front = [], []
    for i in range(3):
        j, k = [m for m in range(3) if m != i]
        for vj, vk in itertools.product(b[j], b[k]):
            p0 = np.empty(3)
            p0[i], p0[j], p0[k] = b[i, 0], vj, vk
            p1 = p0.copy()
            p1[i] = b[i, 1]
            at_far = np.isclose(vj, far[j]) and np.isclose(vk, far[k])
            (back if at_far else front).append(np.stack([p0, p1]))
    out = []
    for segs, z, show in ((back, zorder_back, side == "back"), (front, zorder_front, True)):
        if not show:
            out.append(None)
            continue
        col = Line3DCollection(segs, colors=color, linewidths=lw)
        col.set_capstyle("projecting")
        ax.add_collection3d(col, autolim=False)
        out.append(_finish_artist(col, z, rasterized=z == zorder_back))
    return tuple(out)


def _label_anchors(ax, bounds, offset):
    """3D anchors of the axis names: x and y next to the bottom edges nearest the viewer, z next to the vertical
    edge at the left of the silhouette, each pushed outward by offset (fraction of the box size)."""
    b = np.asarray(bounds, float)
    sc = _scale(ax)
    right, up, eye = view_vectors(ax.elev, ax.azim, ax.roll)
    e = eye / sc
    size = np.max(np.asarray(_state(ax)["aspect"], float))
    d = offset * size / sc                                                     # data offset per axis
    zb = 0 if eye[2] >= 0 else 1                                               # bottom edge seen from above
    anchors = {}
    for i in (0, 1):
        j = 1 - i
        near_j = 1 if e[j] > 0 else 0
        p = np.empty(3)
        p[i] = b[i].mean()
        p[j] = b[j, near_j] + (d[j] if near_j else -d[j])
        p[2] = b[2, zb] + (-d[2] if zb == 0 else d[2])
        anchors[i] = p
    corners = list(itertools.product((0, 1), (0, 1)))
    cx, cy = min(corners, key=lambda c: (b[0, c[0]] * sc[0]) * right[0] + (b[1, c[1]] * sc[1]) * right[1])
    p = np.array([b[0, cx], b[1, cy], b[2].mean()])
    out_dir = -right[:2] / np.linalg.norm(right[:2])                           # toward screen left, box units
    p[0] += out_dir[0] * offset * size / sc[0]
    p[1] += out_dir[1] * offset * size / sc[1]
    anchors[2] = p
    return anchors


def axis_labels(ax, labels=("$x$", "$y$", "$z$"), bounds=None, offset: float = 0.05, fontsize: float = ws.FS_TEXT,
                color: str = ws.INK):
    """Axis names next to three outer edges of the box (x and y below the nearest bottom edges, z left of the box).
    Returns the texts."""
    b = bounds or bounds_of(ax)
    anchors = _label_anchors(ax, b, offset)
    out = []
    for i, s in enumerate(labels):
        if not s:
            continue
        p = anchors[i]
        t = ax.text(p[0], p[1], p[2], s, fontsize=fontsize, color=color, ha="center", va="center", zorder=9)
        t.set_clip_on(False)
        out.append(t)
    st = _state(ax)
    st["label_points"] = np.array([anchors[i] for i, s in enumerate(labels) if s])
    st["label_pad_pt"] = 0.6 * fontsize
    return out


def axis_triad(ax, origin=None, length: float = 0.2, labels=("$x$", "$y$", "$z$"), color: str = ws.INK,
               lw: float = 0.8, fontsize: float = ws.FS_TEXT, gap: float = 0.3, push: float = 0.1):
    """Three short axis lines with their names beyond the tips, for domains that are not boxes (pipes): from origin
    (default the bottom corner of the bounding box at the screen's lower left, pushed outward by push), length and
    push as fractions of the median box side and gap as a fraction of length between tip and name. Returns the
    texts."""
    b = np.asarray(bounds_of(ax), float)
    sc = _scale(ax)
    right, up, eye = view_vectors(ax.elev, ax.azim, ax.roll)
    size = float(np.median(np.asarray(_state(ax)["aspect"], float)))
    if origin is None:
        zb = 0 if eye[2] >= 0 else 1
        corners = [np.array([b[0, i], b[1, j], b[2, zb]]) for i in (0, 1) for j in (0, 1)]
        o = min(corners, key=lambda c: (c * sc) @ right)
        o_box = o * sc - push * size * right - push * size * up                 # outward in box units
        origin = o_box / sc
    origin = np.asarray(origin, float)
    L = length * size / sc                                                     # data length per axis
    segs, texts, tips = [], [], []
    for i, s in enumerate(labels):
        tip = origin.copy()
        tip[i] += L[i]
        segs.append(np.stack([origin, tip]))
        if s:
            q = origin.copy()
            q[i] += L[i] * (1 + gap)
            t = ax.text(q[0], q[1], q[2], s, fontsize=fontsize, color=color, ha="center", va="center", zorder=9)
            t.set_clip_on(False)
            texts.append(t)
            tips.append(q)
    col = Line3DCollection(segs, colors=color, linewidths=lw)
    col.set_capstyle("round")
    ax.add_collection3d(col, autolim=False)
    _finish_artist(col, Z_FRONT_EDGES, False)
    st = _state(ax)
    st["label_points"] = np.vstack([origin[None, :]] + [np.atleast_2d(q) for q in tips])
    st["label_pad_pt"] = 0.6 * fontsize
    return texts


def _projected(ax, P):
    ax.apply_aspect()
    u, v, _ = proj3d.proj_transform(P[:, 0], P[:, 1], P[:, 2], ax.get_proj())
    return ax.transData.transform(np.column_stack([u, v]))


def fit_box(ax, margin_mm: float = 1.0, points=None, box: bool = True):
    """Zoom and pan the render so that the projected box (box=False leaves it out, for example for a pipe given
    by cylinder_points), the axis names and any extra points (m, 3) fill the rectangle the axes was created with,
    centred, margin_mm inside its tighter side. Clipping is switched off for every artist of the axes, because
    matplotlib clips a 3D axes to a centred square. Call it last, after all artists are added. View or aspect changes
    afterwards undo it. Returns the zoom."""
    fig = ax.figure
    st = _state(ax)
    if st.get("rect") is None:
        st["rect"] = ax.get_position(original=True).frozen()
    rect = st["rect"]
    ax.set_position(rect)
    ax.set_top_view()                                                          # default 2D view limits
    R = rect.transformed(fig.transFigure)
    groups = []                                                                # (points, pad in display units)
    if box:
        groups.append((np.array(list(itertools.product(*np.asarray(bounds_of(ax), float))), float), 0.0))
    if points is not None and len(points):
        groups.append((np.atleast_2d(np.asarray(points, float)), 0.0))
    lp = st.get("label_points")
    if lp is not None and len(lp):
        groups.append((lp, st.get("label_pad_pt", 0.6 * ws.FS_TEXT) / 72 * fig.dpi))
    if not groups:
        raise ValueError("fit_box needs the box, points or axis names")
    m = margin_mm * ws.MM * fig.dpi

    def extents():
        lo, hi = [], []
        for P, pad in groups:
            D = _projected(ax, P)
            lo.append(D.min(axis=0) - pad)
            hi.append(D.max(axis=0) + pad)
        return np.min(lo, axis=0), np.max(hi, axis=0)

    for _ in range(12):
        lo, hi = extents()
        w, h = hi - lo
        f = min((R.width - 2 * m) / w, (R.height - 2 * m) / h)
        if abs(f - 1) < 1e-4:
            break
        st["zoom"] *= f
        ax.set_box_aspect(st["aspect"], zoom=st["zoom"])
    lo, hi = extents()
    c = 0.5 * (lo + hi)
    dx, dy = (R.x0 + R.x1) / 2 - c[0], (R.y0 + R.y1) / 2 - c[1]               # display units
    vl, bb = ax.viewLim, ax.bbox                                               # centre by panning the 2D view, so
    sx, sy = vl.width / bb.width, vl.height / bb.height                        # the axes stays inside the rectangle
    vl.intervalx = (vl.x0 - dx * sx, vl.x1 - dx * sx)
    vl.intervaly = (vl.y0 - dy * sy, vl.y1 - dy * sy)
    ax.stale = True
    for art in ax.get_children():
        art.set_clip_on(False)
    if st.get("keeper") is None:                     # keeps the rectangle inside a tight bounding box
        st["keeper"] = fig.add_artist(Rectangle((rect.x0, rect.y0), rect.width, rect.height, fill=False,
                                                edgecolor="none", linewidth=0, transform=fig.transFigure))
    return st["zoom"]


def finish(ax, side: str = "back", edges: bool = True, labels=("$x$", "$y$", "$z$"), margin_mm: float = 1.0,
           points=None, edge_lw: float | None = None):
    """For a box: box edges (side as in box_edges, edge_lw thick), axis names (labels=None for none) and fit_box."""
    if edges:
        box_edges(ax, side=side, lw=edge_lw)
    if labels:
        axis_labels(ax, labels)
    return fit_box(ax, margin_mm=margin_mm, points=points)


def finish_cylinder(ax, radius: float = 1.0, span=(0.0, 1.0), axis: str = "z", center=(0.0, 0.0),
                    side: str = "front", labels=("$x$", "$y$", "$z$"), margin_mm: float = 1.0):
    """For a pipe: cylinder_edges, an axis triad (labels=None for none) and fit_box on the cylinder alone."""
    cylinder_edges(ax, radius, span, axis, center, side=side)
    if labels:
        axis_triad(ax, labels=labels)
    return fit_box(ax, margin_mm=margin_mm, points=cylinder_points(radius, span, axis, center), box=False)


def colorbar(fig, cmap, norm, rect, label: str | None = None, orientation: str = "horizontal", ticks=None,
             ticklabels=None, extend: str = "neither", label_size: float | None = None, label_on: str | None = None,
             fmt=None, lighten: float = 0.0, tick_size: float | None = None):
    """A slim colour bar for a render, in the rectangle (x, y, w, h) in mm from the top left corner of the figure:
    9.5 pt tick labels, the label at label_size (default 10.5 pt) below a horizontal bar (label_on="top" above it,
    label_on="left" on the same line to its left, which suits a symbol such as $p$) or beside a vertical one
    (label_on="top": upright above it, for a symbol). fmt
    defaults to wano_style.signed (true minus sign, no trailing zeros) on a linear scale. lighten matches faces drawn
    with the same lighten. The colour ramp is rasterized. Returns the Colorbar."""
    if fmt is None and not isinstance(norm, mcolors.LogNorm):
        fmt = ws.signed
    cax = ws.axes_mm(fig, *rect)
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    if lighten:
        cmap = lighten_cmap(cmap, lighten)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation=orientation, extend=extend,
                      ticks=ticks, format=fmt)
    cb.outline.set_linewidth(ws.LW_MIN)
    cb.ax.tick_params(which="major", width=ws.LW_MIN, length=2.0, labelsize=tick_size or ws.FS_TICK, pad=1.5)
    cb.ax.minorticks_off()
    if cb.solids is not None:
        cb.solids.set_rasterized(True)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    if label:
        if orientation == "horizontal" and label_on == "left":
            cax.text(-1.4 / rect[2], 0.5, label, transform=cax.transAxes, ha="right", va="center",
                     fontsize=label_size or ws.FS_LABEL, color=ws.INK)
        elif orientation == "vertical" and label_on == "top":                  # upright above a vertical bar
            cax.text(0.5, 1.0 + 1.2 / rect[3], label, transform=cax.transAxes, ha="center", va="bottom",
                     fontsize=label_size or ws.FS_LABEL, color=ws.INK)
        else:
            cb.set_label(label, fontsize=label_size or ws.FS_LABEL, labelpad=2.0)
            if orientation == "horizontal" and label_on == "top":
                cax.xaxis.set_label_position("top")
    return cb


def colorbar_below(fig, rect, cmap, norm, label: str | None = None, frac: float = 0.62, gap: float = 0.8,
                   height: float = 1.6, shift: float = 0.0, label_on: str | None = "left", **kw):
    """A horizontal colour bar centred under a render: rect is the rectangle (x, y, w, h) of the render in mm, the
    bar is frac of its width and height mm high, gap mm below it and shifted right by shift mm (to make room for a
    label on its left). The tick labels reach about 4.5 mm below the bar. Other keywords go to colorbar (ticks, fmt,
    lighten, extend). Returns the Colorbar."""
    x, y, w, h = rect
    bw = frac * w
    return colorbar(fig, cmap, norm, (x + 0.5 * (w - bw) + shift, y + h + gap, bw, height), label,
                    label_on=label_on, **kw)


# ------------------------------------------------------------------------------------------------ one-call renders
def _finish_box(ax, m, side, labels, edges=True):
    if edges:
        box_edges(ax, side=side, lw=m["edge_lw"])
    lab = m["labels"] if labels == "auto" else labels
    if lab:
        axis_labels(ax, lab)
    fit_box(ax, margin_mm=m["margin_mm"])
    return ax


def field_box(fig, rect, field, bounds, cmap=None, norm=None, mode="normal", shade=None, lighten: float = 0.0,
              labels="auto", view=None, order: int = 3, n: int | None = None):
    """A box with a scalar field on its three visible faces, in the rectangle (x, y, w, h) in mm: an opaque block
    with its front edges. field is a callable f(x, y, z), a 3D array of node values spanning the box or a dictionary
    face -> 2D array (the faces of the build data). mode is "normal" or "small" (MODES). labels are the axis names
    ("auto": those of the mode, None: none). shade darkens the two side faces a little (True or a dictionary, see
    SHADE). Returns the axes."""
    m = settings(mode, n=n)
    ax = axes3d(fig, rect, bounds, view=view)
    box_faces(ax, field, side="front", n=m["n"], cmap=cmap, norm=norm, lighten=lighten, order=order, shade=shade)
    return _finish_box(ax, m, "front", labels)


def cutaway_box(fig, rect, field, bounds, cut=0.5, cmap=None, norm=None, mode="normal", shade=True,
                lighten: float = 0.0, labels="auto", view=None, order: int = 3, n: int | None = None):
    """A box with the octant nearest the viewer cut away, so that the field shows on the outer faces and inside the
    volume, in the rectangle (x, y, w, h) in mm. field is a callable f(x, y, z), a 3D array of node values spanning
    the box, or the patches of cutaway_patches or table_to_patches (figure scripts that read source data). cut is
    the fraction of each edge that is cut away. Returns the axes."""
    m = settings(mode, n=n)
    ax = axes3d(fig, rect, bounds, view=view)
    is_patches = isinstance(field, dict) and all(isinstance(v, dict) and "V" in v for v in field.values())
    patches = field if is_patches else cutaway_patches(field, bounds, cut=cut, n=m["n"], ax=ax, order=order)
    draw_patches(ax, patches, cmap=cmap, norm=norm, lighten=lighten, shade=shade)
    cutaway_edges(ax, cut, bounds, lw=m["edge_lw"])
    return _finish_box(ax, m, "front", labels, edges=False)


def stream_box(fig, rect, lines, bounds, cmap=None, norm=None, color=None, mode="normal", back=BACK_COLOR,
               back_cmap=None, back_norm=None, back_lighten: float = 0.5, fade: float = 0.3, taper: float = 0.0,
               labels="auto", view=None, max_lines="auto", sensors_xyz=None, lw: float | None = None):
    """Streamlines coloured by speed inside an open box, in the rectangle (x, y, w, h) in mm. lines is a list of
    (points (k, 3), speed (k,)) as integrate_streamlines, table_to_lines or lines_from_arrays return. The three far
    faces carry a neutral colour (back, None for no faces) or a scalar field (back = callable, 3D array or dictionary
    of faces, with back_cmap, back_norm and back_lighten), which shows the velocity together with the temperature or
    the pressure. max_lines thins the lines ("auto": the mode's limit, None: all). fade lightens the far lines.
    sensors_xyz adds sensor dots. Returns the axes."""
    m = settings(mode)
    ax = axes3d(fig, rect, bounds, view=view)
    if back is not None:
        if isinstance(back, str):
            box_faces(ax, lambda x, y, z: np.zeros_like(x), n=2, cmap=mcolors.ListedColormap([back]),
                      norm=Normalize(-1, 1))
        else:
            box_faces(ax, back, n=m["n"], cmap=back_cmap, norm=back_norm, lighten=back_lighten)
    lines = pick_lines(lines, m["max_lines"] if max_lines == "auto" else max_lines)
    draw_streamlines(ax, lines, cmap=cmap or ws.CMAP_SPEED, norm=norm, color=color, lw=lw or m["line_lw"],
                     halo=m["halo"], fade=fade, taper=taper)
    if sensors_xyz is not None:
        sensors(ax, sensors_xyz, size=m["sensor"])
    return _finish_box(ax, m, "back", labels)
