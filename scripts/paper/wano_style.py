r"""Shared style of the figures of the paper and access to their source data.

Import this module first in each figure script:

    from wano_style import *                  # noqa: F401,F403
    fig = new_figure(200)                     # 180 mm wide, 200 mm tall (at most 235 mm)
    ax = axes_mm(fig, 16, 8, 74, 52)          # left, top, width and height in mm from the top left corner
    panel_letter(fig, "a", 1, 2)              # 12.5 pt bold lowercase letter with its top left corner at (1, 2) mm
    eq(fig, 100, 30, r"N=\mathrm{clip}\left(\mathrm{round}(10\,\sigma_1),\,4,\,20\right)")   # displayed formula
    save(fig, "Fig2")                         # Fig2.pdf, Fig2.png and Fig2.tiff as $WANO_FIGURE_FORMATS asks

The figure folder is $WANO_FIGURE_DIR (default <repository>/figures). $WANO_FIGURE_FORMATS is a comma-separated choice
of pdf, png, svg and tiff (default pdf,png, also when it is empty). source(name) reads source_data/<name>.csv or
source_data/<name>.csv.gz next to this file. flows.csv next to this file lists the 29 benchmark flows and the 15 DNS
flows (id, key, family, dimension, sigma1). render3d.py next to this file draws the three-dimensional renders.

Rules kept here so that all figures agree (Nature Communications, 180 mm wide and at most 235 mm tall at final size):
- Text in Arial: panel letters 12.5 pt bold lowercase, axis labels and panel titles 10.5 pt, tick labels, keys and
  annotations 9.5 pt, nothing below 9 pt (save() reports any smaller text). Sub- and superscripts are 0.8 of their
  base size.
- Mathematics in STIX through mathtext (mathtext.fontset = "stix"): every symbol is written in math mode ($t$,
  $\sigma_1$, $\mathrm{Re}$, $\mathbf{u}$), so that a symbol looks the same in a label and in a formula. Words,
  numbers and units stay outside the dollar signs and are set in Arial. A formula shown in a figure is a displayed
  formula placed with eq(): fractions with \frac, sums with \sum, brackets with \left and \right, means with
  \langle and \rangle, upright operator names (\mathrm{clip}), bold vectors (\mathbf{u}). Never a formula typed
  as running text with a slash.
- A panel holds little: at most 4 or 5 panels per figure, at least 4 mm of white space between panels, no text
  touching a line, a marker or other text.
- Lines 0.6-1.2 pt.
- PDF with editable text (TrueType, fonttype 42), vector lines and 3D renders rasterized inside it at 1200 dpi.
  TIFF (LZW compression) at 1200 dpi, PNG at 800 dpi.
- WANO is purple and the only coloured method. Comparators are greys or black that differ by shade, line style and
  marker.
- Flows are named by family letter and rank of sigma1 (P1 ... O5, DNS1 ... DNS15). flow_label() prints the
  three-dimensional flows in bold. The families (P, I, T, S, O) use Okabe-Ito hues without vermillion, each with its
  own marker shape. DNS flows are black hexagons.
- Fields: speed on cividis, pressure and temperature on diverging blue-white-red maps with zero in white (FIELD_CMAP),
  errors on a sequential map with a logarithmic scale.
- No figure uses red and green together. Pulse markers are black or dark grey (EVENT), vermillion (EVENT_ORANGE) only
  in a figure without green. No rainbow colormaps.

Shared drawing helpers: canvas_mm (a millimetre canvas over the figure), eq (displayed formulas), flow_label and the
flow table, family_handles, window_strip and event_marks (time windows and pulses on a time axis), nn_glyph and
deeponet_glyph (network drawings), round_box, arrow and warm_arrow.
"""
from __future__ import annotations

import csv
import io
import os
import re
import sys
from collections import namedtuple
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")                               # headless rendering

import matplotlib.font_manager as fm         # noqa: E402
import matplotlib.pyplot as plt              # noqa: E402
from cycler import cycler                    # noqa: E402

HERE = Path(__file__).resolve().parent
FIG_DIR = Path(os.environ.get("WANO_FIGURE_DIR") or HERE.parents[1] / "figures")
SRC_DATA_DIR = HERE / "source_data"

# --- sizes ----------------------------------------------------------------------------------------------------
MM = 1 / 25.4                                # inches per millimetre
PT_PER_MM = 72 / 25.4
WIDTH_MM = 180.0                             # double-column width
MAX_HEIGHT_MM = 235.0
WIDTH_DOUBLE = WIDTH_MM * MM                 # inches
WIDTH_SINGLE = 88 * MM
MAX_HEIGHT = MAX_HEIGHT_MM * MM
DPI = 1200                                   # TIFF and the rasterized artists (3D renders) inside the PDF
DPI_PNG = int(os.environ.get("WANO_PNG_DPI") or 800)     # PNG only (the image placed in the Word manuscript)

FS_LETTER = 12.5                               # panel letters, bold lowercase
FS_LABEL = 10.5                                 # axis labels
FS_TITLE = 10.5                                 # panel titles
FS_TICK = 9.5                                  # tick labels
FS_LEGEND = 9.5                                # keys
FS_TEXT = 9.5                                  # annotations
FS_EQ = 10.5                                    # displayed formulas (eq)
FS_MIN = 9                                 # nothing smaller at final size
LW_MIN = 0.6                                 # line widths in pt
LW = 0.9
LW_MAX = 1.2
MATH_SCRIPT_SCALE = 0.8                      # mathtext sub- and superscripts (matplotlib default 0.7)

for _f in ("Arial.ttf", "Arial_Bold.ttf", "Arial_Italic.ttf", "Arial_Bold_Italic.ttf"):
    _p = Path("/usr/share/fonts/truetype/msttcorefonts") / _f
    if _p.exists():
        fm.fontManager.addfont(str(_p))

try:                                         # larger mathtext scripts, so that sigma_1 and 10^-2 stay legible
    import matplotlib._mathtext as _mathtext
    _mathtext.SHRINK_FACTOR = MATH_SCRIPT_SCALE
except (ImportError, AttributeError):        # pragma: no cover - other matplotlib layouts keep their default
    pass

# Mathematics is set in STIX. Two alphabets keep Arial inside a formula: \mathdefault{...} (matplotlib's own, the text
# font) and \mathsfbf{...} (Arial Bold, registered here), which flow_label() uses for the three-dimensional flows.
MATH_BOLD_SANS = r"\mathbf"                  # falls back to STIX Bold where the alphabet cannot be registered
try:
    _mathtext.Parser._fontnames.add("sfbf")
    _mathtext.StixFonts._fontmap["sfbf"] = "Arial:bold"
    MATH_BOLD_SANS = r"\mathsfbf"
except (NameError, AttributeError):          # pragma: no cover
    pass

# --- method colours -------------------------------------------------------------------------------------------
WANO = "#7851A9"            # WANO purple
WANO_DARK = "#5B3A87"
WANO_LIGHT = "#C9B9DD"
WANO_PALE = "#EBE5F2"
BLACK = "#000000"
SINGLE = "#8C939D"          # single network (the main comparator)
SINGLE_DARK = "#5F6670"
EQUAL = "#3F4650"           # equal windows (dashed lines, hollow markers)
GREYS = ("#1F2329", "#3F4650", "#5F6670", "#8C939D", "#B3B8BF", "#D5D8DC")   # dark to light
STRONG = {                  # stronger single networks
    "same steps": "#B3B8BF",
    "width 512": "#8C939D",
    "equal parameters": "#5F6670",
    "best single network": "#3F4650",
    "dense collocation": "#1F2329",
}
EVENT = "#333333"           # pulses, switches and hand-off failures (black or dark grey triangles)
EVENT_ORANGE = "#D55E00"    # vermillion for pulse markers, only in a figure without green
REFERENCE = "#111111"       # sensors, reference data
INK = "#222222"             # text
MUTED = "#6B7280"           # secondary text
METHOD_STYLE = {            # line and marker of each method (WANO coloured, comparators grey or black)
    "WANO": dict(color=WANO, ls="-", marker="o", mfc=WANO, mec=WANO),
    "single network": dict(color=SINGLE_DARK, ls="-", marker="s", mfc=SINGLE, mec=SINGLE_DARK),
    "equal windows": dict(color=EQUAL, ls="--", marker="D", mfc="white", mec=EQUAL),
}

# --- sigma1 bands -------------------------------------------------------------------------------------------
BAND_EDGES = (0.8, 1.2)
BAND_ONE_NET = "#EEF0F2"    # sigma1 < 0.8: WANO trains a single network
BAND_SINGLE = BAND_ONE_NET
BAND_MIDDLE = "#FFFFFF"     # 0.8 <= sigma1 < 1.2
BAND_SPLIT = "#F1ECF7"      # sigma1 >= 1.2
BANDS = ("<0.8", "0.8-1.2", ">=1.2")                       # the band column of the source data
BAND_LABEL = {                               # the symbol in math, numbers and relations in Arial
    "<0.8": r"$\sigma_1$ < 0.8",
    "0.8-1.2": r"0.8 ≤ $\sigma_1$ < 1.2",
    ">=1.2": r"$\sigma_1$ ≥ 1.2",
}
BAND_N_FLOWS = {"<0.8": 8, "0.8-1.2": 8, ">=1.2": 13}      # benchmark flows per band


def band_of(sigma1: float) -> str:
    """The band of a sensor index, as in the band column of the source data."""
    return BANDS[0] if sigma1 < BAND_EDGES[0] else BANDS[1] if sigma1 < BAND_EDGES[1] else BANDS[2]


# --- flow families: Okabe-Ito hue + marker (colour is never the only cue) ------------------------------------------
# A family is named by its letter, the first character of the flow ids: P, I, T, S, O, and DNS for the DNS flows.
# The dictionaries below are keyed by the letter and also accept a flow id ("I6"), a release key
# ("I6_abc_switching_3d") and the long family name.
FAMILY_LETTERS = ("P", "I", "T", "S", "O")
_FAMILY_NAME = {
    "P": "Periodic or pulsating forcing",
    "I": "Impulsive events",
    "T": "Bulk translation",
    "S": "Shear transients",
    "O": "Onset or merger",
    "DNS": "DNS flows",
}
_FAMILY_ALIAS = {name.lower(): k for k, name in _FAMILY_NAME.items()}
_FAMILY_ALIAS.update({"periodic or pulsating": "P", "dns": "DNS", "direct numerical simulation": "DNS"})
_FLOW_ID_RE = re.compile(r"^(DNS|[PITSO])(\d+)(?:_.*)?$")


def family_letter(name: str) -> str:
    """The family letter (P, I, T, S, O or DNS) of a family given by letter or name, or of a flow given by id or key."""
    if name in _FAMILY_NAME:
        return name
    key = str(name).strip().lower()
    if key in _FAMILY_ALIAS:
        return _FAMILY_ALIAS[key]
    m = _FLOW_ID_RE.match(str(name))
    if m:
        return m.group(1)
    raise KeyError(name)


class _ByFamily(dict):
    """A dictionary keyed by family letter that resolves the other names of a family (family_letter)."""

    def __missing__(self, key):
        return dict.__getitem__(self, family_letter(key))

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


FAMILY_NAME = _ByFamily(_FAMILY_NAME)                                   # "Impulsive events"
FAMILY_LABEL = _ByFamily({**_FAMILY_NAME, "P": "Periodic or pulsating"})   # short, for keys
FAMILY_COLOR = _ByFamily({
    "P": "#0072B2",          # blue
    "I": "#E69F00",          # orange
    "T": "#009E73",          # bluish green
    "S": "#56B4E9",          # sky blue
    "O": "#CC79A7",          # reddish purple
    "DNS": "#000000",
})
FAMILY_MARKER = _ByFamily({"P": "o", "I": "s", "T": "^", "S": "D", "O": "v", "DNS": "h"})
DNS_COLOR = BLACK
DNS_LABEL = "DNS flows"
DNS_MARKER = dict(marker="h", mfc=DNS_COLOR, mec="white", mew=0.6)          # Line2D / ax.plot keywords
DNS_SCATTER = dict(marker="h", c=DNS_COLOR, edgecolors="white", linewidths=0.6)   # ax.scatter keywords
# multiply a marker size by these so that the shapes look equally heavy
MARKER_SCALE = {"o": 1.0, "s": 0.9, "^": 1.12, "v": 1.12, "D": 0.82, "h": 1.08, "p": 1.05}

# --- the flows ----------------------------------------------------------------------------------------------------
# flows.csv: id, release key, family letter, family name, space dimension and sensor index of the 29 benchmark flows,
# ordered by family and by ascending sigma1 within a family (the rank is the number in the id), and of the 15 DNS flows
# DNS1 ... DNS15 (DNS4 ... DNS15 numbered by ascending sigma1).
# The table serves names, order and styling. Values drawn in a figure come from that figure's source data.
Flow = namedtuple("Flow", "id key family family_name dim sigma1")


def _read_flow_table(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return tuple(Flow(r["flow"], r["key"], r["family"], r["family_name"], int(r["dim"]), float(r["sigma1"]))
                     for r in csv.DictReader(fh))


FLOW_TABLE = _read_flow_table(HERE / "flows.csv")                      # 44 records
FLOW_INFO = {f.id: f for f in FLOW_TABLE}                              # id -> Flow
FLOW_IDS = tuple(f.id for f in FLOW_TABLE if f.family != "DNS")        # the 29 benchmark flows, P1 ... O5
DNS_IDS = tuple(f.id for f in FLOW_TABLE if f.family == "DNS")         # DNS1 ... DNS15
ALL_FLOW_IDS = FLOW_IDS + DNS_IDS
FLOW_IDS_3D = tuple(f.id for f in FLOW_TABLE if f.dim == 3)
N_FLOWS = len(FLOW_IDS)


def flow_id(name: str) -> str:
    """The id of a flow given by id or by release key: "I6_abc_switching_3d" -> "I6", "DNS2_hot_spot" -> "DNS2"."""
    fid = str(name).split("_")[0]
    if fid not in FLOW_INFO:
        raise KeyError(f"unknown flow {name!r}")
    return fid


def flow_info(name: str) -> Flow:
    """The record (id, key, family, family_name, dim, sigma1) of a flow given by id or key."""
    return FLOW_INFO[flow_id(name)]


def is_3d(name: str) -> bool:
    return flow_info(name).dim == 3


def flows_of(family: str | None = None, dim: int | None = None, band: str | None = None, dns: bool = False):
    """Ids of the benchmark flows (with dns, also the DNS flows) of a family, a dimension and a sigma1 band, in the
    order of the table: flows_of("I") -> I1 ... I7, flows_of(dim=3), flows_of(band=">=1.2")."""
    fam = family_letter(family) if family is not None else None
    return tuple(f.id for f in FLOW_TABLE
                 if (dns or f.family != "DNS" or fam == "DNS")
                 and (fam is None or f.family == fam)
                 and (dim is None or f.dim == dim)
                 and (band is None or band_of(f.sigma1) == band))


def flow_label(name: str, bold_3d: bool = True) -> str:
    """The printed name of a flow: its id, in bold where the flow is three-dimensional (Arial Bold through mathtext,
    so the label can stand inside any string, a tick label or a key): flow_label("I5") -> "I5",
    flow_label("I6") -> "$\\mathsfbf{I6}$"."""
    f = flow_info(name)
    return f"${MATH_BOLD_SANS}{{{f.id}}}$" if (bold_3d and f.dim == 3) else f.id


def flow_labels(names, sep: str = ", ", last: str | None = None) -> str:
    """Several flow labels in one string: flow_labels(["T6", "I6", "I1"], last=" and ")."""
    labs = [flow_label(n) for n in names]
    if last and len(labs) > 1:
        return sep.join(labs[:-1]) + last + labs[-1]
    return sep.join(labs)


def flow_weight(name: str) -> str:
    """The font weight of a flow name set as plain text: "bold" for a three-dimensional flow."""
    return "bold" if is_3d(name) else "normal"


def flow_color(name: str) -> str:
    return FAMILY_COLOR[flow_info(name).family]


def flow_marker(name: str) -> str:
    return FAMILY_MARKER[flow_info(name).family]


# --- field colormaps (no rainbow) ------------------------------------------------------------------------------
# Temperature: the ColorBrewer classes of RdYlBu_r with the pale-yellow centre class replaced by white, so that zero is
# white as on the pressure map and the two fields still differ at a glance. Registered as "wano_theta".
if "wano_theta" not in mpl.colormaps:
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    mpl.colormaps.register(_LSC.from_list("wano_theta", [
        "#313695", "#4575B4", "#74ADD1", "#ABD9E9", "#E0F3F8", "#FFFFFF", "#FEE090", "#FDAE61", "#F46D43", "#D73027",
        "#A50026"], N=256))
CMAP_SPEED = "cividis"      # velocity magnitude, dark blue to yellow
CMAP_MAGNITUDE = CMAP_SPEED
CMAP_PRESSURE = "RdBu_r"    # diverging blue-white-red
CMAP_SIGNED = "RdBu_r"      # zero-mean fields
CMAP_TEMPERATURE = "wano_theta"   # diverging blue-white-red through yellow
CMAP_THETA = CMAP_TEMPERATURE
CMAP_TEMPERATURE_SEQ = "inferno"
CMAP_ERROR = "magma"        # |error|, with a logarithmic scale
FIELD_CMAP = {"speed": CMAP_SPEED, "u": CMAP_SPEED, "p": CMAP_PRESSURE, "th": CMAP_TEMPERATURE,
              "error": CMAP_ERROR}
FIELD_SYMBOL = {"u": r"$\mathbf{u}$", "speed": r"$|\mathbf{u}|$", "p": "$p$", "th": r"$\theta$"}
FIELD_NAME = {"u": "Velocity", "speed": "Speed", "p": "Pressure", "th": "Temperature"}
FIELD_LABEL = {k: f"{FIELD_NAME[k]} {FIELD_SYMBOL[k]}" for k in FIELD_NAME}     # "Pressure $p$"

METHOD_NAME = "WANO"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",              # all mathematics in STIX (no LaTeX needed)
    "mathtext.default": "it",
    "svg.fonttype": "none",
    "svg.hashsalt": "wano",                  # reproducible element ids in SVG output
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pdf.compression": 9,
    "font.size": FS_TEXT,
    "axes.titlesize": FS_TITLE,
    "axes.titleweight": "normal",
    "axes.titlepad": 5.0,
    "axes.labelsize": FS_LABEL,
    "axes.labelpad": 3.5,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEGEND,
    "legend.title_fontsize": FS_LEGEND,
    "figure.titlesize": FS_LETTER,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.6,
    "legend.labelspacing": 0.45,
    "legend.columnspacing": 1.4,
    "legend.borderaxespad": 0.3,
    "legend.borderpad": 0.3,
    "axes.linewidth": LW_MIN,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.prop_cycle": cycler(color=[WANO, "#222222", SINGLE, "#0072B2", "#E69F00", "#56B4E9", "#CC79A7"]),
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": LW_MIN,
    "ytick.major.width": LW_MIN,
    "xtick.minor.width": LW_MIN,
    "ytick.minor.width": LW_MIN,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.9,
    "ytick.minor.size": 1.9,
    "xtick.major.pad": 3.0,
    "ytick.major.pad": 3.0,
    "lines.linewidth": 1.1,
    "lines.markersize": 4.5,
    "lines.markeredgewidth": LW_MIN,
    "patch.linewidth": LW_MIN,
    "hatch.linewidth": LW_MIN,
    "grid.linewidth": LW_MIN,
    "boxplot.whiskerprops.linewidth": LW_MIN,
    "errorbar.capsize": 1.5,
    "image.cmap": "cividis",
    "axes.grid": False,
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


# --- layout ---------------------------------------------------------------------------------------------------
def new_figure(height_mm: float, width_mm: float = WIDTH_MM):
    """A blank figure of the final printed size: 180 mm wide (88 mm for one column) and at most 235 mm tall."""
    if height_mm > MAX_HEIGHT_MM:
        raise ValueError(f"Nature Communications figures are at most {MAX_HEIGHT_MM:.0f} mm tall")
    if width_mm > WIDTH_MM:
        raise ValueError(f"Nature Communications figures are at most {WIDTH_MM:.0f} mm wide")
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def _fig_mm(fig):
    w, h = fig.get_size_inches()
    return w / MM, h / MM


def rect_mm(fig, x: float, y: float, w: float, h: float):
    """The figure-fraction rectangle [left, bottom, width, height] of a box given in mm from the top left corner."""
    fw, fh = _fig_mm(fig)
    return [x / fw, 1 - (y + h) / fh, w / fw, h / fh]


def axes_mm(fig, x: float, y: float, w: float, h: float, **kw):
    """An axes whose plot area spans w x h mm with its top left corner x mm from the left edge and y mm from the
    top edge of the figure (keywords go to fig.add_axes, for example projection="3d")."""
    return fig.add_axes(rect_mm(fig, x, y, w, h), **kw)


def mm_to_fig(fig, x: float, y: float):
    """Figure-fraction coordinates of a point x mm from the left edge and y mm from the top edge."""
    fw, fh = _fig_mm(fig)
    return x / fw, 1 - y / fh


def text_mm(fig, x: float, y: float, s: str, **kw):
    """Figure text at x mm from the left edge and y mm from the top edge (FS_TEXT, top left anchored by default)."""
    kw.setdefault("fontsize", FS_TEXT)
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    kw.setdefault("color", INK)
    return fig.text(*mm_to_fig(fig, x, y), s, **kw)


def panel_letter(fig, letter: str, x: float, y: float, **kw):
    """Bold lowercase panel letter (FS_LETTER) with its top left corner x mm from the left edge and y mm from the top
    edge."""
    kw.setdefault("color", INK)
    return fig.text(*mm_to_fig(fig, x, y), letter, fontsize=FS_LETTER, fontweight="bold", va="top", ha="left", **kw)


def panel_label(ax, letter: str, x: float = -0.18, y: float = 1.06, **kw):
    """Bold lowercase panel letter (FS_LETTER) at the top left of an axes (axes-fraction coordinates)."""
    kw.setdefault("color", INK)
    return ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", va="bottom",
                   ha="left", **kw)


def fig_label(fig, letter: str, x: float, y: float):
    """Panel letter placed in figure-fraction coordinates (top left anchored)."""
    return fig.text(x, y, letter, fontsize=FS_LETTER, fontweight="bold", va="top", ha="left", color=INK)


def shade_bands(ax, xmin: float, xmax: float, labels: bool = False, y_text: float = 0.97, va: str = "top"):
    """Background tints for the sigma1 bands on an axis whose x is sigma1: gray for sigma1 < 0.8 (WANO trains a single
    network), lavender for sigma1 >= 1.2. With labels, "single network" is centered in the gray band and "split" starts
    at the 0.8 edge (WANO splits whenever sigma1 >= 0.8). y_text is in axes fraction, with va="bottom" and y_text >= 1
    for labels above the plot area."""
    lo, hi = BAND_EDGES
    ax.axvspan(xmin, lo, color=BAND_ONE_NET, lw=0, zorder=0)
    ax.axvspan(hi, xmax, color=BAND_SPLIT, lw=0, zorder=0)
    for e in (lo, hi):
        ax.axvline(e, color="#C4C8CE", lw=LW_MIN, ls=(0, (2, 2)), zorder=0.5)
    if labels:
        tr = ax.get_xaxis_transform()
        ax.text((xmin * lo) ** 0.5 if ax.get_xscale() == "log" else 0.5 * (xmin + lo), y_text, "single network",
                transform=tr, ha="center", va=va, fontsize=FS_TEXT, color=MUTED)
        ax.text(lo * 1.025, y_text, "split →", transform=tr, ha="left", va=va, fontsize=FS_TEXT, color=WANO_DARK)


def marker_size(marker: str, base: float = 4.0) -> float:
    """Marker size (pt) at which the shape looks as heavy as a circle of size base."""
    return base * MARKER_SCALE.get(marker, 1.0)


def family_handles(ms: float = 5.0, include_dns: bool = True, edge: str = "white", letters: bool = False,
                   long: bool = False):
    """Legend handles of the five families (colour and marker) and of the DNS flows (black hexagon). With letters,
    each label starts with the family letter ("I  Impulsive events"), which explains the flow ids. With long, the
    full family names."""
    from matplotlib.lines import Line2D
    name = FAMILY_NAME if long else FAMILY_LABEL
    hs = [Line2D([], [], ls="none", marker=FAMILY_MARKER[f], ms=marker_size(FAMILY_MARKER[f], ms),
                 mfc=FAMILY_COLOR[f], mec=edge, mew=0.5, label=(f"{f}  {name[f]}" if letters else name[f]))
          for f in FAMILY_LETTERS]
    if include_dns:
        hs.append(Line2D([], [], ls="none", ms=marker_size("h", ms),
                         label=("DNS  Direct numerical simulations" if letters else DNS_LABEL), **DNS_MARKER))
    return hs


def signed(v, _pos=None) -> str:
    """Tick text with a true minus sign and no trailing zeros (−0.8, 0, 1). Use as
    ax.xaxis.set_major_formatter(signed) or as the fmt of a colour bar."""
    return "0" if abs(v) < 1e-12 else f"{v:g}".replace("-", "−")


# --- formulas -----------------------------------------------------------------------------------------------------
def _math(tex: str, display: bool) -> str:
    """mathtext of a formula given without dollar signs: wrapped in $...$. For a displayed formula every \\frac
    outside braces becomes \\dfrac (numerator and denominator at full size), with a thin space after a preceding
    = or +. A fraction nested inside another one or inside a script keeps the smaller text style. An apostrophe
    becomes \\prime."""
    tex = tex.strip()
    if tex.startswith("$"):
        return tex
    tex = tex.replace("'", "\\prime ")                              # t' as a true prime, close to its letter
    if display:
        out, depth, i = [], 0, 0
        while i < len(tex):
            c = tex[i]
            if c == "\\" and i + 1 < len(tex) and tex[i + 1] in "{}\\":      # an escaped brace or backslash
                out.append(tex[i:i + 2])
                i += 2
                continue
            if depth == 0 and tex.startswith("\\frac", i) and not tex[i + 5:i + 6].isalpha():
                out.append("\\dfrac")
                i += 5
                continue
            depth += (c == "{") - (c == "}")
            out.append(c)
            i += 1
        tex = re.sub(r"([=+])\s*\\dfrac", r"\1\\,\\dfrac", "".join(out))      # air between = or + and a fraction bar
    return f"${tex}$"


def eq(target, x: float, y: float, tex, size: float = FS_EQ, display: bool = True, gap_mm: float = 1.4, **kw):
    """A displayed formula, typeset by mathtext in STIX.

        eq(fig, 20, 35, r"\\sigma_1=\\frac{I(0,T)}{\\frac{1}{2}\\left[I(0,T/2)+I(T/2,T)\\right]}")
        eq(ax, 0.5, 0.9, r"C(t)=\\int_0^{t}\\left[1+\\frac{M(t')}{\\langle M\\rangle}\\right]\\mathrm{d}t'",
           transform=ax.transAxes, ha="center")

    target is a Figure (x, y in mm from the top left corner) or an Axes (x, y in data coordinates, or in those of
    transform=...). tex is the formula without dollar signs. A list of formulas is set as lines below each other,
    gap_mm apart, the first one anchored at (x, y) by its top. One formula is anchored by ha (default "left") and va
    (default "center", the middle of its box, which suits a row of formulas beside other items). With display,
    a \\frac outside braces is set at full size (as \\dfrac) and a nested one stays small. size is the base size in
    pt (FS_EQ by default, sub- and superscripts 0.8 of it). Other keywords go to the text. Returns the Text, or the
    list of Texts."""
    from matplotlib.figure import FigureBase
    from matplotlib.transforms import ScaledTranslation
    kw.setdefault("color", INK)
    kw.setdefault("ha", "left")
    is_fig = isinstance(target, FigureBase)
    fig = target if is_fig else target.figure
    if is_fig:
        base = kw.pop("transform", None)
        pos = (x, y) if base is not None else mm_to_fig(fig, x, y)
        base = base or fig.transFigure
    else:
        base = kw.pop("transform", target.transData)
        pos = (x, y)
    if isinstance(tex, str):
        kw.setdefault("va", "center")
        return target.text(*pos, _math(tex, display), fontsize=size, transform=base, **kw)
    kw["va"] = "top"
    out, off = [], 0.0                                             # offset below the anchor in inches
    renderer = fig.canvas.get_renderer()
    for line in tex:
        t = target.text(*pos, _math(line, display), fontsize=size,
                        transform=base + ScaledTranslation(0, -off, fig.dpi_scale_trans), **kw)
        off += t.get_window_extent(renderer).height / fig.dpi + gap_mm * MM
        out.append(t)
    return out


# --- shared drawings ----------------------------------------------------------------------------------------------
def canvas_mm(fig, zorder: float = 30):
    """A transparent axes over the whole figure whose data coordinates are millimetres from the top left corner
    (x to the right, y downward), for boxes, arrows, glyphs and formulas placed by hand. Equal scaling, so circles
    stay round."""
    from matplotlib.patches import Rectangle
    w, h = _fig_mm(fig)
    cv = fig.add_axes([0, 0, 1, 1], zorder=zorder)
    cv.set_xlim(0, w)
    cv.set_ylim(h, 0)
    cv.set_axis_off()
    cv.patch.set_alpha(0)
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, edgecolor="none", lw=0))
    return cv


def round_box(ax, x: float, y: float, w: float, h: float, fc: str = "#F3F4F6", ec: str = "#B3B8BF",
              lw: float = LW_MIN, radius: float = 1.2, zorder: float = 1, **kw):
    """A rounded box with its corner at (x, y) and size w x h in the data coordinates of ax (mm on a canvas_mm)."""
    from matplotlib.patches import FancyBboxPatch
    r = min(radius, 0.5 * abs(w), 0.5 * abs(h))
    p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, zorder=zorder, **kw)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color: str = INK, lw: float = LW, head: float = 5.0, rad: float = 0.0, ls="-",
          zorder: float = 6, **kw):
    """An arrow from p0 to p1 in the data coordinates of ax, with a filled head of `head` pt and a curvature rad
    (0 for a straight arrow)."""
    from matplotlib.patches import FancyArrowPatch
    p = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={0.4 * head / 5:.3f},head_width={0.2 * head / 5:.3f}",
                        mutation_scale=head * 2.5, connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, ls=ls,
                        shrinkA=0, shrinkB=0, zorder=zorder, capstyle="round", joinstyle="round", **kw)
    ax.add_patch(p)
    return p


def warm_arrow(ax, p0, p1, rad: float = -0.45, color: str = WANO_DARK, lw: float = LW, head: float = 5.0, **kw):
    """The dashed purple arc of a warm start (weights carried from one window to the next), from p0 to p1. On a
    canvas_mm (y downward) a negative rad bows the arc upward."""
    return arrow(ax, p0, p1, color=color, lw=lw, head=head, rad=rad, ls=(0, (3, 2)), **kw)


def window_strip(ax, cuts, y: float = 0.0, h: float = 1.0, kind: str = "wano", colors=None, highlight=None,
                 number=False, sep: str = "white", sep_lw: float = 0.8, transform=None, zorder: float = 3,
                 fontsize: float = FS_TEXT, **kw):
    """Time windows as a horizontal strip: one rectangle per window between consecutive cuts (N + 1 times), from y
    to y + h, in alternating shades with thin white separators.

        window_strip(ax, cuts, y=-0.22, h=0.10, transform=ax.get_xaxis_transform())      # under a time series
        window_strip(cv, x0 + cuts / T * width, y=40, h=3)                               # on a canvas_mm
        window_strip(ax, equal_cuts, kind="equal", highlight=9)                          # equal windows, one outlined

    kind: "wano" (purple and light purple), "equal" (two greys) or "single" (one grey bar from the first to the last
    cut, the single network). colors overrides the two shades. highlight is an index or a list of indices of windows
    to outline. number writes the window numbers 1 ... N inside (True) or the given labels (a list, None to skip a
    window). transform defaults to data coordinates. With the transform of the x axis, y and h are axes fractions
    (negative below the axis). The rectangles are not clipped. Returns the list of rectangles."""
    from matplotlib.patches import Rectangle
    import numpy as np
    cuts = np.asarray(cuts, float)
    if cuts.ndim != 1 or len(cuts) < 2:
        raise ValueError("cuts are the N + 1 window ends")
    if kind not in ("wano", "equal", "single"):
        raise ValueError("kind is 'wano', 'equal' or 'single'")
    if colors is None:
        colors = {"wano": (WANO, WANO_LIGHT), "equal": (GREYS[2], GREYS[4]), "single": (SINGLE, SINGLE)}[kind]
    if kind == "single":
        cuts = cuts[[0, -1]]
    tr = transform if transform is not None else ax.transData
    hl = () if highlight is None else tuple(np.atleast_1d(highlight).tolist())
    out = []
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        r = Rectangle((a, y), b - a, h, fc=colors[k % len(colors)], ec=sep, lw=sep_lw, transform=tr, zorder=zorder,
                      clip_on=False, **kw)
        ax.add_patch(r)
        out.append(r)
    for k in hl:
        a, b = cuts[k], cuts[k + 1]
        ax.add_patch(Rectangle((a, y), b - a, h, fc="none", ec=INK, lw=LW_MAX, transform=tr, zorder=zorder + 0.5,
                               clip_on=False))
    if number is not False and number is not None:
        labels = [str(k + 1) for k in range(len(cuts) - 1)] if number is True else list(number)
        dark = {mpl.colors.to_hex(c) for c in (WANO, WANO_DARK, GREYS[0], GREYS[1], GREYS[2], SINGLE_DARK, EQUAL)}
        for k, lab in enumerate(labels):
            if lab:
                c = "white" if mpl.colors.to_hex(colors[k % len(colors)]) in dark else INK
                ax.text(0.5 * (cuts[k] + cuts[k + 1]), y + 0.5 * h, lab, transform=tr, ha="center",
                        va="center_baseline", fontsize=fontsize, color=c, zorder=zorder + 1, clip_on=False)
    return out


def event_marks(ax, times, y: float = 1.02, color: str = EVENT, size: float = 4.5, guides: bool = False,
                guide_color: str = "#C4C8CE", transform=None, zorder: float = 5, **kw):
    """Pulses, switches or other events as small downward triangles at the given times, at height y (axes fraction
    with the default transform of the x axis, so just above the plot area). With guides, a thin vertical line through
    the plot area at each time. Returns the marker line."""
    import numpy as np
    times = np.atleast_1d(np.asarray(times, float))
    tr = transform if transform is not None else ax.get_xaxis_transform()
    if guides:
        for t in times:
            ax.axvline(t, color=guide_color, lw=LW_MIN, zorder=0.6)
    (ln,) = ax.plot(times, np.full(times.shape, y), ls="none", marker="v", ms=size, mfc=color, mec="none",
                    transform=tr, clip_on=False, zorder=zorder, **kw)
    return ln


def nn_glyph(ax, x: float, y: float, w: float, h: float, layers=(1, 4, 4, 4, 3), color: str = SINGLE_DARK,
             node_fc: str = "white", out_fc=None, link: str | None = None, lw: float = 0.6, link_lw: float = 0.35,
             node_pt: float | None = None, zorder: float = 5):
    """A small fully connected network: nodes and links of the layers (node counts from input to output) inside the
    box with corner (x, y) and size w x h in the data coordinates of ax (mm on a canvas_mm). Nodes are circles of
    diameter node_pt (pt; by default fitted to the tighter of the two spacings, at most 3.4 pt), outlined in color and
    filled with node_fc (the output layer with out_fc). Links are thin lines in a lighter shade (link).

        g = nn_glyph(cv, 20, 30, 16, 9, layers=(1, 4, 4, 3), color=WANO)
        g["in"], g["out"]            # mid points of the input and output layers, for arrows
        g["layers"]                  # node positions per layer, arrays (n, 2)

    Returns a dictionary with these entries and the artists ("links", "nodes")."""
    import numpy as np
    from matplotlib.collections import LineCollection
    layers = tuple(int(n) for n in layers)
    nl, nmax = len(layers), max(layers)
    xs = np.linspace(x, x + w, nl) if nl > 1 else np.array([x + 0.5 * w])
    dy = h / max(nmax - 1, 1)
    pos = []
    for xi, n in zip(xs, layers):
        ys = y + 0.5 * h + (np.arange(n) - 0.5 * (n - 1)) * dy
        pos.append(np.column_stack([np.full(n, xi), ys]))
    if node_pt is None:                                           # fit the node to the spacing on the page
        p = ax.transData.transform([[x, y], [x + (w / max(nl - 1, 1)), y + dy]])
        gap_pt = np.abs(p[1] - p[0]) * 72.0 / ax.figure.dpi
        node_pt = float(np.clip(0.62 * min(gap_pt[1] if nmax > 1 else gap_pt[0], gap_pt[0]), 1.6, 3.4))
    if link is None:
        rgb = np.array(mpl.colors.to_rgb(color))
        link = mpl.colors.to_hex(rgb + (1 - rgb) * 0.55)
    segs = [np.stack([a, b]) for A, B in zip(pos[:-1], pos[1:]) for a in A for b in B]
    lc = LineCollection(segs, colors=link, linewidths=link_lw, zorder=zorder, capstyle="round")
    lc.set_clip_on(False)
    ax.add_collection(lc, autolim=False)
    nodes = []
    for i, P in enumerate(pos):
        fc = out_fc if (out_fc is not None and i == nl - 1) else node_fc
        (ln,) = ax.plot(P[:, 0], P[:, 1], ls="none", marker="o", ms=node_pt, mfc=fc, mec=color, mew=lw,
                        zorder=zorder + 1, clip_on=False)
        nodes.append(ln)
    return dict(layers=pos, links=lc, nodes=nodes, node_pt=node_pt,
                **{"in": (float(xs[0]), y + 0.5 * h), "out": (float(xs[-1]), y + 0.5 * h)})


DEEPONET_GLYPH_MM = (21.0, 12.0)             # width and height of the PI-DeepONet pictogram in the figures (mm)


def deeponet_glyph(ax, x: float, y: float, w: float = DEEPONET_GLYPH_MM[0], h: float = DEEPONET_GLYPH_MM[1],
                   color: str = WANO, branch=(1, 3, 3, 3), trunk=(2, 4, 4, 3), labels: bool = False,
                   fontsize: float = FS_TEXT, lw: float = 0.6, link_lw: float = 0.35, zorder: float = 5,
                   muted: bool = False):
    """A physics-informed DeepONet as a pictogram inside the box with corner (x, y) and size w x h (mm on a
    canvas_mm, y downward; by default DEEPONET_GLYPH_MM, the size that every figure uses): the branch network above
    the trunk network (nn_glyph, node counts branch and trunk), a stub from the output layer of each to the product
    node (a circle with a dot, the inner product of the two feature vectors) and the output arrow to the right edge.
    At 21 x 12 mm the networks are 12.5 mm wide, the product node has a radius of 1.6 mm and the output arrow is
    3.2 mm long, and these lengths scale with the smaller of w / 21 and h / 12. The product node stands clear of the
    output nodes: at least 0.5 mm of white lies between its circle and their discs, and each stub passes the output
    nodes at 0.25 mm or more (a ValueError reports a box or layers for which this fails; with the default layers a
    box of 18 x 10.5 mm or larger passes). With labels, "branch" and "trunk" are written to the left of the two
    networks (leave about 13 mm for them at 9.5 pt). muted draws the pictogram in grey (a window that is not being
    trained).

        g = deeponet_glyph(cv, 30, 50, color=WANO)         # 21 x 12 mm
        warm_arrow(cv, g_prev["top"], g["top"])            # weights carried over from the previous window
        g["branch_in"], g["trunk_in"], g["out"]            # anchors for the inputs Re and (x, t) and the output

    Returns a dictionary of anchors: branch_in, trunk_in, product, out, top (0.8 mm above the middle of the two
    networks, clear of the nodes), bottom (0.8 mm below it), left and right (ends of the centre line), the clearance
    of the product node (clear, mm) and the two networks (branch, trunk) as returned by nn_glyph."""
    import numpy as np
    from matplotlib.patches import Circle
    if muted:
        color = SINGLE
    down = ax.get_ylim()[0] > ax.get_ylim()[1]                    # y axis points downward (canvas_mm)
    s = min(w / DEEPONET_GLYPH_MM[0], h / DEEPONET_GLYPH_MM[1])
    r = 1.6 * s                                                   # product node
    out_len = 3.2 * s                                             # output arrow
    net_w = w - 8.5 * s                                           # branch and trunk networks
    net_h = 0.40 * h
    y_b = y if down else y + h - net_h                            # the branch is drawn above the trunk
    y_t = y + h - net_h if down else y
    gb = nn_glyph(ax, x, y_b, net_w, net_h, layers=branch, color=color, lw=lw, link_lw=link_lw, zorder=zorder)
    gt = nn_glyph(ax, x, y_t, net_w, net_h, layers=trunk, color=color, lw=lw, link_lw=link_lw, zorder=zorder,
                  node_pt=gb["node_pt"])
    node_r = 0.5 * (gb["node_pt"] + lw) / PT_PER_MM               # outer radius of a node disc (mm)
    px, py = x + w - out_len - r, y + 0.5 * h
    clear = (px - r - 0.5 * lw / PT_PER_MM) - (x + net_w + node_r)
    if clear < 0.5:
        raise ValueError(f"deeponet_glyph: the product node is {clear:.2f} mm from the output nodes in a box of "
                         f"{w:g} x {h:g} mm, less than 0.5 mm")
    stubs = []
    for g in (gb, gt):
        o = np.array(g["out"])
        d = np.array([px, py]) - o
        d = d / np.hypot(*d)
        a, b = o + (node_r + 0.3) * d, np.array([px, py]) - r * d
        gap = min(np.hypot(*(a + t * (b - a) - q)) for q in g["layers"][-1] for t in np.linspace(0, 1, 50)) - node_r
        if gap < 0.25:
            raise ValueError(f"deeponet_glyph: a stub passes an output node at {gap:.2f} mm, less than 0.25 mm")
        stubs.append((a, b))
    for a, b in stubs:
        ax.plot(*zip(a, b), color=color, lw=lw, solid_capstyle="round", zorder=zorder, clip_on=False)
    ax.add_patch(Circle((px, py), r, fc="white", ec=color, lw=lw, zorder=zorder + 1, clip_on=False))
    ax.add_patch(Circle((px, py), 0.22 * r, fc=color, ec="none", zorder=zorder + 2, clip_on=False))
    arrow(ax, (px + r, py), (x + w, py), color=color, lw=lw, head=3.2, zorder=zorder)
    if labels:
        for g, name in ((gb, "branch"), (gt, "trunk")):
            ax.text(g["in"][0] - 1.6, g["in"][1], name, ha="right", va="center", fontsize=fontsize, color=color,
                    zorder=zorder + 2)
    return dict(branch=gb, trunk=gt, branch_in=gb["in"], trunk_in=gt["in"], product=(px, py), out=(x + w, py),
                top=(x + 0.5 * net_w, y - 0.8 if down else y + h + 0.8),
                bottom=(x + 0.5 * net_w, y + h + 0.8 if down else y - 0.8),
                left=(x, py), right=(x + w, py), clear=clear)


# --- checks and output ----------------------------------------------------------------------------------------
def _hidden_texts(fig) -> set:
    """ids of the texts that are not drawn although visible themselves: the tick labels, labels and offset texts of
    switched-off axes and the texts of hidden axes."""
    from matplotlib.text import Text
    hidden = set()
    for ax in fig.get_axes():
        if not ax.get_visible():
            hidden.update(id(t) for t in ax.findobj(Text))
            continue
        for axis in getattr(ax, "_axis_map", {}).values():
            if not (ax.axison and axis.get_visible()):
                hidden.update(id(t) for t in axis.findobj(Text))
    return hidden


def audit(fig, min_pt: float = FS_MIN):
    """Problems a reader of the printed figure would see: text smaller than min_pt (base size of each text) and a
    figure wider than 180 mm or taller than 235 mm. Returns a list of messages. The size of a text is its base size:
    the sub- and superscripts of mathtext are 0.8 of it."""
    from matplotlib.text import Text
    msgs = []
    small = {}
    hidden = _hidden_texts(fig)
    for t in fig.findobj(Text):
        s = t.get_text()
        if (s and s.strip() and t.get_visible() and id(t) not in hidden
                and t.get_fontsize() < min_pt - 1e-9):
            small.setdefault(round(t.get_fontsize(), 2), []).append(s.strip()[:30])
    for size, texts in sorted(small.items()):
        msgs.append(f"{len(texts)} text(s) at {size} pt, below {min_pt} pt: {texts[:6]}")
    w, h = _fig_mm(fig)
    if w > WIDTH_MM + 0.01:
        msgs.append(f"figure is {w:.1f} mm wide, more than {WIDTH_MM:.0f} mm")
    if h > MAX_HEIGHT_MM + 0.01:
        msgs.append(f"figure is {h:.1f} mm tall, more than {MAX_HEIGHT_MM:.0f} mm")
    return msgs


FIGURE_FORMATS = ("pdf", "png", "svg", "tiff")
DEFAULT_FORMATS = "pdf,png"
# Mathematics is drawn from STIXGeneral, which the PDF embeds. In the SVG (text kept as text) these glyphs get fallback
# fonts that have them, as the other text does.
SVG_MATH_FALLBACK = (b"font-family: 'STIXGeneral';",
                     b"font-family: 'STIXGeneral', 'STIX Two Math', 'Cambria Math', 'DejaVu Sans', serif;")


def output_bbox(fig):
    """The region that save() writes, in inches: the tight bounding box of the drawn content padded by
    savefig.pad_inches and clipped to the figure, so that the output is never larger than the figure (180 mm wide).
    Also returns how far the content reaches beyond the left, right, bottom and top edges of the figure (mm, positive
    values are cut off)."""
    from matplotlib.transforms import Bbox
    fig.draw_without_rendering()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    pad = mpl.rcParams["savefig.pad_inches"]
    bb = Bbox.from_extents(max(tb.x0 - pad, 0.0), max(tb.y0 - pad, 0.0), min(tb.x1 + pad, w), min(tb.y1 + pad, h))
    return bb, (-tb.x0 / MM, (tb.x1 - w) / MM, -tb.y0 / MM, (tb.y1 - h) / MM)


def save(fig, name: str, formats=None, check: bool = True):
    """Write the figure into the figure folder in each format of $WANO_FIGURE_FORMATS (comma-separated, default
    "pdf,png", also when the variable is empty): PDF and SVG with editable text, vector lines and no time stamp (the
    same bytes on every run, rasterized artists such as 3D renders at DPI = 1200 dpi inside the PDF, and in the SVG
    fallback fonts for the STIXGeneral glyphs of mathtext), PNG at DPI_PNG = 800 dpi ($WANO_PNG_DPI sets another
    value), and TIFF at 1200 dpi with LZW compression (horizontal predictor), flattened to RGB. The output is the
    content's bounding box clipped to the figure (output_bbox), so never wider than the figure. With check, text below
    FS_MIN (9 pt), a figure larger than 180 x 235 mm and content cut off at a figure edge are reported on stderr.
    Returns the paths written."""
    if formats is None:
        formats = (os.environ.get("WANO_FIGURE_FORMATS", "").strip() or DEFAULT_FORMATS).split(",")
    formats = [f.strip().lower() for f in formats if f.strip()]
    if not formats or any(f not in FIGURE_FORMATS for f in formats):
        raise ValueError(f"WANO_FIGURE_FORMATS must name formats among {', '.join(FIGURE_FORMATS)}, got {formats}")
    bbox, over = output_bbox(fig)
    if check:
        msgs = audit(fig)
        msgs += [f"content reaches {d:.1f} mm beyond the {side} edge and is cut off"
                 for d, side in zip(over, ("left", "right", "bottom", "top")) if d > 0.2]
        for m in msgs:
            print(f"{name}: {m}", file=sys.stderr, flush=True)
    (FIG_DIR / name).parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        path = FIG_DIR / f"{name}.{ext}"
        if ext == "png":
            fig.savefig(path, format="png", dpi=DPI_PNG, bbox_inches=bbox)
        elif ext == "tiff":                  # rendered at 1200 dpi, composited on white and saved as RGB
            from PIL import Image
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=DPI, bbox_inches=bbox, pil_kwargs={"compress_level": 1})
            limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None     # a full page at 1200 dpi is ~94 Mpx
            try:
                with Image.open(buf) as im:
                    rgba = im.convert("RGBA")
            finally:
                Image.MAX_IMAGE_PIXELS = limit
            rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
            rgb.save(path, format="TIFF", compression="tiff_lzw", tiffinfo={317: 2}, dpi=(DPI, DPI))   # 317 = 2:
            #                                    LZW after horizontal differencing (lossless, about half the bytes)
        elif ext == "svg":
            fig.savefig(path, format="svg", bbox_inches=bbox, metadata={"Date": None})     # no time stamp
            if SVG_MATH_FALLBACK[0] in (svg := path.read_bytes()):
                path.write_bytes(svg.replace(*SVG_MATH_FALLBACK))
        else:
            fig.savefig(path, format="pdf", dpi=DPI, bbox_inches=bbox, metadata={"CreationDate": None})
        paths.append(path)
    return paths


def source(name: str):
    """The source data table source_data/<name>.csv (or <name>.csv.gz) as a pandas DataFrame."""
    import pandas as pd
    p = SRC_DATA_DIR / f"{name}.csv"
    return pd.read_csv(p if p.exists() else p.with_name(p.name + ".gz"), low_memory=False)

