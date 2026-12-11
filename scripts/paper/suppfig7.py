"""Supplementary Fig. 7 - Temperature fields of the 15 DNS flows (drawn from source_data/SuppFig7_{a,b,c}.csv.gz).

The panels are the three sigma1 bands: a, sigma1 < 0.8 (DNS4 ... DNS9); b, 0.8 <= sigma1 < 1.2 (DNS10, DNS1, DNS11,
DNS12, DNS13); c, sigma1 >= 1.2 (DNS2, DNS14, DNS15, DNS3). Within a panel the flows run by ascending sigma1, two per
row, left to right.

Each flow shows the DNS temperature theta at t = T/4, T/2, 3T/4 and T at Re 566 (Re index 5 of the nine, one of the
four training Re, printed to the nearest integer) in the periodic box [0, 2 pi)^2, and at t = 0 where theta(0) is not
identically zero (frame_t0_shown of the source data); elsewhere the t = 0 slot says theta = 0. One symmetric colour
range [-theta_max, theta_max] per flow (colour_limit_theta of the source data, printed in the header of the flow) on
the temperature map of the paper, so theta = 0 is white; the key at the top gives the map. The 32 training sensors,
the same in every flow, are drawn on the t = T/4 frame. Where the Richardson number of the source data is positive, an
arrow in the header gives the direction of gravity (-y, down in the frames). The header also gives sigma1 (two
decimals) and the horizon T.

The figure is 160 mm wide, the text width of the Supplementary Information, so it prints at its own size.

    python scripts/paper/suppfig7.py    # writes si/SuppFig7 into the figure folder (wano_style.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wano_style import (BAND_LABEL, BANDS, CMAP_TEMPERATURE, DNS_IDS, FS_LABEL, FS_TEXT, GREYS, INK, LW,   # noqa: E402
                        MUTED, REFERENCE, arrow, axes_mm, canvas_mm, flow_label, new_figure, panel_letter, save,
                        source, text_mm)

import matplotlib as mpl                                   # noqa: E402
import numpy as np                                         # noqa: E402
from matplotlib.backends.backend_agg import RendererAgg    # noqa: E402
from matplotlib.mathtext import MathTextParser             # noqa: E402
from matplotlib.text import Text                           # noqa: E402
from matplotlib.transforms import Affine2D                 # noqa: E402

FIG_W = 160.0                                # figure width in mm (the 16 cm text width)
PANELS = (("a", BANDS[0]), ("b", BANDS[1]), ("c", BANDS[2]))
FRACS = (0, 0.25, 0.5, 0.75, 1)
FRAME_TITLES = ("$t$ = 0", "$t$ = $T$/4", "$t$ = $T$/2", "$t$ = 3$T$/4", "$t$ = $T$")     # digits in the text font
SENSOR_FRAME = 1                             # the sensors are drawn on the t = T/4 frame
FRAME_EDGE = GREYS[3]
X0 = 0.6                                     # left edge of the frames (mm)
S, G = 14.64, 1.0                            # frame size and gap between the frames of a flow (mm)
BLOCK = 5 * S + 4 * G                        # width of the five slots of one flow
GB = 4.4                                     # gap between the two flows of a row
HEAD = 4.2                                   # header line of a flow above its frames
ROW_GAP = 2.8                                # white space below the frames of a row
PITCH = HEAD + S + ROW_GAP
PANEL_TOP = 14.0                             # from the top of a panel (its letter) to the first flow header
PANEL_GAP = 4.6                              # white space between panels
LETTER_DROP = 2.78                           # baseline of a panel letter below its top (mm), as panel_letter sets it
MATH = MathTextParser("path")


def nice_lim(v):
    """Symmetric colour limit: v rounded up to two significant digits."""
    e = 10 ** np.floor(np.log10(v))
    return float(f"{np.ceil(v / e * 10 - 1e-9) / 10 * e:.12g}")


def exact_baselines(fig):
    """Keep the baseline of every label that holds mathematics exact in vector output (PDF, SVG). There matplotlib
    draws the glyphs of such a label ceil(h) - h points above its baseline (h: height of the typeset label in points,
    up to 0.35 mm), while a plain label and the raster output sit on the baseline, so a label with mathematics beside
    a plain one would not line up in the PDF. Each label is lowered by that amount while a vector renderer draws it.
    Call once, before saving."""
    def patch(txt):
        draw = txt.draw

        def draw_exact(renderer):
            if isinstance(renderer, RendererAgg) or "$" not in txt.get_text():
                return draw(renderer)
            # vertical position of the first glyph, which sits on the baseline in every label of this figure
            lift = MATH.parse(txt.get_text(), 72, txt.get_fontproperties()).glyphs[0][4]
            assert 0.0 <= lift < 1.0
            trans = txt.get_transform()
            txt.set_transform(trans + Affine2D().translate(0.0, -lift * renderer.points_to_pixels(1.0)))
            try:
                draw(renderer)
            finally:
                txt.set_transform(trans)
        txt.draw = draw_exact

    for txt in fig.findobj(Text):
        if "$" in txt.get_text():
            assert txt.get_rotation() == 0 and not txt.get_text().startswith(("$^", "$_"))
            patch(txt)


def load_flows():
    """Per panel: the flows of its band by ascending sigma1, each with its five theta frames [5, n, n]
    (theta[k, i, j] at x_i = i L / n, y_j = j L / n), whether the t = 0 frame is shown, the colour limit, sigma1, the
    horizon T, the Re of the frames, the Richardson number and the 32 training sensors."""
    cols = [f"theta_t_over_T_{v:g}" for v in FRACS]
    out, seen = {}, []
    for letter, band in PANELS:
        a = source(f"SuppFig7_{letter}")
        assert (a.family == "DNS").all() and (a.band == band).all()
        flows = list(a.flow.drop_duplicates())
        out[letter] = []
        for c in flows:
            g = a[a.flow == c]
            for k in ("sigma1", "Re", "horizon_T", "richardson_number", "n_grid", "colour_limit_theta",
                      "frame_t0_shown"):
                assert g[k].nunique() == 1
            n = int(g.n_grid.iloc[0])
            f = g[g.record == "grid_point"]
            assert len(f) == n * n
            assert (f.i.to_numpy(int) == np.repeat(np.arange(n), n)).all()          # rows ordered by i, then j
            assert (f.j.to_numpy(int) == np.tile(np.arange(n), n)).all()
            th = np.stack([f[col].to_numpy(np.float64).reshape(n, n) for col in cols])
            t0 = g.frame_t0_shown.iloc[0] == "yes"
            assert t0 == bool(np.any(th[0] != 0))             # the t = 0 frame is left out only where theta(0) = 0
            lim = float(g.colour_limit_theta.iloc[0])
            assert nice_lim(float(np.abs(th if t0 else th[1:]).max())) == lim
            s = g[g.record == "sensor"].sort_values("i")
            assert len(s) == 32
            out[letter].append(dict(flow=c, theta=th, t0=t0, lim=lim, sigma1=float(g.sigma1.iloc[0]),
                                    T=float(g.horizon_T.iloc[0]), Re=float(g.Re.iloc[0]),
                                    Ri=float(g.richardson_number.iloc[0]),
                                    sx=s.x.to_numpy(float), sy=s.y.to_numpy(float)))
        s1 = [d["sigma1"] for d in out[letter]]
        assert s1 == sorted(s1)
        seen += flows
    assert sorted(seen) == sorted(DNS_IDS)
    return out


def horizon(T: float) -> str:
    """The horizon as Supplementary Table 8a prints it: an integer as such, else two decimals, or one where the second
    is a zero of an exact tenth (49.6)."""
    if abs(T - round(T)) < 1e-9:
        return f"{T:.0f}"
    if abs(T * 10 - round(T * 10)) < 1e-9:
        return f"{T:.1f}"
    return f"{T:.2f}"


def colour_key(fig, y_base, x_right):
    """The colour map, from -theta_max to theta_max, at the right end of the first panel header."""
    w, h = 18.0, 1.7
    x_bar = x_right - 7.6 - w
    cax = axes_mm(fig, x_bar, y_base - h - 0.35, w, h)
    grad = np.linspace(-1, 1, 256)[None, :]
    cax.imshow(grad, aspect="auto", cmap=CMAP_TEMPERATURE, vmin=-1, vmax=1, extent=[-1, 1, 0, 1])
    cax.set_xticks([])
    cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color(INK)
    text_mm(fig, x_bar + w + 1.0, y_base, "$\\theta_{\\max}$", va="baseline")
    text_mm(fig, x_bar - 1.0, y_base, "−$\\theta_{\\max}$", ha="right", va="baseline")
    return x_bar - 11.5


def flow_block(fig, cv, d, x, top):
    """The header and the frames of one flow; x is the left edge of its first slot and top the top of its header."""
    base = top + HEAD - 1.25                                     # baseline of the header line
    x_end = x + BLOCK
    text_mm(fig, x, base, flow_label(d["flow"]), fontsize=FS_LABEL, va="baseline")
    text_mm(fig, x + 14.3, base, f"$\\sigma_1$ = {d['sigma1']:.2f}", va="baseline")
    text_mm(fig, x + 30.6, base, f"$T$ = {horizon(d['T'])}", va="baseline")
    x_lim = x_end
    if d["Ri"] > 0:                              # buoyancy Ri theta e_y: the arrow points along gravity, down in
        x_arrow = x_end - 1.1                    # the frames
        arrow(cv, (x_arrow, base - 3.05), (x_arrow, base + 0.35), color=INK, lw=LW, head=3.6)
        x_lim = x_arrow - 3.0
    text_mm(fig, x_lim, base, f"$\\theta_{{\\max}}$ = {d['lim']:g}", ha="right", va="baseline")
    L = 2.0 * np.pi
    for j in range(5):
        xj = x + j * (S + G)
        if j == 0 and not d["t0"]:               # theta(0) = 0 at every grid point: no frame
            text_mm(fig, xj + S / 2, top + HEAD + S / 2, "$\\theta$ = 0", ha="center", va="center_baseline",
                    color=MUTED)
            continue
        ax = axes_mm(fig, xj, top + HEAD, S, S)
        ax.imshow(d["theta"][j].T, origin="lower", extent=[0, L, 0, L], cmap=CMAP_TEMPERATURE, vmin=-d["lim"],
                  vmax=d["lim"], interpolation="antialiased")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
            sp.set_color(FRAME_EDGE)
        if j == SENSOR_FRAME:
            ax.plot(d["sx"], d["sy"], "o", ms=2.3, mfc=REFERENCE, mec="white", mew=0.45, ls="none", clip_on=False,
                    zorder=4)


def panel(fig, cv, letter, band, flows, top, key=False):
    """One sigma1 band: letter and band, frame titles over both columns, then the flows two per row. Returns the
    bottom of its last frame (mm)."""
    panel_letter(fig, letter, 0.0, top)
    y_base = top + LETTER_DROP
    text_mm(fig, 5.4, y_base, BAND_LABEL[band], fontsize=FS_LABEL, va="baseline")
    x_cols = (X0, X0 + BLOCK + GB)
    if key:
        x_title_end = colour_key(fig, y_base, X0 + 2 * BLOCK + GB)
        text_mm(fig, x_title_end, y_base, "Temperature $\\theta$ at the training $\\mathrm{Re}$ = 566", ha="right",
                va="baseline")
        cv.plot([33.0], [y_base - 1.0], "o", ms=2.3, mfc=REFERENCE, mec="white", mew=0.45, ls="none", zorder=4)
        text_mm(fig, 34.6, y_base, "Training sensors", va="baseline")
    for xc in x_cols:
        for j, lab in enumerate(FRAME_TITLES):
            text_mm(fig, xc + j * (S + G) + S / 2, top + 8.4, lab, ha="center", va="baseline")
    bottom = top
    for k, d in enumerate(flows):
        r, c = divmod(k, 2)
        row_top = top + PANEL_TOP - HEAD + r * PITCH
        flow_block(fig, cv, d, x_cols[c], row_top)
        bottom = row_top + HEAD + S
    return bottom


def main():
    data = load_flows()
    Re = {d["Re"] for p in data.values() for d in p}
    assert len(Re) == 1 and f"{Re.pop():,.0f}" == "566"
    heights = []
    for letter, _ in PANELS:
        rows = (len(data[letter]) + 1) // 2
        heights.append(PANEL_TOP - HEAD + rows * PITCH - ROW_GAP)
    fig_h = sum(heights) + PANEL_GAP * (len(PANELS) - 1) + 1.6         # room for the sensor dots at the edge
    fig = new_figure(fig_h, FIG_W)
    cv = canvas_mm(fig)
    top = 0.6
    for (letter, band), h in zip(PANELS, heights):
        bottom = panel(fig, cv, letter, band, data[letter], top, key=(letter == "a"))
        assert abs(bottom - (top + h)) < 1e-9
        top = bottom + PANEL_GAP
    exact_baselines(fig)
    save(fig, "si/SuppFig7")


if __name__ == "__main__":
    main()
