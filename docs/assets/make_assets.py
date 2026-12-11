"""Draw the banner of the README and the animation of the equal-load cuts from the paper's source data.

    python docs/assets/make_assets.py              # writes wano_banner.png and wano_cuts.gif next to this script
    python docs/assets/make_assets.py --out DIR    # writes them into DIR

and refreshes the two generated blocks of docs/index.html (the banner and the animated cuts of flow I5) unless --out
is given. Inputs, all read only:

- scripts/paper/source_data/Fig4_a.csv: sigma1 and the error ratio r (split chain over single network at equal GPU
  time, geometric mean over three seeds) of the 29 benchmark flows and the 15 DNS flows (Fig. 4a)
- scripts/paper/source_data/SuppFig2_[a-e].csv: M(t)/<M> of the 29 benchmark flows (Supplementary Fig. 2)
- scripts/paper/source_data/Fig2_c.csv: the six switches of flow I6 (Fig. 2c)
- data/paper_plans.json: sigma1, N, WANO's cuts and the equal-window cuts of every flow

The load of a window is the integral of the load density 1 + M(t)/<M> over it (trapezoids on the 241 times of M), as
in Fig. 2c. The banner is 2560 x 1000 pixels and is shown at half size or less. Needs numpy, pandas, matplotlib and
pillow, and takes a few seconds.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = REPO / "scripts" / "paper" / "source_data"
PLANS = REPO / "data" / "paper_plans.json"
FLOWS = REPO / "scripts" / "paper" / "flows.csv"
INDEX = REPO / "docs" / "index.html"

for _f in ("Arial.ttf", "Arial_Bold.ttf", "Arial_Italic.ttf", "Arial_Black.ttf"):
    _p = Path("/usr/share/fonts/truetype/msttcorefonts") / _f
    if _p.exists():
        fm.fontManager.addfont(str(_p))
_names = {f.name for f in fm.fontManager.ttflist}
SANS = next((n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in _names), "DejaVu Sans")
HEAVY = "Arial Black" if "Arial Black" in _names else SANS
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [SANS, "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": f"{SANS}:italic", "mathtext.bf": f"{SANS}:bold",
    "mathtext.cal": SANS, "mathtext.sf": SANS,
    "axes.unicode_minus": True, "svg.fonttype": "none",
})

# palette: WANO purple and the single-network gray of the paper's figures, lightened for a dark background
BG_TOP, BG_BOTTOM = "#0B0717", "#1C1233"
INK, MUTED, FAINT = "#FFFFFF", "#C8C2D6", "#8F88A3"
PURPLE, PURPLE_LIGHT, PURPLE_PALE = "#7851A9", "#B794F4", "#E4D8FB"
GRAY = "#A7AEB8"
AMBER = "#F6C35B"
BAND_COLOR = {"<0.8": "#B9C0CA", "0.8-1.2": "#F3EFFA", ">=1.2": PURPLE_LIGHT}
SIG = r"$\sigma_1$"


# -------------------- data -------------------------------------------------------------------------------------------
def flow_keys():
    return pd.read_csv(FLOWS).set_index("flow")["key"].to_dict()


def plans():
    return json.loads(PLANS.read_text(encoding="utf-8"))["flows"]


def monitor(flow):
    """t and M(t)/<M> of a benchmark flow, as in Supplementary Fig. 2."""
    df = pd.concat([pd.read_csv(SOURCE / f"SuppFig2_{c}.csv") for c in "abcde"])
    m = df[(df.flow == flow) & (df.layer == "M_over_Mmean")].sort_values("t")
    assert len(m) == 241, f"{flow}: {len(m)} times of M"
    return m.t.to_numpy(float), m.value.to_numpy(float)


def window_loads(t, m_rel, edges):
    """Loads of the windows between the edges over their mean: integral of 1 + M/<M>."""
    ell = 1.0 + m_rel
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (ell[1:] + ell[:-1]) * np.diff(t))])
    loads = np.diff(np.interp(edges, t, cum))
    return loads / loads.mean()


def check_loads():
    """The loads of I6 reproduce the loads of Fig. 2c."""
    c = pd.read_csv(SOURCE / "Fig2_c.csv")
    p = plans()[flow_keys()["I6"]]
    t, m = monitor("I6")
    for element, edges in (("wano_window", p["edges"]), ("equal_window", p["equal_edges"])):
        ref = c[c.element == element].sort_values("k").load_over_mean.to_numpy(float)
        assert np.allclose(window_loads(t, m, np.asarray(edges)), ref, atol=1e-6), element


# -------------------- banner -----------------------------------------------------------------------------------------
def background(w, h, glows):
    """A vertical gradient with soft purple glows, as an RGB array of h x w."""
    y = np.linspace(0, 1, h)[:, None, None]
    img = (1 - y) * np.array(to_rgb(BG_TOP)) + y * np.array(to_rgb(BG_BOTTOM))
    img = np.broadcast_to(img, (h, w, 3)).copy()
    yy, xx = np.mgrid[0:h, 0:w]
    for (cx, cy, rad, color, strength) in glows:
        d2 = ((xx / w - cx) * (w / h)) ** 2 + (yy / h - cy) ** 2
        a = strength * np.exp(-d2 / (2 * rad ** 2))[..., None]
        img = img * (1 - a) + np.array(to_rgb(color)) * a
    return img


def round_corners(img: Image.Image, radius: int) -> Image.Image:
    """Transparent rounded corners, antialiased by drawing the mask at 4 times the size."""
    w, h = img.size
    big = Image.new("L", (4 * w, 4 * h), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, 4 * w - 1, 4 * h - 1), radius=4 * radius, fill=255)
    out = img.convert("RGBA")
    out.putalpha(big.resize((w, h), Image.LANCZOS))
    return out


def style_axes(ax, fs):
    ax.set_facecolor("none")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=fs, width=1.0, length=4, which="major")
    ax.tick_params(which="minor", length=0)


def banner(out: Path):
    W_IN, H_IN, DPI = 12.8, 5.0, 200
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    bg = fig.add_axes((0, 0, 1, 1))
    bg.set_axis_off()
    w, h = int(W_IN * DPI), int(H_IN * DPI)
    bg.imshow(background(w // 4, h // 4, [(0.56, 0.42, 0.36, PURPLE, 0.30), (0.86, 0.30, 0.30, PURPLE, 0.22),
                                          (0.12, 0.85, 0.30, "#3B2A6B", 0.35)]),
              extent=(0, 1, 0, 1), aspect="auto", interpolation="bicubic")
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)

    # wordmark and message
    fig.text(0.04, 0.80, "WANO", fontsize=74, family=HEAVY, color=INK, va="top")
    fig.text(0.043, 0.575, "window-adaptive neural operator", fontsize=19, color=PURPLE_PALE, va="top")
    fig.text(0.043, 0.46, "Sparse sensors reveal before training\nwhether time windows help or hurt\n"
             "physics-informed neural operators.", fontsize=14.5, color=MUTED, va="top", linespacing=1.45)
    x, yc, hh = 0.043, 0.125, 0.072                     # three keys: rounded boxes of one height around their text
    for sym, word in ((SIG, "whether"), (r"$N$", "how many"), (r"$M(t)$", "where")):
        t1 = fig.text(x + 0.010, yc, sym, fontsize=12.5, color=PURPLE_PALE, va="center_baseline")
        fig.canvas.draw()
        b1 = t1.get_window_extent().transformed(fig.transFigure.inverted())
        t2 = fig.text(b1.x1 + 0.005, yc, word, fontsize=12.5, color=INK, va="center_baseline")
        fig.canvas.draw()
        b2 = t2.get_window_extent().transformed(fig.transFigure.inverted())
        fig.patches.append(FancyBboxPatch((x, yc - hh / 2 - 0.004), b2.x1 + 0.010 - x, hh, transform=fig.transFigure,
                                          boxstyle="round,pad=0,rounding_size=0.012", mutation_aspect=W_IN / H_IN,
                                          fc=(1, 1, 1, 0.07), ec=PURPLE_LIGHT, lw=1.0))
        x = b2.x1 + 0.010 + 0.010
    assert x < 0.375, f"the keys of the banner run into the first panel ({x:.3f})"

    # sigma1 against the error ratio r, 29 benchmark flows and 15 DNS flows by band
    a = pd.read_csv(SOURCE / "Fig4_a.csv")
    assert len(a) == 44 and a.is_dns.sum() == 15
    ax = fig.add_axes((0.42, 0.17, 0.245, 0.62))
    style_axes(ax, 12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    x0, x1, y0, y1 = 0.085, 6.6, 0.14, 4.8
    ax.axvspan(x0, 0.8, color=GRAY, alpha=0.13, lw=0, zorder=0)
    ax.axvspan(1.2, x1, color=PURPLE, alpha=0.32, lw=0, zorder=0)
    for v in (0.8, 1.2):
        ax.axvline(v, color=MUTED, lw=1.0, ls=(0, (3, 3)), alpha=0.7, zorder=1)
    ax.axhline(1.0, color=INK, lw=1.1, alpha=0.65, zorder=1)
    for dns, marker, size in ((0, "o", 70), (1, "h", 95)):
        d = a[a.is_dns == dns]
        col = [BAND_COLOR[b] for b in d.band]
        ax.scatter(d.sigma1, d.r_gm, s=size * 4.0, c=col, alpha=0.08, lw=0, zorder=2)          # glow
        if dns:
            ax.scatter(d.sigma1, d.r_gm, s=size, facecolors="none", edgecolors=col, lw=1.6, marker=marker, zorder=3)
        else:
            ax.scatter(d.sigma1, d.r_gm, s=size, c=col, lw=0.6, edgecolors=BG_TOP, marker=marker, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([0.1, 0.3, 0.8, 1.2, 3])
    ax.set_xticklabels(["0.1", "0.3", "0.8", "1.2", "3"])
    ax.set_yticks([0.2, 0.5, 1, 2, 4])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.set_xlabel(f"sensor index {SIG}", color=MUTED, fontsize=13, labelpad=3)
    ax.set_ylabel(r"error ratio $r$, split ÷ single", color=MUTED, fontsize=13, labelpad=2)
    ax.text(0.30, 0.975, "single network", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MUTED,
            fontsize=12.5)
    ax.text(2.8, 0.975, "split", transform=ax.get_xaxis_transform(), ha="center", va="top", color=PURPLE_LIGHT,
            fontsize=12.5, weight="bold")
    ax.text(x1 * 0.94, 1.10, "splitting\nhurts ↑", ha="right", va="bottom", color=MUTED, fontsize=11.5,
            linespacing=1.1)
    ax.text(x1 * 0.94, 0.91, "splitting\nhelps ↓", ha="right", va="top", color=PURPLE_PALE, fontsize=11.5,
            linespacing=1.1)
    handles = [Line2D([], [], ls="", marker="o", ms=7, mfc=MUTED, mec="none"),
               Line2D([], [], ls="", marker="h", ms=8, mfc="none", mec=MUTED, mew=1.4)]
    leg = fig.legend(handles, ["29 benchmark flows", "15 DNS flows"], loc="center left", bbox_to_anchor=(0.415, 0.828),
                     ncol=2, frameon=False, fontsize=11.5, columnspacing=1.2,
                     handletextpad=0.3, borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(MUTED)
    fig.text(0.42, 0.885, f"{SIG} predicts the gain from splitting", fontsize=15, color=INK, weight="bold")

    # M(t) of flow I6 with its 12 equal-load windows and the six switches
    p = plans()[flow_keys()["I6"]]
    t, m = monitor("I6")
    sw = pd.read_csv(SOURCE / "Fig2_c.csv")
    switches = sorted(set(sw[sw.element == "switch"].t.astype(float)))
    assert p["N"] == 12 and len(switches) == 6
    ax = fig.add_axes((0.72, 0.17, 0.25, 0.62))
    style_axes(ax, 12)
    edges = np.asarray(p["edges"])
    for k in range(len(edges) - 1):
        ax.axvspan(edges[k], edges[k + 1], color=INK, alpha=0.10 if k % 2 == 0 else 0.0, lw=0, zorder=0)
    for e in edges[1:-1]:
        ax.axvline(e, color=PURPLE_LIGHT, lw=1.2, alpha=0.9, zorder=1)
    ax.fill_between(t, 0, m, color=PURPLE_LIGHT, alpha=0.35, lw=0, zorder=2)
    ax.plot(t, m, color=PURPLE_PALE, lw=1.7, zorder=3)
    top = 34
    ax.scatter(switches, [top * 0.965] * len(switches), marker="v", s=55, color=AMBER, zorder=4, lw=0)
    ax.text(switches[2] + 1.0, top * 0.965, "switches", color=AMBER, fontsize=11.5, va="center")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, top)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel(r"time $t$", color=MUTED, fontsize=13, labelpad=3)
    ax.set_ylabel(r"$M(t)\,/\,\langle M\rangle$", color=MUTED, fontsize=13, labelpad=2)
    fig.text(0.72, 0.885, f"Flow I6: {SIG} = {p['sigma1']:.2f}, $N$ = {p['N']}", fontsize=15, color=INK, weight="bold")
    fig.text(0.72, 0.818, "equal-load cuts crowd around the switches", fontsize=11.5, color=MUTED)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="none")
    plt.close(fig)
    img = Image.open(buf)
    assert img.size == (2560, 1000), img.size
    round_corners(img, 44).save(out, optimize=True)
    return out


# -------------------- animation --------------------------------------------------------------------------------------
GIF_FLOWS = (("I5", "irregular\nforcing pulses"), ("O5", "onset of\nconvection"),
             ("T6", "3D sweep at a\nchirped frequency"))


def ease(s):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(s, 0, 1))


def mix(c0, c1, s):
    a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    return tuple((1 - s) * a + s * b)


def gif_frame(data, s):
    """One frame: the cuts at fraction s of the way from equal windows (0) to WANO's equal-load cuts (1)."""
    fig = plt.figure(figsize=(10.0, 6.3), dpi=100)
    fig.patch.set_facecolor(BG_TOP)
    fig.text(0.03, 0.945, "Equal-load cuts follow the sensed rate of change $M(t)$", fontsize=19, color=INK,
             weight="bold", va="center")
    fig.text(0.03, 0.895, "Same window count $N$, two placements. Bars: load of each window, dashed line: mean load.",
             fontsize=12.5, color=MUTED, va="center")
    e = ease(s)
    label, color = ("Equal windows", GRAY) if e < 0.5 else ("WANO: equal-load cuts", PURPLE_LIGHT)
    fig.text(0.97, 0.945, label, fontsize=14, color=color, weight="bold", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.8", fc=(1, 1, 1, 0.05), ec=color, lw=1.2))
    line_c = mix(GRAY, PURPLE_LIGHT, e)
    for i, d in enumerate(data):
        y0 = 0.655 - i * 0.272
        fig.text(0.03, y0 + 0.180, d["flow"], fontsize=24, color=INK, weight="bold", va="center")
        fig.text(0.03, y0 + 0.112, f"{SIG} = {d['sigma1']:.2f}", fontsize=14, color=PURPLE_PALE, va="center")
        fig.text(0.03, y0 + 0.064, f"$N$ = {d['N']}", fontsize=14, color=PURPLE_PALE, va="center")
        fig.text(0.03, y0 + 0.030, d["note"], fontsize=11.5, color=MUTED, va="top", linespacing=1.15)
        edges = (1 - e) * d["equal"] + e * d["wano"]
        ax = fig.add_axes((0.215, y0 + 0.085, 0.765, 0.135))
        ax.set_axis_off()
        for k in range(len(edges) - 1):
            if k % 2 == 0:
                ax.axvspan(edges[k], edges[k + 1], color=INK, alpha=0.08, lw=0, zorder=0)
        for x in edges[1:-1]:
            ax.axvline(x, color=line_c, lw=1.4, zorder=1)
        ax.fill_between(d["u"], 0, d["m"], color=PURPLE_LIGHT, alpha=0.30, lw=0, zorder=2)
        ax.plot(d["u"], d["m"], color=PURPLE_PALE, lw=1.3, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, d["m"].max() * 1.04)
        bx = fig.add_axes((0.215, y0 - 0.020, 0.765, 0.095))
        bx.set_axis_off()
        loads = window_loads(d["t"], d["m"], edges * d["T"])
        bx.bar(edges[:-1], loads, width=np.diff(edges), align="edge", color=line_c, alpha=0.85, lw=0.8,
               edgecolor=BG_TOP, zorder=1)
        bx.axhline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)), alpha=0.8, zorder=2)
        bx.set_xlim(0, 1)
        bx.set_ylim(0, 2.6)
    fig.text(0.215, 0.032, "0", fontsize=11, color=MUTED, ha="center")
    fig.text(0.98, 0.032, "T", fontsize=11, color=MUTED, ha="center", style="italic")
    fig.text(0.5975, 0.032, "time", fontsize=11, color=MUTED, ha="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=BG_TOP)
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def animation(out: Path):
    keys, pl = flow_keys(), plans()
    data = []
    for flow, note in GIF_FLOWS:
        p = pl[keys[flow]]
        t, m = monitor(flow)
        T = float(t[-1])
        assert not p["one_network"] and abs(p["edges"][-1] - T) < 1e-9
        data.append(dict(flow=flow, note=note, sigma1=p["sigma1"], N=p["N"], t=t, m=m, T=T, u=t / T,
                         wano=np.asarray(p["edges"]) / T, equal=np.asarray(p["equal_edges"]) / T))
    steps = [0.0] + list(np.linspace(0, 1, 18)[1:-1]) + [1.0] + list(np.linspace(1, 0, 12)[1:-1])
    durations = [1700] + [70] * 16 + [3000] + [55] * 10
    frames = [gif_frame(data, s) for s in steps]
    palette_src = Image.new("RGB", (frames[0].width, frames[0].height * 2))
    palette_src.paste(frames[0], (0, 0))
    palette_src.paste(frames[17], (0, frames[0].height))
    pal = palette_src.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    return out


# -------------------- landing page -----------------------------------------------------------------------------------
def cuts_svg():
    """The animated cuts of flow I5 for docs/index.html: M(t), the windows and their loads, moving between equal
    windows and WANO's equal-load cuts (SVG with SMIL animation, no script)."""
    p = plans()[flow_keys()["I5"]]
    t, m = monitor("I5")
    T = float(t[-1])
    W, H, top, mh, gap, bh = 720, 290, 36, 136, 30, 76
    sx = lambda v: 10 + (W - 20) * v / T  # noqa: E731
    my = lambda v: top + mh * (1 - v / (m.max() * 1.05))  # noqa: E731
    by = lambda v: top + mh + gap + bh * (1 - v / 2.0)  # noqa: E731
    path = "M" + " L".join(f"{sx(a):.1f},{my(b):.1f}" for a, b in zip(t, m))
    area = path + f" L{sx(T):.1f},{my(0):.1f} L{sx(0):.1f},{my(0):.1f} Z"
    eq, wa = np.asarray(p["equal_edges"]), np.asarray(p["edges"])
    leq, lwa = window_loads(t, m, eq), window_loads(t, m, wa)
    assert max(leq.max(), lwa.max()) < 2.0
    timing = ('dur="8s" repeatCount="indefinite" keyTimes="0;0.2;0.36;0.66;0.82;1" calcMode="spline" '
              'keySplines="0 0 1 1;0.45 0 0.55 1;0 0 1 1;0.45 0 0.55 1;0 0 1 1"')

    def anim(attr, a, b, fmt="{:.1f}"):
        a, b = fmt.format(a), fmt.format(b)
        return f'<animate attributeName="{attr}" {timing} values="{a};{a};{b};{b};{a};{a}"/>'

    gray, purple = GRAY, PURPLE_LIGHT
    out = [f'<svg class="cuts" viewBox="0 0 {W} {H}" role="img" aria-label="Flow I5, ten windows: the cuts move '
           'between equal windows and the equal-load cuts of WANO, and the loads of the windows even out.">',
           '<defs><linearGradient id="mfill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#B794F4" '
           'stop-opacity="0.8"/><stop offset="1" stop-color="#B794F4" stop-opacity="0.08"/></linearGradient></defs>']
    for k in range(0, len(eq) - 1, 2):                                   # every other window shaded
        xe, xw = sx(eq[k]), sx(wa[k])
        we, ww = sx(eq[k + 1]) - xe, sx(wa[k + 1]) - xw
        out.append(f'<rect class="win" x="{xe:.1f}" y="{top}" width="{we:.1f}" height="{mh}">'
                   f'{anim("x", xe, xw)}{anim("width", we, ww)}</rect>')
    out.append(f'<path d="{area}" fill="url(#mfill)"/><path d="{path}" class="mline"/>')
    base = by(0)
    for k in range(len(eq) - 1):
        xe, xw = sx(eq[k]), sx(wa[k])
        we, ww = sx(eq[k + 1]) - xe, sx(wa[k + 1]) - xw
        ye, yw = by(leq[k]), by(lwa[k])
        out.append(f'<rect class="bar" x="{xe:.1f}" y="{ye:.1f}" width="{we:.1f}" height="{base - ye:.1f}" '
                   f'fill="{gray}">{anim("x", xe, xw)}{anim("width", we, ww)}{anim("y", ye, yw)}'
                   f'{anim("height", base - ye, base - yw)}'
                   f'{anim("fill", gray, purple, "{}")}</rect>')
    for k in range(1, len(eq) - 1):
        xe, xw = sx(eq[k]), sx(wa[k])
        out.append(f'<line class="cut" x1="{xe:.1f}" x2="{xe:.1f}" y1="{top}" y2="{base:.1f}" stroke="{gray}">'
                   f'{anim("x1", xe, xw)}{anim("x2", xe, xw)}{anim("stroke", gray, purple, "{}")}</line>')
    out.append(f'<line class="mean" x1="10" x2="{W - 10}" y1="{by(1):.1f}" y2="{by(1):.1f}"/>'
               f'<text class="lab" x="12" y="{top - 12}">M(t) at the sensors, flow I5</text>'
               f'<text class="lab" x="12" y="{by(2.0) - 8:.1f}">load of each of the {p["N"]} windows, '
               'dashed line: mean</text>'
               f'<text class="state" x="{W - 12}" y="{top - 12}" text-anchor="end" fill="{gray}">equal windows'
               f'{anim("opacity", 1, 0, "{}")}</text>'
               f'<text class="state" x="{W - 12}" y="{top - 12}" text-anchor="end" fill="{purple}" opacity="0">'
               f'WANO: equal-load cuts{anim("opacity", 0, 1, "{}")}</text>'
               '</svg>')
    return "\n".join(out)


def refresh_index(banner_png: Path):
    """Write the banner (as a data URI) and the animated cuts into the generated blocks of docs/index.html."""
    html = INDEX.read_text(encoding="utf-8")
    uri = "data:image/png;base64," + base64.b64encode(banner_png.read_bytes()).decode("ascii")
    blocks = {"banner": f'<img class="banner" src="{uri}" width="1280" height="500" alt="WANO, the window-adaptive '
                        'neural operator. Left, the sensor index &#963;1 against the error ratio of the split '
                        'chain to the single network at equal GPU time for the 29 benchmark flows and the 15 DNS '
                        'flows. Right, the rate of change M(t) of flow I6 with its 12 equal-load windows.">',
              "cuts": cuts_svg()}
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- generated:{name} -->).*?(<!-- /generated:{name} -->)", re.S)
        assert pat.search(html), f"no generated block {name} in {INDEX}"
        html = pat.sub(lambda mt: mt.group(1) + "\n" + body + "\n" + mt.group(2), html)
    INDEX.write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="folder for the images (default: next to this script)")
    args = ap.parse_args()
    out = args.out or HERE
    out.mkdir(parents=True, exist_ok=True)
    check_loads()
    b = banner(out / "wano_banner.png")
    g = animation(out / "wano_cuts.gif")
    for f in (b, g):
        print(f"wrote {f} ({f.stat().st_size / 1e6:.2f} MB)")
    if args.out is None and INDEX.exists():
        refresh_index(b)
        print(f"refreshed {INDEX}")


if __name__ == "__main__":
    main()
