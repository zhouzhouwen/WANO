"""The figures and tables of the paper from the shipped source data.

Every figure script (Figs. 1-9, Supplementary Figs. 1-9) runs without a display and writes its PDF and its 800 dpi
PNG, the main figures into the figure folder and the Supplementary Figures into its folder si. Fig. 9 is also drawn in
each of the four formats. scripts/paper/supp_tables.py rebuilds Supplementary Tables 1 to 5 and 9 to 11 and the
statistics of Supplementary Notes 1, 4 and 6.

The numbers of the source data equal those recomputed from data/paper_errors.csv with scripts/analyze.py: the error
ratios and the rho of Fig4_a, the pooled ratios of Fig4_b, the test-pair errors of Fig4_c, the overall errors, the
errors by field and by test Re and the single network at equal GPU time of Fig5_a to Fig5_d, Table 1 with the column
of Fig6_d that it shares, the errors of I5 and I6 over [0, T] in Fig7_c and of I6 in Fig2_d, the DNS ratios of Fig8_d
and the errors by flow and field of SuppFig3. The gray diamond of Fig. 4b, Fig. 5a and Table 1 are over three seeds:
their per-seed values are checked against every run that the error table holds (at least seed 0), and their
three-seed values and pooled rows are recomputed from the per-seed values with wano.statistics.pooled_seeds. The values
that the paper prints are asserted in their printed form.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.stats import spearmanr

from conftest import REPO
from wano import statistics as st
from wano.keys import DNS_FLOWS, FLOWS, short
from wano.runs import read_error_table

PAPER = REPO / "scripts" / "paper"
SOURCE = PAPER / "source_data"
MAKE_FIGURES = str(PAPER / "make_figures.py")
SCRIPTS = [f"fig{i}" for i in range(1, 10)] + [f"suppfig{i}" for i in range(1, 10)]
TARGET = {s: f"si/SuppFig{s[7:]}" if s.startswith("supp") else f"Fig{s[3:]}" for s in SCRIPTS}
MAX_WIDTH_PX, MAX_HEIGHT_PX = 180 / 25.4 * 800, 235 / 25.4 * 800         # 180 x 235 mm at 800 dpi


def run(args, **env):
    """A script of the release without a display and without the figure settings of the caller's shell."""
    base = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "MPLBACKEND", "WANO_FIGURE_DIR",
                                                             "WANO_FIGURE_FORMATS")}
    return subprocess.run([sys.executable, "-B", *map(str, args)], env=dict(base, **env), capture_output=True,
                          text=True)


def written(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


# ----------------------------------------------- the figures -----------------------------------------------
@pytest.fixture(scope="module")
def figures(tmp_path_factory):
    """make_figures.py run once for all 18 figures: the figure folder and the finished process."""
    out = tmp_path_factory.mktemp("figures")
    return out, run([MAKE_FIGURES, "--out", out, "--jobs", "4"])


@pytest.mark.parametrize("script", SCRIPTS)
def test_figure(figures, script):
    """The script runs from its source data and writes its figure as PDF and as an 800 dpi PNG within 180 x 235 mm."""
    out, res = figures
    assert f"{script}: {TARGET[script]} (pdf, png) in " in res.stdout, res.stdout[-3000:] + res.stderr[-3000:]
    for ext in ("pdf", "png"):
        assert (out / f"{TARGET[script]}.{ext}").stat().st_size > 10_000, (script, ext)
    with Image.open(out / f"{TARGET[script]}.png") as png:
        assert tuple(round(float(d)) for d in png.info["dpi"]) == (800, 800)
        assert png.width <= MAX_WIDTH_PX + 1 and png.height <= MAX_HEIGHT_PX + 1, png.size


def test_make_figures(figures):
    """Main figures in the figure folder, Supplementary Figures in si, and nothing else."""
    out, res = figures
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert written(out) == sorted(f"{TARGET[s]}.{ext}" for s in SCRIPTS for ext in ("pdf", "png"))


def test_figure_formats(tmp_path):
    """Fig. 9 in the four formats: SVG with text kept as text and fallback fonts for the STIXGeneral glyphs of its
    mathtext, TIFF at 1200 dpi with LZW compression as RGB, 1.5 times the pixel size of the 800 dpi PNG, PDF and SVG
    without a time stamp."""
    out = tmp_path / "all"
    res = run([MAKE_FIGURES, "--out", out, "--only", "fig9"], WANO_FIGURE_FORMATS="pdf,png,svg,tiff")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert written(out) == ["Fig9.pdf", "Fig9.png", "Fig9.svg", "Fig9.tiff"]
    svg = (out / "Fig9.svg").read_bytes()
    assert any(el.tag.endswith("}text") for el in ET.fromstring(svg).iter())
    assert b"font-family: 'STIXGeneral';" not in svg and b"'STIXGeneral', 'STIX Two Math'" in svg
    assert b"<dc:date>" not in svg and b"/CreationDate" not in (out / "Fig9.pdf").read_bytes()
    Image.MAX_IMAGE_PIXELS = None                 # a full page at 1200 dpi holds about 94 million pixels
    with Image.open(out / "Fig9.tiff") as tif:
        assert tif.mode == "RGB" and tif.info["compression"] == "tiff_lzw"
        assert tuple(round(float(d)) for d in tif.info["dpi"]) == (1200, 1200)
        tif_size = tif.size
    with Image.open(out / "Fig9.png") as png:
        assert tuple(round(float(d)) for d in png.info["dpi"]) == (800, 800)
        assert all(abs(t - 1.5 * p) <= 2 for t, p in zip(tif_size, png.size)), (tif_size, png.size)


def test_figure_folder_from_the_environment(tmp_path):
    """Without --out the figure folder is $WANO_FIGURE_DIR, for make_figures.py and for a figure script run on its
    own, and an empty WANO_FIGURE_FORMATS gives the default, PDF and PNG."""
    res = run([MAKE_FIGURES, "--only", "fig7", "suppfig6"], WANO_FIGURE_DIR=str(tmp_path / "a"), WANO_FIGURE_FORMATS="")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert written(tmp_path / "a") == ["Fig7.pdf", "Fig7.png", "si/SuppFig6.pdf", "si/SuppFig6.png"]
    res = run([PAPER / "fig4.py"], WANO_FIGURE_DIR=str(tmp_path / "b"), WANO_FIGURE_FORMATS="png")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert written(tmp_path / "b") == ["Fig4.png"]
    res = run([MAKE_FIGURES, "--out", tmp_path / "c", "--only", "fig4"], WANO_FIGURE_FORMATS="jpg")
    assert res.returncode != 0 and "fig4: failed" in res.stdout and "WANO_FIGURE_FORMATS must name" in res.stdout


def test_readme_lists_the_source_data():
    """scripts/paper/README.md names every source-data table once, with .gz where the table is gzipped, and names no
    table that is not there."""
    readme = (PAPER / "README.md").read_text()
    named = re.findall(r"`((?:Supp)?(?:Fig\d+_[a-z]|Table\d+)\.csv(?:\.gz)?)`", readme)
    shipped = sorted(p.name for p in SOURCE.iterdir())
    assert sorted(set(named)) == shipped
    rows = [ln for ln in readme.splitlines() if ln.startswith("|")]
    for name in shipped:
        assert sum(f"`{name}`" in ln for ln in rows) == 1, name


# ----------------------------------------------- the tables -----------------------------------------------
def test_p_values_print_as_in_the_paper():
    """Two decimals from 0.1, three decimals below, and below 0.001 one significant digit times a power of ten (two
    digits for the P of a correlation), each rounded half up."""
    spec = importlib.util.spec_from_file_location("wano_supp_tables", PAPER / "supp_tables.py")
    tables = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tables)
    printed = {0.5469: "0.55", 0.1: "0.10", 0.0995: "0.10", 0.0781: "0.078", 0.0625: "0.063", 0.0168: "0.017",
               0.001465: "0.001", 0.00097: "0.001", 0.00096: "0.001", 0.0007324: "7 × 10^-4", 0.0004883: "5 × 10^-4",
               0.00025: "3 × 10^-4", 0.0002441: "2 × 10^-4", 9.6e-5: "1 × 10^-4", 5.3e-5: "5 × 10^-5"}
    assert {p: tables.fmt_p(p) for p in printed} == printed
    assert (tables.fmt_p(1.83e-11, 2), tables.fmt_p(1.5e-5, 2), tables.fmt_p(float("nan"))) == \
        ("1.8 × 10^-11", "1.5 × 10^-5", "–")


def test_supp_tables():
    res = run([PAPER / "supp_tables.py"])
    assert res.returncode == 0, res.stderr[-3000:]
    out = res.stdout
    for head in ("Supplementary Table 1 |", "Supplementary Note 1 |", "Supplementary Table 2 |",
                 "Supplementary Table 3a |", "Supplementary Table 3b |", "Supplementary Table 3c |",
                 "Supplementary Table 3 |", "Supplementary Table 4 |", "Supplementary Note 4 |",
                 "Supplementary Table 5 |", "Supplementary Note 6 | sigma1 and the gain from splitting",
                 "Supplementary Note 6 | leave one family out", "Supplementary Note 6 | sigma1 from one field",
                 "Supplementary Note 6, the DNS flows |", "Supplementary Table 9 |", "Supplementary Table 10 |",
                 "Supplementary Table 11a |", "Supplementary Table 11b |"):
        assert out.count(head) == 1, head
    assert out.count("Supplementary Note 6 |") == 3
    block = {m.group(1): m.group(2).splitlines() for m in
             re.finditer(r"\nSupplementary (\w+ \w+) \|[^\n]*\n(.*?)(?=\n\n|\Z)", out, flags=re.S)}
    assert [len(block[k]) for k in ("Table 1", "Table 2", "Table 3b", "Table 3c", "Table 3", "Table 4", "Table 5",
                                    "Table 9", "Table 10", "Table 11a")] == \
        [30, 30, 53, 19, 25, 15, 36, 23, 8, 18]   # with the heading row; Tables 5, 9 and 10 with the lines after them
    lines = [" ".join(ln.split()) for ln in out.splitlines()]
    for line in (
            # Supplementary Table 1 and Note 1
            "Impulsive events (I) I1 40 8–256 2 0 E 0.32 1 (4) 1.56 (1.36–1.95)^b",
            "P3 40 100–1,600 7 1^a E 1.04 10 1.33 (1.25–1.45)",
            "T6 24 25–400 0.7 0 EM 4.61 20 0.28 (0.27–0.29)",
            "410 test pairs: 110 at sigma1 < 0.8, 115 at 0.8 <= sigma1 < 1.2, 185 at sigma1 >= 1.2",
            "split chains of the 29 flows: N from 4 to 20 (median 12), 362 windows, 1,086,000 optimizer steps",
            # Supplementary Table 2 (WANO, single network at equal GPU time and at the same steps, units of 1e-3)
            "I4 0.93 2 0.5 0.5", "S3 0.55 4 2 4", "T5 4.06 4 1 1",
            # Supplementary Table 3
            "All All 29 410 3.74 5.35 0.70 [0.56, 0.86] 16/1/12 0.017",
            "sigma1 < 0.8 All 8 110 1.59 1.42 1.12 [1.07, 1.19] 0/0/8 0.008",
            "sigma1 >= 1.2 All 13 185 3.21 7.33 0.44 [0.31, 0.60] 12/1/0 5 × 10^-4",
            "Pressure 11 55 3.80 9.84 0.39 [0.27, 0.55] 10/0/1 0.002",
            "Temperature 13 65 5.08 10.94 0.46 [0.34, 0.63] 13/0/0 2 × 10^-4",
            "Interpolation Re 13 111 1.96 4.59 0.43 [0.29, 0.61] 11/0/2 0.001",
            "Extrapolation Re 13 74 6.70 14.77 0.45 [0.33, 0.60] 12/1/0 2 × 10^-4",
            # Supplementary Table 4 and Note 4
            "T6 4.61 0.29 0.27 0.66 1,230 0.66 EP 0.50 0.41 19",
            "S6 1.91 0.17 0.12 0.07 1,166 0.12 W192 0.07 0.18 21",
            "Pooled 0.44 0.40 0.59 0.63 0.52 0.57",
            "Equal parameters: 0.59 [0.41, 0.79], 12/0/1, P = 0.005, GPU time 11.1 (7.2–11.6) times WANO's",
            "Best single network: 0.63 [0.46, 0.83], 10/2/1, P = 0.006, GPU time 10.5 (0.9–11.6) times WANO's",
            "Width 512: 0.52 [0.37, 0.69], 11/2/0, P = 5 × 10^-4, GPU time 3.4 (2D) and 3.2 (3D) times WANO's",
            "Dense collocation: 0.57 [0.44, 0.73], 12/0/1, P = 5 × 10^-4, GPU time 24.5 (15.4–30.9) times WANO's",
            "Dense collocation / width 192 at the same steps and learning rate: 0.71 [0.62, 0.82], 11/1/1, P = 0.002",
            "All 29 flows, WANO as deployed / single network at the same steps: 0.64 [0.51, 0.79], 17/8/4, "
            "P = 5 × 10^-4",
            # Supplementary Table 5
            "I6 1.22 12 6 24 6.61 0.82 6.74 0.83", "T4 3.98 20 20 40 1.00^a 1.27 1.00^a 1.27",
            "Pooled 1.16 [1.02, 1.38] 1.15 [1.04, 1.28] 1.13 [0.99, 1.34] 1.12 [1.01, 1.23]",
            "c = 5 against WANO's three seeds 1.13 [0.99, 1.34], 14/9/6, P = 0.081",
            "c = 20 against WANO's seed 0 1.15 [1.04, 1.28], 16/3/10, P = 0.039",
            # Supplementary Note 6
            "sigma1 and log r (three seeds, 29 flows): Spearman rho = -0.90, exact two-sided permutation P = "
            "1.5 × 10^-10 (n = 29)",
            "each flow left out in turn: rho from -0.93 (without P5) to -0.89 (without S1)",
            "leave-one-out sign test: 25 of 29 right, exact P = 1.8 × 10^-4 (all 51,895,935 arrangements of the 12 "
            "losses)",
            "within-family rho = -0.80, exact permutation P = 1.3 × 10^-5 (all 37,623,398,400,000 permutations of "
            "sigma1 within the families)",
            "Equal windows / width 512 (seed 0, learning rate 1e-3, same steps, 29 flows): Spearman rho with sigma1 "
            "= -0.64, P = 2.6 × 10^-4 (permutation test)",
            "sigma1 < 0.8 pooled 0.56 [0.46, 0.67], 8/0/0, P = 0.008 (Holm 0.023) (n = 8)",
            # Supplementary Note 6, the threshold learned on four families and sigma1 from one field (records rebuilt
            # from the closed forms; the velocity of S6 never changes and gives no sigma1)
            "threshold with the family held out: P 0.996, I 1.158, T 1.158, S 0.854, O 1.185",
            "right signs of the gain: 8 of 8 at sigma1 < 0.8, 0 of 8 at 0.8 <= sigma1 < 1.2, 13 of 13 at "
            "sigma1 >= 1.2",
            "0.8 <= sigma1 < 1.2: the split chain won in I4, I5, O1, O2 and lost in P3, P4, S4, S5",
            "cuts with as many right signs on the four families: P held out 0.854, 0.996, 1.158; S held out 0.854, "
            "1.141",
            "with any of these cuts: right signs 21 of 21 outside 0.8 <= sigma1 < 1.2, 0 to 3 of 8 inside",
            "velocity n = 28 rho = -0.71 all fields on the same flows -0.91 decision changed in 5 flows (I3, I7, S2, "
            "S3, S4), against the measured gain in 4 (I3, I7, S2, S3)",
            "pressure n = 24 rho = -0.78 all fields on the same flows -0.89 decision changed in 2 flows (P1, P2), "
            "against the measured gain in 2 (P1, P2)",
            "temperature n = 29 rho = -0.72 all fields on the same flows -0.90 decision changed in 5 flows (P1, P2, "
            "S1, S2, S3), against the measured gain in 5 (P1, P2, S1, S2, S3)",
            "no sigma1: the velocity of S6 (steady); the pressure of P4, I2, S1, S6, O4 (zero)",
            "all three fields: 12 changed decisions, 11 against the measured gain: 10 split P1, P2, I3, S1, S2, S3, "
            "where the split chain lost, and 1 trained a single network in I7, where it won",
            "not against the measured gain: S4, velocity alone sigma1 = 0.58, a single network where the split chain "
            "lost (r = 1.30)",
            # Supplementary Tables 3b and 3c, DNS rows (three seeds)
            "DNS15 1.52 0.00171 0.141 0.000621 0.204", "All DNS flows (15) 0.886 13.8 5.79 0.994 13.1 6.13",
            "DNS8 0.62 1 5.10 47.4 24.9 5.28 46.9 25.3", "All DNS flows (15) 0.805 13.9 5.46 0.790 13.7 5.27",
            # Supplementary Note 6, the DNS flows
            "sigma1 < 0.8, where WANO trains a single network (n = 6) pooled r per seed 1.337, 1.329, 1.269; W/T/L "
            "per seed 0/0/6, 0/0/6, 0/0/6",
            "DNS10 (sigma1 0.90): r per seed 0.926, 1.037, 0.646 (win, loss, win)",
            "DNS14 (sigma1 1.50): r per seed 0.903, 1.007, 0.830 (win, tie, win)",
            # Supplementary Tables 9 and 10
            "sigma1 < 0.8, where WANO trains a single network DNS4 0.17 4 1.240/1.580/1.080 1.284 2.760 0.768 0.999 "
            "1.033 1.126",
            "DNS15 1.52 15 0.637/0.869/0.683 0.723 0.362 1.444 0.723 0.593",
            "Pooled 1.337/1.329/1.269 1.311 [1.15, 1.52] 1.789 0.875 1.441 1.047 0.965",
            "All 15 DNS flows Pooled 1.060/1.061/1.007 1.042 [0.88, 1.23] 1.121 0.946 1.059 0.951 0.943",
            "sigma1 < 0.8: split chain / WANO's single network 1.25 [1.11, 1.42], 0/1/5, P = 0.031 (n = 6)",
            "split chain / equal windows at 1e-3: the 9 flows that WANO splits 0.93 [0.83, 1.01], 5/2/2, P = 0.30; "
            "all 15 0.94 [0.88, 1.01], 8/2/5, P = 0.14",
            "sigma1 < 0.8 (8, 6, 14) 1.62 [1.35, 2.00], 0/0/8, P = 0.008 1.31 [1.15, 1.52], 0/0/6, P = 0.031 "
            "1.47 [1.30, 1.70], 0/0/14, P = 1 × 10^-4",
            "sigma1 >= 1.2 (13, 4, 17) 0.45 [0.32, 0.61], 13/0/0, P = 2 × 10^-4 0.79 [0.68, 0.90], 4/0/0, P = 0.125 "
            "0.51 [0.38, 0.66], 17/0/0, P = 2 × 10^-5",
            "WANO as deployed, all flows (29, 15, 44) 0.70 [0.56, 0.86], 18/0/11, P = 0.011 0.95 [0.84, 1.09], 8/0/7, "
            "P = 0.39 0.78 [0.67, 0.90], 26/0/18, P = 0.009",
            "Holm-adjusted P over the three bands: benchmark flows 0.016, 0.55, 7 × 10^-4; DNS flows 0.094, 1.00, "
            "0.25; all 44 flows 2 × 10^-4, 0.54, 5 × 10^-5",
            # Supplementary Table 11a (flows by sigma1, the DNS flow last) and 11b
            "T1 1.72 112.1 1 / 1 1.715 Capped 1 / 1 1.690 Capped 1.715 Capped",
            "DNS1 0.92 55.8 1 / 1 2.247 Uncapped",
            "WANO, equal GPU time sigma1 < 0.8 (8) 1.653 [1.38, 2.05], 0/0/8, P = 0.008 1.658 [1.38, 2.06], 0/0/8, "
            "P = 0.008",
            "sigma1 >= 1.2 (13) 0.463 [0.34, 0.62], 13/0/0, P = 2 × 10^-4 0.463 [0.34, 0.62], 13/0/0, P = 2 × 10^-4",
            "DNS5 0.51 113.1", "DNS9 0.62 98.5",
            "WANO, equal GPU time, DNS flows DNS1 (1) 0.837 0.372",
            "DNS flows where only the capped single network was trained (no better-of value): DNS5, DNS6, DNS7, DNS8, "
            "DNS9"):
        assert line in lines, line
    assert [ln.split()[0] for ln in block["Table 11a"][1:]] == ["S1", "P1", "P2", "I3", "S4", "P4", "S5", "O3", "I7",
                                                               "T1", "P5", "DNS5", "DNS6", "DNS7", "DNS8", "DNS9",
                                                               "DNS1"]
    assert "Left out of the table, as the same values appear in it: the 4 comparisons of section 7" in out


# ----------------------------- source data against the error table -----------------------------
FIELD = {"velocity": "velocity", "pressure": "p", "temperature": "th"}        # field group in the error table
KIND = {"interpolation": "interp", "extrapolation": "extrap"}                 # kind of test Re in the error table
BAND = {"<0.8": "sigma1 < 0.8", "0.8-1.2": "0.8 <= sigma1 < 1.2", ">=1.2": "sigma1 >= 1.2", "all": "all"}
KEYS = {short(k): k for k in FLOWS + DNS_FLOWS}
SEED_COLS = ("seed0", "second_seed", "third_seed")                            # the seeds 0, 1000003 and 2000003


@pytest.fixture(scope="module")
def table_runs():
    """scripts/analyze.py (its labels and its Runs, which picks the seed-0 rates) on data/paper_errors.csv."""
    spec = importlib.util.spec_from_file_location("wano_analyze_sd", REPO / "scripts" / "analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    return an, an.Runs(read_error_table(REPO / "data" / "paper_errors.csv"))


def flow_ratio(runs, flow, m, b, seed, lr_m=None, lr_b=None, field=None):
    """exp of the mean pair log ratio of method m over baseline b in one flow at one seed (rates: the seed-0 picks
    unless given) and the number of test pairs."""
    em = runs.at(flow, m, seed, lr_m if lr_m is not None else runs.pick(flow, m))
    eb = runs.at(flow, b, seed, lr_b if lr_b is not None else runs.pick(flow, b))
    f = st.flow_log_ratio(em["errors"], eb["errors"], field=field)
    return math.exp(f["log"]), f["n"]


def gm(v):
    return math.exp(np.mean(np.log(np.asarray(list(v), float))))


def subset(errors, field=None, kind=None, re_index=None):
    """The test errors of one run with this field group, kind of test Re and Re index (None: all)."""
    return {k: e for k, e in errors.items() if field in (None, k[1]) and kind in (None, k[2])
            and (re_index is None or int(k[0]) == re_index)}


def deployed(an, runs):
    """flow -> seed-0 test errors of WANO as deployed (the single network at the same steps where sigma1 < 0.8, the
    split chain elsewhere) and of the single network at equal GPU time, at the picked learning rates."""
    wano = {c: runs.errors([c], an.SINGLE if runs.sigma1[c] < 0.8 else an.SPLIT)[c] for c in FLOWS}
    return wano, runs.errors(FLOWS, an.SINGLE12)


def band_flows(runs, band):
    lo, hi = {"sigma1 < 0.8": (0, 0.8), "0.8 <= sigma1 < 1.2": (0.8, 1.2), "sigma1 >= 1.2": (1.2, math.inf),
              "all": (0, math.inf)}[band]
    return [c for c in FLOWS if lo <= runs.sigma1[c] < hi]


def assert_pooled(row, res, wano, single, flows):
    """A pooled row of Fig5_a, b or c against the comparison ``res`` of the same test pairs: the geometric-mean errors
    of the two methods over the pairs, their ratio with its interval, the reduction, the flows with a lower error,
    W/T/L and the Wilcoxon P."""
    ew, es = gm(e for c in flows for e in wano[c].values()), gm(e for c in flows for e in single[c].values())
    assert (row.error_wano, row.error_single_network) == pytest.approx((ew, es), rel=1e-9)
    assert (row.ratio_wano_over_network, row.ci95_lo, row.ci95_hi) == pytest.approx((res["ratio"], *res["ci"]),
                                                                                     rel=1e-9)
    assert row.ratio_wano_over_network == pytest.approx(ew / es, rel=1e-9)
    assert row.reduction == pytest.approx(1 - ew / es, rel=1e-9)
    assert (row.n_flows, row.n_pairs) == (res["n"], sum(len(wano[c]) for c in flows))
    assert (row.W_wano, row["T"], row.L_wano) == tuple(res["wtl"])
    assert row.flows_lower == sum(v < 1 for v in res["per_flow"].values())
    assert row.wilcoxon_P == pytest.approx(res["wilcoxon_p"], rel=1e-9)


def test_fig4a_against_the_error_table(table_runs):
    """Fig4_a, the 29 benchmark flows and the 15 DNS flows: WANO's split chain over the single network at equal GPU
    time at the three seeds, their geometric mean and range, the picked learning rates and the test pairs. The
    Spearman rho of sigma1 and the three-seed log r over the 29 benchmark flows is that of the analysis, rho = -0.90
    (t-approximation P 1.8e-11), and Fig. 4a prints it with its exact two-sided permutation P, 1.5e-10."""
    an, runs = table_runs
    a = pd.read_csv(SOURCE / "Fig4_a.csv").set_index("flow")
    assert sorted(a.index) == sorted(KEYS) and len(a) == 44
    for c, k in KEYS.items():
        per = [flow_ratio(runs, k, an.SPLIT, an.SINGLE12, s) for s in an.SEEDS]
        rs = [x for x, _ in per]
        row = a.loc[c]
        assert bool(row.is_dns) == (k in DNS_FLOWS) and row.n_pairs == per[0][1], c
        assert row.sigma1 == pytest.approx(runs.sigma1[k], rel=1e-12), c
        assert (row.lr_split_chain, row.lr_single_network) == (runs.pick(k, an.SPLIT), runs.pick(k, an.SINGLE12)), c
        assert [row.r_seed0, row.r_second_seed, row.r_third_seed] == pytest.approx(rs, rel=1e-8), c
        assert row.r_gm == pytest.approx(gm(rs), rel=1e-8), c
        assert (row.r_seed_min, row.r_seed_max) == pytest.approx((min(rs), max(rs)), rel=1e-8), c
        assert row.outcome == ("W" if gm(rs) < 1 else "L"), c
    bench = a.loc[[short(k) for k in FLOWS]]
    rho, p = spearmanr(bench.sigma1, np.log(bench.r_gm))
    rel = an.section_seeds(runs)[0]["sigma1_relation"]
    assert (rho, p) == pytest.approx((rel["rho"], rel["rho_p_t"]), rel=1e-9)
    exact = st.spearman_exact_p(bench.sigma1, np.log(bench.r_gm))                # the P that Fig. 4a prints
    assert exact["rho"] == pytest.approx(rho, rel=1e-12) and exact["K"] == 390
    assert (f"{rho:.2f}", f"{exact['p_two']:.1e}", f"{p:.1e}", len(bench)) == ("-0.90", "1.5e-10", "1.8e-11", 29)
    assert [f"{x:.2f}" for x in rel["rho_ci"]] == ["-0.94", "-0.76"]
    assert ((bench.outcome == "W").sum(), (bench.outcome == "L").sum()) == (17, 12)


def test_fig4bc_against_the_error_table(table_runs):
    """Fig4_c: the seed-0 test errors of WANO's split chain and of the single network at equal GPU time, both at their
    picked learning rates, in the 410 test pairs of the 29 benchmark flows. Their geometric means in the band
    sigma1 >= 1.2 are the 3.2% and 7.3% of the paper. Fig4_b: the pooled ratios of the split chain over the single
    network at equal GPU time in the three sigma1 bands (three seeds, scripts/analyze.py, section 5) and over
    WANO's single network where sigma1 < 0.8 (three seeds; seed 0 is the reciprocal of section 4, and the
    whole entry is recomputed when the error table holds all three seeds), each pooled ratio the geometric mean of the
    pooled ratios of the three seeds, with the values as the figure prints them."""
    an, runs = table_runs
    pairs = pd.read_csv(SOURCE / "Fig4_c.csv")
    assert len(pairs) == 410 and sorted(pairs.flow.unique()) == sorted(short(k) for k in FLOWS)
    assert pairs.band.value_counts().to_dict() == {"<0.8": 110, "0.8-1.2": 115, ">=1.2": 185}
    for r in pairs.itertuples():
        k = KEYS[r.flow]
        lr = (runs.pick(k, an.SPLIT), runs.pick(k, an.SINGLE12))
        assert (r.lr_split_chain, r.lr_single_network) == lr, r
        key = (str(int(r.re_index)), FIELD[r.field_group], KIND[r.test_re])
        errors = (runs.at(k, an.SPLIT, 0, lr[0])["errors"][key], runs.at(k, an.SINGLE12, 0, lr[1])["errors"][key])
        assert (r.error_split_chain, r.error_single_network) == pytest.approx(errors, rel=1e-9), r
    high = pairs[pairs.band == ">=1.2"]
    assert (f"{100 * gm(high.error_split_chain):.1f}", f"{100 * gm(high.error_single_network):.1f}") == ("3.2", "7.3")
    seeds, _ = an.section_seeds(runs)
    rule, _ = an.section_rule(runs)
    b = pd.read_csv(SOURCE / "Fig4_b.csv").set_index("entry")
    assert list(b.index) == [1, 2, 3, 4]
    low = band_flows(runs, "sigma1 < 0.8")
    for entry, r in b.iterrows():
        per_seed = [r.pooled_seed0, r.pooled_second_seed, r.pooled_third_seed]
        assert r.seeds == "three seeds" and r.pooled == pytest.approx(gm(per_seed), rel=1e-12), entry
        if entry <= 3:
            x = seeds["split_over_single_x12"][BAND[r.band]]
        else:                          # split chain / the single network at the same steps, both at their seed-0 picks
            assert r.pooled_seed0 == pytest.approx(1 / rule["one_network_over_split"]["ratio"], rel=1e-9)
            names, logr, logr_sum, n_m = an.seed_matrix(runs, low, an.SPLIT, an.SINGLE)
            if names != low:           # an error table without the other seeds of this single network
                assert (r.n_flows, r.n_pairs) == (8, 110)
                continue
            x = st.pooled_seeds(logr, logr_sum, n_m, seed=an.BAND_BOOT_SEED["sigma1 < 0.8"])
        ratio, ci, wtl = x["ratio"], x["ci"], tuple(x["wtl"])
        assert (r.pooled, r.ci_lo, r.ci_hi) == pytest.approx((ratio, *ci), rel=1e-9), entry
        assert per_seed == pytest.approx(x["per_seed"], rel=1e-9), entry
        assert (r["W"], r["T"], r["L"], r.n_flows) == (*wtl, x["n"]), entry
        assert r.wilcoxon_P_two_sided == pytest.approx(x["wilcoxon_p"], rel=1e-9), entry
    for entry, r in b.iterrows():
        assert r.printed_ratio == f"{r.pooled:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]", entry
        assert r.printed_WTL == f"{r['W']}/{r['T']}/{r['L']}", entry
    assert list(b.printed_ratio) == ["1.62 [1.35, 2.00]", "0.95 [0.80, 1.14]", "0.45 [0.32, 0.61]", "1.45 [1.23, 1.79]"]
    assert list(b.printed_WTL) == ["0/0/8", "4/0/4", "13/0/0", "0/1/7"]
    assert list(b.printed_P) == ["0.008", "0.55", "2 x 10^-4", "0.008"]


def test_fig5a_against_the_error_table(table_runs):
    """Fig5_a, over three seeds: per flow, the geometric-mean test errors of the single network at equal GPU time and
    of WANO as deployed at each seed, checked for every run that the error table holds (at least seed 0), and over
    the seeds; per sigma1 band and over
    the 410 test pairs of the 29 flows, the pair-weighted geometric means and wano.statistics.pooled_seeds of the
    per-seed flow ratios, seed 0 being section 4 of the analysis. The error falls from 5.49% to 3.87%."""
    an, runs = table_runs
    a = pd.read_csv(SOURCE / "Fig5_a.csv")
    assert set(a.seeds) == {"three seeds"}
    flows = a[a.row_type == "flow"].set_index("flow")
    assert sorted(flows.index) == sorted(short(k) for k in FLOWS)
    held = 0
    for c, row in flows.iterrows():
        k = KEYS[c]
        label = an.SINGLE if runs.sigma1[k] < 0.8 else an.SPLIT                      # WANO as deployed
        for col, lab in (("error_wano", label), ("error_single_network", an.SINGLE12)):
            for seed, sc in zip(an.SEEDS, SEED_COLS):
                run = runs.at(k, lab, seed, runs.pick(k, lab))
                assert run is not None or seed != 0, (c, col)
                if run is not None:
                    assert row[f"{col}_{sc}"] == pytest.approx(gm(run["errors"].values()), rel=1e-9), (c, col, sc)
                    assert len(run["errors"]) == row.n_pairs, (c, col, sc)
                    held += 1
            assert row[col] == pytest.approx(gm(row[f"{col}_{sc}"] for sc in SEED_COLS), rel=1e-9), (c, col)
        assert row.ratio_wano_over_network == pytest.approx(row.error_wano / row.error_single_network, rel=1e-9), c
        assert BAND[row.group] == next(b for b in BAND.values() if k in band_flows(runs, b)), c
        assert row.wano_network == ("single network, WANO's steps" if runs.sigma1[k] < 0.8 else "split chain"), c
    assert held >= 2 * 29 + 2 * 29 + 2 * 21             # seed 0; the other seeds where the error table holds them
    pooled = a[a.row_type == "pooled"].set_index("group")
    assert list(pooled.index) == ["all", "<0.8", "0.8-1.2", ">=1.2"]
    for group, row in pooled.iterrows():
        f = flows.loc[[short(k) for k in band_flows(runs, BAND[group])]]           # the analysis order
        n = f.n_pairs.to_numpy(float)
        logr = np.log(f[[f"error_wano_{sc}" for sc in SEED_COLS]].to_numpy(float)
                      / f[[f"error_single_network_{sc}" for sc in SEED_COLS]].to_numpy(float))
        res = st.pooled_seeds(logr, logr * n[:, None], np.repeat(n[:, None], 3, 1),
                              seed=an.BAND_BOOT_SEED[BAND[group]])
        assert (row.ratio_wano_over_network, row.ci95_lo, row.ci95_hi) == pytest.approx((res["ratio"], *res["ci"]),
                                                                                         rel=1e-8), group
        assert (row.n_flows, row.n_pairs, row.W_wano, row["T"], row.L_wano) == (res["n"], n.sum(), *res["wtl"]), group
        assert row.wilcoxon_P == pytest.approx(res["wilcoxon_p"], rel=1e-9), group
        assert row.flows_lower == int((logr.mean(1) < 0).sum()), group
        for col in ("error_wano", "error_single_network"):
            for sc in ("",) + tuple("_" + x for x in SEED_COLS):
                v = math.exp(float((n * np.log(f[col + sc].to_numpy(float))).sum() / n.sum()))
                assert row[col + sc] == pytest.approx(v, rel=1e-9), (group, col + sc)
        assert row.ratio_wano_over_network == pytest.approx(row.error_wano / row.error_single_network, rel=1e-9)
        assert row.reduction == pytest.approx(1 - row.ratio_wano_over_network, abs=1e-9)    # ten digits in the table
    rule, _ = an.section_rule(runs)                         # seed 0: WANO as deployed / single network x1.2
    assert pooled.error_wano_seed0["all"] / pooled.error_single_network_seed0["all"] == pytest.approx(
        rule["wano_over_single_x12"]["ratio"], rel=1e-9)
    printed = {g: (f"{100 * r.error_single_network:.2f}", f"{100 * r.error_wano:.2f}") for g, r in pooled.iterrows()}
    assert printed == {"all": ("5.49", "3.87"), "<0.8": ("1.50", "1.67"), "0.8-1.2": ("11.90", "11.27"),
                       ">=1.2": ("7.34", "3.28")}
    assert f"{100 * pooled.reduction['all']:.0f}" == "30" and pooled.n_pairs["all"] == 410
    r = pooled.loc["all"]
    assert (f"{r.ratio_wano_over_network:.2f} [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]", r.W_wano, r["T"], r.L_wano,
            f"{r.wilcoxon_P:.3f}") == ("0.70 [0.56, 0.86]", 18, 0, 11, "0.011")


def test_fig5bc_against_the_error_table(table_runs):
    """Fig5_b and Fig5_c, the 13 flows with sigma1 >= 1.2 at seed 0: the test errors of the single network at equal
    GPU time and of WANO by field (velocity, pressure and temperature fall by 54%, 61% and 54%, in 11 of 13, 10 of 11
    and 13 of 13 flows) and by test Re (the three interpolation Re, the two extrapolation Re and each of the five),
    per flow and pooled."""
    an, runs = table_runs
    wano, single = deployed(an, runs)
    high = band_flows(runs, "sigma1 >= 1.2")

    def check(table, select):
        """The flow rows and pooled rows of one table, whose test pairs ``select(row)`` picks from a run."""
        seen = 0
        for row in table.itertuples():
            sel = select(row)
            if row.row_type == "flow":
                ew, es = (subset(e[KEYS[row.flow]], **sel) for e in (wano, single))
                assert (row.error_wano, row.error_single_network) == pytest.approx((gm(ew.values()), gm(es.values())),
                                                                                   rel=1e-9), row
                assert row.n_pairs == len(ew) and row.ratio_wano_over_network == pytest.approx(
                    row.error_wano / row.error_single_network, rel=1e-9), row
                seen += 1
            else:
                fl = [c for c in high if subset(wano[c], **sel)]
                w, s = ({c: subset(e[c], **sel) for c in fl} for e in (wano, single))
                assert_pooled(table.loc[row.Index], st.compare(w, s, fl), w, s, fl)
        return seen

    b = pd.read_csv(SOURCE / "Fig5_b.csv")
    assert check(b, lambda r: dict(field=FIELD[r.field_group])) == 13 + 11 + 13
    pooled = b[b.row_type == "pooled"].set_index("field_group")
    assert list(pooled.index) == ["velocity", "pressure", "temperature"]
    assert [f"{100 * x:.0f}" for x in pooled.reduction] == ["54", "61", "54"]
    assert list(zip(pooled.flows_lower.astype(int), pooled.n_flows.astype(int))) == [(11, 13), (10, 11), (13, 13)]
    assert [f"{100 * x:.2f}" for x in pooled.error_single_network] == ["3.82", "9.84", "10.94"]
    assert [f"{100 * x:.2f}" for x in pooled.error_wano] == ["1.75", "3.80", "5.08"]
    for field, row in pooled.iterrows():                    # the same numbers from the analysis function
        res = st.compare(wano, single, high, field=FIELD[field])
        assert row.ratio_wano_over_network == pytest.approx(res["ratio"], rel=1e-9), field

    c = pd.read_csv(SOURCE / "Fig5_c.csv")
    n = check(c, lambda r: dict(kind=KIND[r.test_re],
                                           re_index=None if math.isnan(r.re_index) else int(r.re_index)))
    assert n == 13 * (2 + 5)
    kinds = c[(c.row_type == "pooled") & c.re_index.isna()].set_index("test_re")
    assert {k: f"{r.ratio_wano_over_network:.2f} [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]" for k, r in kinds.iterrows()} == \
        {"interpolation": "0.43 [0.29, 0.61]", "extrapolation": "0.45 [0.33, 0.60]"}
    assert {k: (f"{100 * r.error_wano:.2f}", f"{100 * r.error_single_network:.2f}") for k, r in kinds.iterrows()} == \
        {"interpolation": ("1.96", "4.59"), "extrapolation": ("6.70", "14.77")}
    for kind, row in kinds.iterrows():
        res = st.compare(wano, single, high, split=KIND[kind])
        assert row.ratio_wano_over_network == pytest.approx(res["ratio"], rel=1e-9), kind


def test_fig5d_against_the_error_table(table_runs):
    """Fig5_d, the 13 flows with sigma1 >= 1.2 at seed 0: the row of the single network at equal GPU time is section 3
    of the analysis, and the pooled row of every stronger single network follows from its flow rows with the statistics
    of the paper. WANO's error is 0.52 to 0.63 times theirs."""
    an, runs = table_runs
    d = pd.read_csv(SOURCE / "Fig5_d.csv")
    high = band_flows(runs, "sigma1 >= 1.2")
    res = an.section_equal_gpu(runs)[0]["sigma1 >= 1.2"]["split_over_single_x12"]
    ratios = {}
    for network, g in d[d.row_type == "flow"].groupby("network", sort=False):
        g = g.set_index("flow")
        assert sorted(g.index) == sorted(short(c) for c in high), network
        mine = st.compare_ratios(g.ratio_wano_over_network.to_dict(), g.n_pairs.to_dict(), [short(c) for c in high])
        row = d[(d.row_type == "pooled") & (d.network == network)].iloc[0]
        assert (row.ratio_wano_over_network, row.ci95_lo, row.ci95_hi, row.wilcoxon_P) == pytest.approx(
            (mine["ratio"], *mine["ci"], mine["wilcoxon_p"]), rel=1e-9), network
        assert (row.n_flows, row.W_wano, row["T"], row.L_wano) == (13, *mine["wtl"]), network
        assert row.gpu_time_over_wano == pytest.approx(g.gpu_time_over_wano.median(), rel=1e-9), network
        ratios[network] = mine["ratio"]
        if network == "single network (equal GPU time)":
            assert {KEYS[c]: v for c, v in g.ratio_wano_over_network.items()} == pytest.approx(res["per_flow"],
                                                                                               rel=1e-9)
            assert (mine["ratio"], *mine["ci"], mine["wtl"]) == pytest.approx((res["ratio"], *res["ci"], res["wtl"]),
                                                                              rel=1e-9)
    stronger = sorted(f"{v:.2f}" for k, v in ratios.items() if k != "single network (equal GPU time)")
    assert stronger == ["0.52", "0.57", "0.59", "0.63"]


def test_table1_against_the_error_table(table_runs):
    """Table1.csv, over three seeds: per flow, the ratios of the three networks at learning rate 1e-3 at each seed,
    checked for every run pair that the error table holds (seed 0 is section 2 of scripts/analyze.py), and over the
    seeds; the pooled rows from the per-seed flow ratios with
    wano.statistics.pooled_seeds and the Holm adjustment over the three sigma1 bands; the cells as Table 1 prints
    them. The column of equal windows over the width-192 single network at seed 0 is also the one that Fig. 6d draws."""
    an, runs = table_runs
    t1, _ = an.section_table1(runs)
    t = pd.read_csv(SOURCE / "Table1.csv")
    flows = t[t.row_type == "flow"].set_index("flow")
    assert list(flows.index) == [short(k) for k in FLOWS]
    columns = {"equal_over_single": (an.EQUAL, an.SINGLE, "equal_over_single"),
               "split_chain_over_equal": (an.SPLIT, an.EQUAL, "split_over_equal"),
               "split_chain_over_single": (an.SPLIT, an.SINGLE, "split_over_single")}
    held = 0
    for col, (m, b, key) in columns.items():
        assert {KEYS[c]: v for c, v in flows[f"{col}_seed0"].items()} == pytest.approx(t1["all"][key]["per_flow"],
                                                                                      rel=1e-9), col
        for c, row in flows.iterrows():
            for seed, sc in zip(an.SEEDS[1:], SEED_COLS[1:]):
                rm, rb = runs.at(KEYS[c], m, seed, 1e-3), runs.at(KEYS[c], b, seed, 1e-3)
                if rm and rb:
                    v = math.exp(st.flow_log_ratio(rm["errors"], rb["errors"])["log"])
                    assert row[f"{col}_{sc}"] == pytest.approx(v, rel=1e-9), (c, col, sc)
                    held += 1
            assert row[col] == pytest.approx(gm(row[f"{col}_{sc}"] for sc in SEED_COLS), rel=1e-9), (c, col)
    assert held >= 8
    for sc in ("",) + tuple("_" + x for x in SEED_COLS):    # the third ratio is the product of the first two
        assert (flows["split_chain_over_single" + sc] / (flows["equal_over_single" + sc]
                                                          * flows["split_chain_over_equal" + sc])).to_numpy() == \
            pytest.approx(np.ones(29), rel=1e-9)
    label = {"Equal windows / single network": "equal_over_single", "Split chain / equal windows":
             "split_chain_over_equal", "Split chain / single network": "split_chain_over_single"}
    pooled = t[t.row_type == "band_pooled"]
    res = {col: {} for col in columns}
    for band in BAND.values():
        f = flows.loc[[short(k) for k in band_flows(runs, band)]]                  # the analysis order
        n = f.n_pairs.to_numpy(float)
        for col in columns:
            logr = np.log(f[[f"{col}_{sc}" for sc in SEED_COLS]].to_numpy(float))
            res[col][band] = st.pooled_seeds(logr, logr * n[:, None], np.repeat(n[:, None], 3, 1),
                                             seed=an.BAND_BOOT_SEED[band])
    for col in columns:
        an.add_holm(res[col])
    cells = {}
    for r in pooled.itertuples():
        x = res[label[r.comparison]][r.band]
        assert (r.pooled, r.ci_lo, r.ci_hi, r.wilcoxon_P_two_sided) == pytest.approx(
            (x["ratio"], *x["ci"], x["wilcoxon_p"]), rel=1e-8), r
        assert (r.n_flows, r.W, r.T, r.L) == (x["n"], *x["wtl"]), r
        if r.band == "all":                                 # Holm adjusts over the three sigma1 bands only
            assert math.isnan(r.wilcoxon_P_holm), r
        else:
            assert r.wilcoxon_P_holm == pytest.approx(x["wilcoxon_p_holm"], rel=1e-9), r
        cells[(r.band, r.comparison)] = (f"{r.pooled:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}], {int(r.W)}/{int(r.T)}/"
                                         f"{int(r.L)}", r.wilcoxon_P_two_sided, r.wilcoxon_P_holm)
    assert len(cells) == 12
    order = ("Equal windows / single network", "Split chain / equal windows", "Split chain / single network")
    assert {b: [cells[(b, c)][0] for c in order] for b in BAND.values()} == {
        "sigma1 < 0.8": ["1.03 [0.90, 1.22], 4/0/4", "1.12 [0.97, 1.27], 2/0/6", "1.16 [0.98, 1.42], 2/0/6"],
        "0.8 <= sigma1 < 1.2": ["1.24 [0.73, 3.26], 5/0/3", "0.63 [0.24, 1.03], 4/1/3", "0.78 [0.70, 0.91], 7/0/1"],
        "sigma1 >= 1.2": ["0.63 [0.42, 0.96], 10/0/3", "0.73 [0.53, 0.92], 9/1/3", "0.46 [0.35, 0.60], 13/0/0"],
        "all": ["0.87 [0.65, 1.23], 19/0/10", "0.79 [0.58, 0.98], 15/2/12", "0.68 [0.56, 0.83], 22/0/7"]}
    high = [cells[("sigma1 >= 1.2", c)] for c in order]
    assert [f"{c[1]:.2g}" for c in high] == ["0.021", "0.027", "0.00024"]
    assert [f"{c[2]:.2g}" for c in high] == ["0.064", "0.08", "0.00073"]               # Holm over the three bands
    d = pd.read_csv(SOURCE / "Fig6_d.csv")
    d = d[d.row_type == "flow"].set_index("flow")
    assert d.equal_over_single.to_dict() == pytest.approx(flows.equal_over_single_seed0.to_dict(), rel=1e-9)


def test_i5_and_i6_against_the_error_table(table_runs):
    """Fig7_c, I5 and I6 over [0, T]: the geometric-mean test errors of equal windows and of WANO's split chain and the
    ratio of the two, both chains at 2e-3 at the three seeds and both at 1e-3 at seed 0. Fig2_d: the two test errors of
    I6 at 1e-3 and seed 0 that head Fig. 2d, 28.29% for equal windows and 5.48% for WANO."""
    an, runs = table_runs
    flows = {short(k): k for k in an.MATCHED_FLOWS}
    assert sorted(flows) == ["I5", "I6"]
    label = {"equal windows": an.EQUAL, "WANO": an.SPLIT}
    c = pd.read_csv(SOURCE / "Fig7_c.csv")
    rows = c[c.layer.str.contains("over_0_T")]
    assert len(rows) == 24
    for r in rows.itertuples():
        lr, seed = (1e-3 if r.layer.startswith("both_lr_1e-3") else 2e-3), an.SEEDS[int(r.seed_index)]
        assert float(r.lr) == lr, r
        if "ratio_over_0_T" in r.layer:
            v, _ = flow_ratio(runs, flows[r.flow], an.EQUAL, an.SPLIT, seed, lr, lr)
        else:
            assert "relative_error_over_0_T" in r.layer, r
            err = runs.at(flows[r.flow], label[r.scheme], seed, lr)["errors"]
            assert len(err) == 15, r
            v = gm(err.values())
        assert r.value == pytest.approx(v, rel=1e-9), r
    i6 = rows[(rows.flow == "I6") & (rows.layer == "both_lr_1e-3_relative_error_over_0_T")].set_index("scheme").value
    assert (f"{100 * i6['equal windows']:.2f}", f"{100 * i6['WANO']:.2f}") == ("28.29", "5.48")
    d = pd.read_csv(SOURCE / "Fig2_d.csv.gz", low_memory=False)
    run = d[d.element == "run"].set_index("source")
    assert sorted(run.index) == ["equal_windows", "wano"]
    assert {(int(r.n_windows), int(r.steps), float(r.learning_rate), int(r.seed)) for r in run.itertuples()} == \
        {(12, 36_000, 1e-3, 0)}
    head = d[d.element == "test_error"].set_index("source").value        # stored with six significant digits
    assert head.to_dict() == pytest.approx({"equal_windows": i6["equal windows"], "wano": i6["WANO"]}, rel=5e-6)
    assert (f"{100 * head['equal_windows']:.2f}", f"{100 * head['wano']:.2f}") == ("28.29", "5.48")


def test_fig8d_against_the_error_table(table_runs):
    """Fig8_d: WANO's split chain over the single network at equal GPU time in the 15 DNS flows (by increasing sigma1),
    per seed and as the geometric mean over the three seeds, per field group (velocity, p, th; DNS15 has no pressure)
    and over all field groups. The rows pooled over the DNS flows of each sigma1 band (all field groups,
    pair-weighted, the flows in the order of DNS_FLOWS) give each seed and the three seeds, with the two-level
    bootstrap interval of wano.statistics.pooled_seeds (10,000 draws, the band's seed: 10, 9 and 8)."""
    an, runs = table_runs
    dns = {short(k): k for k in DNS_FLOWS}
    band = {c: "<0.8" if runs.sigma1[k] < 0.8 else "0.8-1.2" if runs.sigma1[k] < 1.2 else ">=1.2"
            for c, k in dns.items()}
    d = pd.read_csv(SOURCE / "Fig8_d.csv")
    assert len(d) == 248
    assert list(d.flow.unique()) == sorted(dns, key=lambda c: runs.sigma1[dns[c]]) + ["pooled"]
    groups = {c: ("velocity", "th", "all field groups") if c == "DNS15" else ("velocity", "p", "th", "all field groups")
              for c in dns}
    assert {c: tuple(sorted(set(d[d.flow == c].group))) for c in dns} == {c: tuple(sorted(g)) for c, g in groups.items()}
    one = {(c, g, s): flow_ratio(runs, k, an.SPLIT, an.SINGLE12, s, field=None if g == "all field groups" else g)
           for c, k in dns.items() for g in groups[c] for s in an.SEEDS}
    pooled = {}
    for b in ("<0.8", "0.8-1.2", ">=1.2"):
        flows = [k for k in DNS_FLOWS if band[short(k)] == b]
        names, logr, logr_sum, pairs = an.seed_matrix(runs, flows, an.SPLIT, an.SINGLE12)
        assert names == flows, b
        pooled[b] = (st.pooled_seeds(logr, logr_sum, pairs, seed=an.BAND_BOOT_SEED[BAND[b]]), int(pairs.sum()),
                     [short(k) for k in flows])
    assert [an.BAND_BOOT_SEED[BAND[b]] for b in pooled] == [10, 9, 8]
    for r in d.itertuples():
        seed = None if math.isnan(r.seed_index) else an.SEEDS[int(r.seed_index)]
        if r.flow in dns:
            assert r.band == band[r.flow] and r.sigma1 == pytest.approx(runs.sigma1[dns[r.flow]], rel=1e-12), r
            if r.statistic == "one seed":
                v, n = one[(r.flow, r.group, seed)]
            else:
                assert r.statistic == "three-seed geometric mean", r
                fr = [one[(r.flow, r.group, s)] for s in an.SEEDS]
                v, n = gm(x for x, _ in fr), sum(m for _, m in fr)
        else:
            assert r.group == "all field groups", r
            p, n_all, flows = pooled[r.band]
            assert r.n_flows == len(flows), r
            if r.statistic == "one seed":
                fr = [one[(c, r.group, seed)] for c in flows]
                n = sum(m for _, m in fr)
                v = math.exp(sum(m * math.log(x) for x, m in fr) / n)
                assert v == pytest.approx(p["per_seed"][an.SEEDS.index(seed)], rel=1e-12), r
            else:
                assert r.statistic == "three-seed pooled ratio", r
                v, n = p["ratio"], n_all
                assert (r.ci_low, r.ci_high) == pytest.approx(tuple(p["ci"]), rel=1e-9), r
        assert r.r_split_over_single == pytest.approx(v, rel=1e-9) and r.n_test_pairs == n, r
    three = d[(d.statistic == "three-seed geometric mean") & (d.group == "all field groups")].set_index("flow")
    assert [f"{x:.2f}" for x in three.r_split_over_single] == [
        "1.28", "1.58", "1.08", "1.68", "1.10", "1.26", "0.85", "0.71", "1.73", "0.66", "1.25", "0.86", "0.91", "0.72",
        "0.66"]
    assert [f"{p['ratio']:.2f} [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}]" for p, _, _ in pooled.values()] == \
        ["1.31 [1.15, 1.52]", "0.97 [0.71, 1.36]", "0.79 [0.68, 0.90]"]
    assert [tuple(p["wtl"]) for p, _, _ in pooled.values()] == [(0, 0, 6), (3, 0, 2), (4, 0, 0)]


def test_suppfig3_against_the_error_table(table_runs):
    """SuppFig3_a to c: per benchmark flow and field, the seed-0 test error of the single network at equal GPU time
    and of WANO's split chain at their picked learning rates, as the geometric mean over the three interpolation Re
    and over the two extrapolation Re. A flow without a pressure field has empty pressure rows."""
    an, runs = table_runs
    for panel, field in zip("abc", FIELD):
        t = pd.read_csv(SOURCE / f"SuppFig3_{panel}.csv")
        assert len(t) == 29 * 4 and set(t.field) == {field}
        for r in t.itertuples():
            k = KEYS[r.flow]
            assert (r.run_label, r.seed) == ({"WANO split chain": an.SPLIT, "single network": an.SINGLE12}[r.method], 0)
            assert r.lr == runs.pick(k, r.run_label), r
            err = subset(runs.at(k, r.run_label, 0, r.lr)["errors"], field=FIELD[field], kind=KIND[r.re_kind])
            assert bool(r.has_field) == bool(err), r
            if err:
                assert (r.n_re, r.error) == (len(err), pytest.approx(gm(err.values()), rel=1e-9)), r
            else:
                assert math.isnan(r.error), r
        assert sorted(t[t.has_field == 0].flow.unique()) == (["I2", "O4", "P4", "S1", "S6"] if field == "pressure"
                                                             else [])
