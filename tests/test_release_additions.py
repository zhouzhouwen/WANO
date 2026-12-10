"""The exact permutation P of the paper's rank statistics, the runs of Table 1 and Supplementary Tables 3a-3c at three
seeds and of the fixed 30,000-step check in the error table, and the sensor-robustness study (Supplementary Table 9).

- wano.statistics: the least completion of the exact Spearman count against its scalar definition, the tail counts
  against all permutations and against the integer count at n = 29, K = 390 (P = 1.5e-10), spearman_p with and
  without ties, the Monte-Carlo P (deterministic in its streams, close to the exact P), the within-family P and the
  leave-one-out P against enumerations, and the paper's values from data/paper_errors.csv (1.3e-5, 9,360/51,895,935).
- scripts/paper/spearman_p.py --quick (the exact values that take seconds); with WANO_SLOW_TESTS=1 also the full run
  (Fig. 6c and 6d and the fixed-budget check, about 7 minutes with 4 processes).
- scripts/paper/supp_table3.py: Supplementary Tables 3a to 3c with the rows and values of the Supplementary
  Information.
- scripts/paper/sensor_robustness.py: Supplementary Table 9 from the shipped draws, and four flows recomputed from the
  closed forms (the first draws of every test), equal to the shipped draws bit for bit.
"""
from __future__ import annotations

import csv
import itertools
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO
from wano import statistics as st
from wano.keys import DNS_FLOWS, FLOWS
from wano.runs import read_error_table

PAPER = REPO / "scripts" / "paper"
DRAWS = REPO / "data" / "sensor_robustness_draws.csv.gz"


def run(args, **kw):
    return subprocess.run([sys.executable, "-B", *map(str, args)], capture_output=True, text=True, **kw)


def lines_of(text):
    """The output's lines with runs of white space as one space."""
    return [" ".join(ln.split()) for ln in text.splitlines()]


# ------------------------------------------------ exact and Monte-Carlo P ------------------------------------------------
def test_least_completion_tables():
    rng = np.random.default_rng(3)
    A, B = rng.integers(0, 1 << 29, 3000), rng.integers(0, 1 << 29, 3000)
    assert st._min_completion_rows(A, B).tolist() == [st._min_completion(int(a), int(b)) for a, b in zip(A, B)]


def test_spearman_tail_counts():
    n = 8
    counts = np.zeros(n * (n * n - 1) // 3 + 1)
    for perm in itertools.permutations(range(n)):
        counts[sum((i - j) ** 2 for i, j in enumerate(perm))] += 1
    for k in range(0, counts.size, 7):
        assert np.array_equal(st.spearman_tail_counts(n, k), counts[:k + 1]), k
    tail = st.spearman_tail_counts(29, 390).sum()                     # the rho of Fig. 4a: D = 7730, K = 390
    assert tail == pytest.approx(647094886279359820000, rel=1e-13)
    assert f"{2 * tail / math.factorial(29):.2e}" == "1.46e-10"


def test_spearman_p():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=9), rng.normal(size=9)
    r = st.spearman_p(x, y)
    D = int(((np.argsort(np.argsort(x)) - np.argsort(np.argsort(y))) ** 2).sum())
    cnt = np.zeros(9 * 80 // 3 + 1)
    for perm in itertools.permutations(range(9)):
        cnt[sum((i - j) ** 2 for i, j in enumerate(perm))] += 1
    tot = math.factorial(9)
    assert r["method"] == "exact" and r["D"] == D
    assert r["p_two"] == pytest.approx(min(1.0, 2 * cnt[:min(D, 240 - D) + 1].sum() / tot), rel=1e-12)
    assert r["p_less"] == pytest.approx(cnt[D:].sum() / tot, rel=1e-12)       # P(rho' <= rho) = P(D' >= D)
    ties = st.spearman_p([1, 2, 2, 3, 4, 5, 6, 7], [3, 1, 2, 5, 4, 7, 6, 8], nperm=2000)
    assert ties["method"] == "2000 random permutations" and 0 < ties["p_two"] <= 1


def test_spearman_mc_p():
    n, K = 10, 30
    exact = 2 * st.spearman_tail_counts(n, K).sum() / math.factorial(n)
    a = st.spearman_mc_p(n, K, nperm=400_000, entropy=5, streams=4, chunk=30_000)
    b = st.spearman_mc_p(n, K, nperm=400_000, entropy=5, streams=4, chunk=30_000, procs=2)
    assert a["hits"] == b["hits"] and a["nperm"] == 400_000
    assert abs(a["p_two"] - exact) < 5 * a["se"]


def test_within_family_exact_p():
    rng = np.random.default_rng(1)
    groups = ["a"] * 3 + ["b"] * 4 + ["c"] * 3
    x, y = rng.normal(size=10), rng.normal(size=10)
    r = st.within_family_exact_p(x, y, groups)
    rx, ry, rho = st.within_family_rho(x, y, groups)
    assert r["rho"] == pytest.approx(rho) and r["permutations"] == 6 * 24 * 6
    hits = 0
    g = np.array(groups)
    blocks = [np.flatnonzero(g == f) for f in ("a", "b", "c")]
    for pa in itertools.permutations(blocks[0]):
        for pb in itertools.permutations(blocks[1]):
            for pc in itertools.permutations(blocks[2]):
                idx = np.concatenate([pa, pb, pc])
                hits += abs(float(rx[idx] @ ry[np.concatenate(blocks)])) >= abs(float(rx @ ry)) - 1e-9
    assert r["hits"] == hits


def test_loo_exact_p_against_enumeration():
    rng = np.random.default_rng(2)
    for n, n_loss in ((6, 2), (9, 4), (12, 5), (13, 6)):
        x = np.sort(rng.normal(size=n))
        dist = np.zeros(n + 1, int)
        for losses in itertools.combinations(range(n), n_loss):
            win = np.ones(n, bool); win[list(losses)] = False
            dist[int(round(st.loo_accuracy(x, win) * n))] += 1
        assert np.array_equal(st.loo_correct_distribution(x, n - n_loss), dist), (n, n_loss)
        win = rng.permutation(np.arange(n) >= n_loss)
        r = st.loo_exact_p(x, win)
        assert r["hits"] == dist[r["observed_correct"]:].sum() and r["arrangements"] == math.comb(n, n_loss)


@pytest.fixture(scope="module")
def analysis():
    """scripts/analyze.py as a module and its Runs on data/paper_errors.csv."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wano_analyze_rel", REPO / "scripts" / "analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    return an, an.Runs(read_error_table(REPO / "data" / "paper_errors.csv"))


@pytest.fixture(scope="module")
def three_seed(analysis):
    """sigma1 and the three-seed log r of the 29 flows (split chain / single network at equal GPU time)."""
    an, runs = analysis
    names, logr, _, _ = an.seed_matrix(runs, FLOWS, an.SPLIT, an.SINGLE12)
    assert names == list(FLOWS)
    return np.array([runs.sigma1[c] for c in FLOWS]), logr.mean(1)


def test_paper_values_within_family_and_leave_one_out(three_seed):
    s1, lbar = three_seed
    wf = st.within_family_exact_p(s1, lbar, [c[0] for c in FLOWS])
    assert (wf["hits"], wf["permutations"]) == (496530172, 37623398400000) and f"{wf['rho']:.2f}" == "-0.80"
    assert f"{wf['p_two']:.1e}" == "1.3e-05"
    o = st.outcome(lbar)
    loo = st.loo_exact_p(np.log(s1), o == 1)
    assert (loo["observed_correct"], loo["hits"], loo["arrangements"]) == (25, 9360, 51895935)
    assert f"{loo['p']:.1e}" == "1.8e-04" and sum(loo["distribution"]) == 51895935


def test_spearman_p_script_quick():
    res = run([PAPER / "spearman_p.py", "--quick"])
    assert res.returncode == 0, res.stderr[-3000:]
    out = res.stdout
    for text in ("sigma1 with the three-seed log r (29 flows, Fig. 4a): rho = -0.904, two-sided P = 1.464e-10 "
                 "(printed 1.5 × 10^-10; exact, K = 390)",
                 "exact P = 9,360/51,895,935 = 0.0001804 (printed 1.8 × 10^-4",
                 "within-family rho = -0.795, exact P = 496,530,172/37,623,398,400,000 = 1.32e-05 (printed 1.3 × 10^-5",
                 "Fig. 6c, sigma1 with F: rho = 0.887, two-sided P = 9.543e-10 (printed 9.5 × 10^-10; exact, K = 460)"):
        assert text in out, text


@pytest.mark.skipif(not os.environ.get("WANO_SLOW_TESTS"), reason="about 10 minutes; set WANO_SLOW_TESTS=1")
def test_spearman_p_script_full():
    res = run([PAPER / "spearman_p.py", "--procs", "4"])
    assert res.returncode == 0, res.stderr[-3000:]
    out = res.stdout
    for text in ("(printed 7.9 × 10^-8; exact, K = 682)", "649,045 of 1,000,000,000 random pairings",
                 "270,999,077 of 1,000,000,000 random pairings", "255,986 of 1,000,000,000 random pairings",
                 "(printed 6.5 × 10^-4", "(printed 0.27", "(printed 2.6 × 10^-4",
                 "fixed 30,000-step budget, sigma1 with log r (seed 0): rho = -0.834, two-sided P = 6.699e-08 "
                 "(printed 6.7 × 10^-8; exact, K = 672)"):
        assert text in out, text


# ------------------------------------------------ the runs of the error table ------------------------------------------------
def test_added_runs(analysis):
    """The 1039 runs: in every benchmark flow at the seeds 1000003 and 2000003 the split chain and the single network
    at 1e-3 (Table 1) and the single network at the same steps at its seed-0 learning rate (WANO as deployed where
    sigma1 < 0.8, Supplementary Note 4 elsewhere); the 52 runs of the fixed-budget check (seed 0, 1e-3), 26 split
    chains at other steps per window and 26 single networks; and the 275 runs of the 15 DNS flows, in DNS4-DNS15 also
    the single network at the same steps at three seeds."""
    an, runs = analysis
    metas = [j["meta"] for j in read_error_table(REPO / "data" / "paper_errors.csv")]
    assert len(metas) == 1039 == runs.n
    dns = [m for m in metas if m["flow"] in DNS_FLOWS]
    assert len(dns) == 275 and sum(m["flow"] in DNS_FLOWS[3:] for m in dns) == 227
    for c in DNS_FLOWS[3:]:
        for s in (0, 1000003, 2000003):
            for label in (an.SPLIT, an.SINGLE12, an.SINGLE, an.EQUAL):
                lr = 1e-3 if label == an.EQUAL else runs.pick(c, label)
                assert runs.at(c, label, s, lr) is not None, (c, label, s, lr)
    budget = [m for m in metas if "_ws" in m["label"] or (m["label"].startswith("single_x")
                                                         and m["label"] not in ("single_x1.2", "single_x1.2_nocap"))]
    assert len(budget) == 52 and {(m["lr"], m["seed"]) for m in budget} == {(1e-3, 0)}
    assert sum("_ws" in m["label"] for m in budget) == 26 and {m["flow"] for m in budget} == \
        set(FLOWS) - {"S4_kelvin_liftup_jerks_3d", "I5_pulsed_lattice_switching_2d", "P3_internal_gravity_wave"}
    for c in FLOWS:
        for s in (1000003, 2000003):
            for label, lr in ((an.SPLIT, 1e-3), (an.SINGLE, 1e-3), (an.SINGLE, runs.pick(c, an.SINGLE))):
                assert runs.at(c, label, s, lr) is not None, (c, label, s, lr)
    later = [m for m in metas if m["seed"] != 0 and m["flow"] in FLOWS]
    assert sum(m["label"] == an.SINGLE for m in later) == 96 and sum(m["label"] == an.SPLIT for m in later) == 108
    with open(REPO / "scripts" / "paper_runs.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1039 and sum(r["pick"] == "1" for r in rows) == 688


# ------------------------------------------------ Supplementary Tables 3a to 3c ------------------------------------------------
TABLE3A = """sigma1 < 0.8 All 8 110 1.67 1.50 1.11 [1.04, 1.17] 1/0/7 0.016
Velocity 8 40 1.87 1.69 1.11 [1.04, 1.17] 1/1/6 0.023
Pressure 6 30 1.08 0.97 1.11 [1.01, 1.21] 1/1/4 0.094
Temperature 8 40 2.08 1.86 1.11 [1.04, 1.19] 1/1/6 0.023
Interpolation Re 8 66 1.13 1.00 1.13 [1.04, 1.20] 1/0/7 0.016
Extrapolation Re 8 44 3.03 2.78 1.09 [1.04, 1.14] 0/1/7 0.016
0.8 <= sigma1 < 1.2 All 8 115 11.27 11.90 0.95 [0.80, 1.14] 4/0/4 0.55
Velocity 8 40 10.32 8.87 1.16 [0.98, 1.41] 4/0/4 0.31
Pressure 7 35 15.01 18.34 0.82 [0.67, 1.01] 5/0/2 0.078
Temperature 8 40 9.58 10.93 0.88 [0.70, 1.10] 5/0/3 0.38
Interpolation Re 8 69 8.50 8.44 1.01 [0.81, 1.27] 4/0/4 0.95
Extrapolation Re 8 46 17.21 19.92 0.86 [0.74, 1.04] 6/0/2 0.20
sigma1 >= 1.2 All 13 185 3.28 7.34 0.45 [0.32, 0.61] 13/0/0 2 × 10^-4
Velocity 13 65 1.80 3.82 0.47 [0.32, 0.68] 11/0/2 0.001
Pressure 11 55 3.89 10.08 0.39 [0.28, 0.54] 11/0/0 0.001
Temperature 13 65 5.17 10.77 0.48 [0.35, 0.65] 13/0/0 2 × 10^-4
Interpolation Re 13 111 2.01 4.60 0.44 [0.30, 0.62] 12/1/0 5 × 10^-4
Extrapolation Re 13 74 6.85 14.75 0.46 [0.35, 0.61] 13/0/0 2 × 10^-4
all All 29 410 3.87 5.49 0.70 [0.56, 0.86] 18/0/11 0.011
Velocity 29 145 2.95 3.85 0.77 [0.59, 0.96] 16/1/12 0.22
Pressure 24 120 4.18 6.68 0.63 [0.49, 0.80] 17/1/6 0.001
Temperature 29 145 4.77 6.67 0.72 [0.58, 0.87] 19/1/9 0.011
Interpolation Re 29 246 2.58 3.62 0.71 [0.56, 0.89] 17/1/11 0.029
Extrapolation Re 29 164 7.13 10.26 0.69 [0.56, 0.83] 19/1/9 7 × 10^-4"""
TABLE3B = """P1 0.46 1.61 0.371 1.31 2.64 1.37 1.72
P2 0.52 3.04 0.858 2.86 4.55 3.10 3.28
P3 1.04 0.535 0.384 0.624 0.752 0.461 0.871
P4 1.12 6.04 5.88 7.99 7.30
P5 1.83 3.88 4.82 8.78 4.29 3.85 8.48
I1 0.32 3.35 1.13 1.72 3.87 5.09 1.25
I2 0.55 3.74 2.41 6.13 3.18
I3 0.79 1.90 0.686 1.33 1.96 2.49 0.769
I4 0.93 72.4 62.6 76.3 70.5 45.9 57.1
I5 1.03 76.5 65.3 83.2 67.7 48.3 51.3
I6 1.22 4.96 6.80 11.8 2.96 3.26 7.71
I7 1.60 6.13 9.69 13.8 5.29 5.45 8.48
T1 1.72 13.3 56.9 172 11.0 24.6 135
T2 3.43 55.2 59.8 82.1 14.9 14.3 16.3
T3 3.70 3.56 7.12 2.47 2.97 2.13 1.82
T4 3.98 5.67 29.7 15.2 1.46 4.94 3.24
T5 4.06 6.13 29.1 13.6 1.29 5.34 2.85
T6 4.61 6.04 11.0 25.2 1.70 2.65 8.47
S1 0.11 12.2 40.8 57.5 97.4
S2 0.19 0.338 4.04 0.323 0.507 4.79 0.496
S3 0.55 0.138 0.821 0.539 0.158 0.987 0.562
S4 0.96 8.07 28.0 10.6 14.9 35.7 9.76
S5 1.15 3.37 9.39 3.37 4.88 6.62 3.99
S6 1.91 0.102 5.95 0.0116 1.71
O1 1.16 1.50 14.2 1.53 1.36 7.82 1.15
O2 1.18 52.3 119 161 45.2 91.1 85.4
O3 1.39 7.84 5.77 75.9 8.23 4.99 68.6
O4 1.80 0.621 0.634 0.295 0.303
O5 2.22 1.14 0.260 0.354 0.717 0.173 0.306
Benchmark, sigma1 < 0.8 (8) 1.69 0.967 1.86 2.67 2.52 2.16
Benchmark, 0.8 <= sigma1 < 1.2 (8) 8.87 18.3 10.9 10.3 15.0 9.58
Benchmark, sigma1 >= 1.2 (13) 3.82 10.1 10.8 1.80 3.89 5.17
All benchmark flows (29) 3.85 6.68 6.67 3.25 5.17 4.82
DNS4 0.17 0.138 73.9 20.5 0.382 56.7 20.5
DNS5 0.51 0.872 33.2 2.80 1.66 29.9 6.51
DNS6 0.56 1.75 86.6 16.4 2.71 47.5 24.2
DNS7 0.56 0.985 35.6 5.80 1.88 56.5 9.03
DNS8 0.62 4.45 49.9 21.4 5.82 35.4 30.6
DNS9 0.62 2.15 78.7 14.9 3.46 82.7 17.4
DNS10 0.90 1.30 1.12 1.42 1.04 0.991 1.25
DNS1 0.92 17.0 6.75 14.2 12.5 4.50 10.2
DNS11 0.95 0.0847 4.39 1.73 0.150 10.3 2.14
DNS12 0.99 4.04 1.19 3.20 2.49 0.902 2.00
DNS13 1.01 0.0430 17.4 4.95 0.0694 25.1 4.11
DNS2 1.47 11.2 13.2 27.6 9.57 10.0 27.1
DNS14 1.50 0.692 1.01 0.984 0.520 1.71 0.582
DNS15 1.52 0.00171 0.141 0.000621 0.204
DNS3 1.72 19.0 34.7 75.3 13.4 18.4 58.6
DNS, sigma1 < 0.8 (6) 1.12 55.7 11.0 2.01 48.7 15.8
DNS, 0.8 <= sigma1 < 1.2 (5) 0.799 3.69 3.54 0.806 4.01 2.95
DNS, sigma1 >= 1.2 (4) 0.710 7.73 4.12 0.451 6.80 3.70
All DNS flows (15) 0.886 13.8 5.79 0.994 13.1 6.13"""
TABLE3C = """S1 0.11 2 13.2 45.1 13.0 48.3
S2 0.19 2 0.402 4.58 0.384 0.402 4.50 0.385
I1 0.32 2 3.36 1.44 1.73 2.92 1.21 1.59
P1 0.46 2 1.98 0.451 1.69 1.82 0.469 1.75
P2 0.52 2 3.54 0.983 3.32 3.55 0.884 3.33
I2 0.55 2 4.06 2.65 4.06 2.71
S3 0.55 4 0.161 0.829 0.630 0.164 0.812 0.610
I3 0.79 4 1.83 0.641 1.25 1.59 0.501 1.05
Benchmark, sigma1 < 0.8 (8) 1.87 1.08 2.08 1.79 0.986 2.04
All benchmark flows (29) 2.95 4.18 4.77 2.84 3.98 4.67
DNS4 0.17 2 0.132 79.1 22.2 0.114 88.6 19.9
DNS5 0.51 2 0.934 34.8 2.83 0.915 33.3 2.53
DNS6 0.56 2 1.79 70.2 17.1 1.76 65.8 15.3
DNS7 0.56 2 1.08 40.5 6.39 1.13 37.5 6.30
DNS8 0.62 1 5.10 47.4 24.9 5.28 46.9 25.3
DNS9 0.62 2 2.28 86.1 15.7 2.40 85.9 14.0
DNS, sigma1 < 0.8 (6) 1.18 56.3 11.8 1.17 55.5 11.0
All DNS flows (15) 0.805 13.9 5.46 0.790 13.7 5.27"""


def test_supp_table3():
    res = run([PAPER / "supp_table3.py"])
    assert res.returncode == 0, res.stderr[-3000:]
    lines = lines_of(res.stdout)
    for block in (TABLE3A, TABLE3B, TABLE3C):
        for line in block.splitlines():
            assert line in lines, line
    assert ("Supplementary Note 3 | over the 410 test pairs of the 29 flows and the three seeds the error fell from "
            "5.49% to 3.87%, pooled ratio 0.70 [0.56, 0.86], 18/0/11, P = 0.011") in lines


# ------------------------------------------------ Supplementary Table 9 ------------------------------------------------
TABLE9 = """None (the plan) 1 -0.904
Savitzky-Golay derivative, no noise 29 1 -0.904 100.0 100.0 100.0 100.0 0.00 / 0.44 None
Noise 1% 29 100 -0.904 [-0.904, -0.904] 100.0 100.0 100.0 100.0 0.00 / 0.58 None
Noise 5% 29 100 -0.898 [-0.898, -0.890] 96.7 96.7 90.7 100.0 0.10 / 1.47 I3 0.97
Noise 10% 29 100 -0.895 [-0.901, -0.890] 96.5 95.3 68.3 94.0 0.12 / 1.58 I3 1.00, I6 0.35, S3 0.02
16 random sensors 29 200 -0.868 [-0.913, -0.783] 97.4 89.9 67.3 84.7 0.00 / 0.60 O1 0.55, I7 0.41, O3 0.41, I6 0.35
8 random sensors 29 200 -0.829 [-0.890, -0.735] 93.4 84.6 57.9 76.8 0.04 / 0.68 O1 0.66, I7 0.66, O3 0.58, P5 0.46
32 of 64 sensors 9 200 -0.902 [-0.925, -0.867] 99.9 94.3 71.8 90.4 0.00 / 0.08 I6 0.27, I7 0.15, P5 0.09
16 clustered sensors 29 200 -0.881 [-0.917, -0.823] 96.3 89.9 66.5 86.2 0.00 / 0.35 I2 0.56, O1 0.41, O3 0.41, I7 0.41
8 clustered sensors 29 200 -0.818 [-0.885, -0.728] 91.0 83.5 57.7 75.7 0.04 / 0.50 I2 0.73, I7 0.72, O3 0.58, O1 0.58
16 sensors nearest a wall 8 1 -0.895 87.5 87.5 37.5 75.0 0.08 / 0.08 P2 1.00
8 sensors nearest a wall 8 1 -0.890 75.0 75.0 25.0 37.5 0.08 / 0.17 I3 1.00, P2 1.00
16 sensors nearest a wall, with S1 and S6 10 1 -0.878 90.0 90.0 40.0 70.0 0.08 / 0.08 P2 1.00
8 sensors nearest a wall, with S1 and S6 10 1 -0.871 80.0 80.0 30.0 40.0 0.08 / 0.17 I3 1.00, P2 1.00"""


def test_sensor_robustness_table_from_the_draws():
    res = run([PAPER / "sensor_robustness.py", "--draws", DRAWS])
    assert res.returncode == 0, res.stderr[-3000:]
    lines = lines_of(res.stdout)
    rows = lines[lines.index("Supplementary Table 9 | The plan under sensor noise, fewer sensors, and other sensor "
                             "placements") + 2:]
    assert rows[:14] == TABLE9.splitlines()


def test_sensor_robustness_draws_recomputed(tmp_path):
    """Four flows, two of them bounded by walls, recomputed from the closed forms: the first three draws of every test
    equal the shipped draws."""
    out = tmp_path / "draws.csv"
    res = run([PAPER / "sensor_robustness.py", "--flows", "O2", "T5", "O4", "O5", "--max-draws", "3", "--procs", "2",
               "--cache", tmp_path / "cache", "--write-draws", out])
    assert res.returncode == 0, res.stderr[-3000:]
    assert "plans from the records equal data/paper_plans.json in all 4 flows" in res.stdout
    sys.path.insert(0, str(PAPER))
    import sensor_robustness as sr
    mine = sr.read_draws(out)
    shipped = {(t, f, d): row for row in sr.read_draws(DRAWS) for t, f, d in [row[:3]]}
    assert len(mine) == 92 and all(shipped[r[:3]] == r for r in mine)
    assert len(shipped) == 29 + 3 * 100 * 29 + 2 * 200 * 29 + 200 * 9 + 2 * 200 * 29 + 2 * 10


def test_window_steps_runs_in_the_analysis(tmp_path):
    """A run file that differs from the paper's settings only in its steps per window (train.py --window-steps) enters
    the analysis and the exported error table under the label <label>_ws<steps>; a run with other training settings
    (_cfg) stays out."""
    import json
    results = tmp_path / "results"
    per_re = {str(i): dict(Re=float(i), split="train" if i % 2 else ("extrap" if i in (0, 8) else "interp"),
                           metrics={f: dict(mean_rel=0.1) for f in ("velocity", "p", "th")}) for i in range(9)}
    flow = "T1_lamb_oseen_shuttle"
    for name, extra in (("wano_noguard_lr1e-3_seed0", dict(paper_settings=True)),
                        ("wano_noguard_lr1e-3_seed0_ws1765", dict(paper_settings=False, window_steps=1765)),
                        ("wano_noguard_lr1e-3_seed0_ws50_cfgabcdef12", dict(paper_settings=False, window_steps=50))):
        meta = dict(flow=flow, label="wano_noguard", name=name, lr=1e-3, seed=0, plan=dict(sigma1=1.72), **extra)
        p = results / flow / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(meta=meta, eval=dict(per_re=per_re))))
    res = run([REPO / "scripts" / "analyze.py", "--results", results, "--export-errors", tmp_path / "e.csv", "--out",
               tmp_path / "n.json"])
    assert res.returncode == 0, res.stderr[-3000:]
    assert "1 run with other settings left out" in res.stdout
    labels = {j["meta"]["label"] for j in read_error_table(tmp_path / "e.csv")}
    assert labels == {"wano_noguard", "wano_noguard_ws1765"}
