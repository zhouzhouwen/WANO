"""The permutation P values of the paper's rank statistics, computed as the paper computes them.

    python scripts/paper/spearman_p.py                 # everything, about 10 minutes with 4 processes
    python scripts/paper/spearman_p.py --quick         # the exact values that take seconds (no 10^9 pairings)

Under the null hypothesis every pairing of the ranks is equally likely. For a Spearman rho without ties, D is the sum of
squared rank differences, K = min(D, n (n^2 - 1) / 3 - D) and the two-sided P = 2 N_K / n!, with N_K the number of the
n! pairings with D <= K:
- exact, by dynamic programming over the rank positions (wano.statistics.spearman_tail_counts), for the correlations
  with |rho| >= 0.77 at n = 29 (K <= 914);
- from 10^9 random pairings where that count is out of reach, the three correlations of Fig. 6d
  (wano.statistics.spearman_mc_p, 4 streams of numpy's default generator with the seed entropies of the paper,
  250,000 pairings at a time; the hits do not depend on --procs).
The within-family rho takes its exact P from all permutations of sigma1 within the five families
(wano.statistics.within_family_exact_p), and the leave-one-out sign test its exact P from all arrangements of the
win and loss labels (wano.statistics.loo_exact_p).

Data: the three-seed log r (split chain / single network at equal GPU time) of data/paper_errors.csv through
scripts/analyze.py, the seed-0 ratios of the fixed 30,000-step check (analyze.py, section 9), and the flow rows of the
source data of Fig. 6c (F, r_seed0) and Fig. 6d (the three error ratios); each computed P of Fig. 6 is checked against
the P its source data store. With --quick the two correlations with 600 < K <= 914 (log F with log r, Fig. 6c, and the
fixed-budget rho, about a minute each) and the 10^9 pairings are left out.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from wano import statistics as st  # noqa: E402
from wano.keys import FLOWS, short  # noqa: E402
from wano.runs import read_error_table  # noqa: E402

sys.path.insert(0, str(HERE))
from wano_style import source  # noqa: E402

# the 10^9 random pairings of the three correlations of Fig. 6d: series of Fig6_d -> seed entropy
MC_ENTROPY = {"sigma1 with log(equal windows / single network)": 2026120709,
              "sigma1 with log(equal windows / width 512)": 2026120710,
              "sigma1 with log(width 512 / single network)": 2026120711}
MC_PAIRINGS, MC_STREAMS, MC_CHUNK = 10 ** 9, 4, 250_000
QUICK_K = 600                       # --quick leaves out the exact counts above this K


def fmt_p2(p) -> str:
    """P with two significant digits, times a power of ten below 0.001 (as the paper prints the P of a correlation)."""
    if p >= 0.001:
        return f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10^{int(e)}"


def analysis():
    spec = importlib.util.spec_from_file_location("wano_analyze", REPO / "scripts" / "analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    return an, an.Runs(read_error_table(REPO / "data" / "paper_errors.csv"))


def ranks_D(x, y):
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    D = int(((rankdata(x) - rankdata(y)) ** 2).sum())
    return n, D, min(D, n * (n * n - 1) // 3 - D), 1 - 6 * D / (n * (n * n - 1))


def exact(x, y):
    """rho and its exact two-sided P (wano.statistics.spearman_exact_p)."""
    r = st.spearman_exact_p(x, y)
    return r["rho"], r["p_two"], f"exact, K = {r['K']}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="leave out K > 600 and the 10^9 random pairings")
    ap.add_argument("--procs", type=int, default=4, help="processes for the random pairings (default 4)")
    a = ap.parse_args(argv)
    t0 = time.time()
    an, runs = analysis()
    out = {}

    def show(key, text, rho, p, how, n=29):
        out[key] = dict(rho=rho, p=p, method=how, n=n)
        print(f"{text}: rho = {rho:.3f}, two-sided P = {p:.4g} (printed {fmt_p2(p)}; {how})", flush=True)

    # sigma1 and the three-seed log r: main text, Fig. 4a, Supplementary Note 6
    names, logr, _, _ = an.seed_matrix(runs, FLOWS, an.SPLIT, an.SINGLE12)
    assert names == list(FLOWS), "three seeds missing"
    s1 = np.array([runs.sigma1[c] for c in names])
    lbar = logr.mean(1)
    show("sigma1_three_seed", "sigma1 with the three-seed log r (29 flows, Fig. 4a)", *exact(s1, lbar))
    o = st.outcome(lbar)
    keep = o != 0
    loo = st.loo_exact_p(np.log(s1[keep]), o[keep] == 1)
    out["leave_one_out"] = loo
    print(f"leave-one-out sign test: {loo['observed_correct']} of {loo['n']} right ({loo['wins']} wins, "
          f"{loo['losses']} losses), exact P = {loo['hits']:,}/{loo['arrangements']:,} = {loo['p']:.4g} "
          f"(printed {fmt_p2(loo['p'])}; all arrangements of the labels)", flush=True)
    wf = st.within_family_exact_p(s1, lbar, [c[0] for c in names])
    out["within_family"] = wf
    print(f"within-family rho = {wf['rho']:.3f}, exact P = {wf['hits']:,}/{wf['permutations']:,} = {wf['p_two']:.4g} "
          f"(printed {fmt_p2(wf['p_two'])}; all permutations of sigma1 within the families "
          + ", ".join(f"{k} {v}" for k, v in wf["groups"].items()) + ")", flush=True)

    # Fig. 6c (seed 0): log F with log r and sigma1 with F
    c = source("Fig6_c")
    stored = c[c.row_type == "spearman"].set_index("series").spearman_p
    fc = c[c.row_type == "flow"].set_index("flow").loc[[short(k) for k in FLOWS]]
    for key, series, x, y in (("fig6c_logF_logr", "log F with log r (seed 0)", np.log(fc.F), np.log(fc.r_seed0)),
                              ("fig6c_sigma1_F", "sigma1 with F", fc.sigma1, fc.F)):
        n, D, K, rho = ranks_D(x, y)
        if a.quick and K > QUICK_K:
            print(f"Fig. 6c, {series}: rho = {rho:.3f}, K = {K}: left out (--quick)")
            continue
        show(key, f"Fig. 6c, {series}", *exact(x, y))
        assert math.isclose(out[key]["p"], float(stored[series]), rel_tol=1e-6), (series, stored[series])

    # Fig. 6d (seed 0, learning rate 1e-3, same steps): 10^9 random pairings
    d = source("Fig6_d")
    stored = d[d.row_type == "spearman"].set_index("series").spearman_p
    fd = d[d.row_type == "flow"].set_index("flow").loc[[short(k) for k in FLOWS]]
    cols = {"sigma1 with log(equal windows / single network)": fd.equal_over_single,
            "sigma1 with log(width 512 / single network)": fd.width512_over_single,
            "sigma1 with log(equal windows / width 512)": fd.equal_over_single / fd.width512_over_single}
    for series, v in cols.items():
        n, D, K, rho = ranks_D(fd.sigma1, np.log(v))
        if a.quick:
            print(f"Fig. 6d, {series}: rho = {rho:.3f}, K = {K}: 10^9 random pairings left out (--quick)")
            continue
        r = st.spearman_mc_p(n, K, nperm=MC_PAIRINGS, entropy=MC_ENTROPY[series], streams=MC_STREAMS, chunk=MC_CHUNK,
                             procs=a.procs)
        show("fig6d " + series, f"Fig. 6d, {series}", rho, r["p_two"],
             f"{r['hits']:,} of {r['nperm']:,} random pairings, standard error {r['se']:.1e}, K = {K}")
        assert math.isclose(r["p_two"], float(stored[series]), rel_tol=1e-9), (series, stored[series])

    # the fixed 30,000-step check (Methods, training budget)
    fl = [k for k in FLOWS if all(runs.at(k, lab, 0, 1e-3) for lab in an.budget_labels(runs.sigma1[k])[:2])]
    if len(fl) == len(FLOWS):
        lr = []
        for k in fl:
            chain, single, _, _ = an.budget_labels(runs.sigma1[k])
            lr.append(st.flow_log_ratio(runs.at(k, chain, 0, 1e-3)["errors"], runs.at(k, single, 0, 1e-3)["errors"])
                      ["log"])
        s = np.array([runs.sigma1[k] for k in fl])
        n, D, K, rho = ranks_D(s, lr)
        if a.quick and K > QUICK_K:
            print(f"fixed 30,000-step budget: rho = {rho:.3f}, K = {K}: left out (--quick)")
        else:
            show("fixed_budget", "fixed 30,000-step budget, sigma1 with log r (seed 0)", *exact(s, lr))
    else:
        print("fixed 30,000-step budget: runs missing")
    print(f"({time.time() - t0:.0f} s)")
    return out


if __name__ == "__main__":
    main()
