"""The tables and statistics of the Supplementary Information that the release rebuilds, in its order.

    python scripts/paper/supp_tables.py

- Supplementary Table 1 and Note 1: the 29 benchmark flows by family (horizon, Reynolds numbers, Prandtl and Richardson
  numbers and kind of reference from wano/cases, sigma1 and N from data/paper_plans.json, the three-seed error ratio
  from Fig4_a), the test pairs per sigma1 band and the windows and steps of the split chains.
- Supplementary Table 2: the learning-rate picks per flow (scripts/analyze.py, section 1).
- Supplementary Tables 3a, 3b and 3c over the three seeds (scripts/paper/supp_table3.py, with the rows of the DNS
  flows in 3b and 3c), and Supplementary Table 3a at seed 0, the values that Fig. 5b and c draw: the test errors of
  WANO as deployed and of the single network at equal GPU time by sigma1 band, by field and by kind of test Re, from
  data/paper_errors.csv, checked against the pooled rows of Fig5_b and Fig5_c and against the seed-0 columns of the
  pooled rows of Fig5_a (Fig. 5a is over three seeds).
- Supplementary Table 4 and Note 4: WANO against single networks in the 13 flows with sigma1 >= 1.2 (Fig5_d and, for
  the single network at the same steps, data/paper_errors.csv), the pooled ratios and the GPU times.
- Supplementary Table 5: the count coefficients c = 5 and c = 20 against WANO's c = 10 per flow and pooled (SuppFig4_a
  and, for the columns against WANO's seed-0 run, data/paper_errors.csv).
- Supplementary Note 6: the Spearman rho of sigma1 and the three-seed log r with its exact two-sided permutation P
  and its range when each flow is left out in turn, the leave-one-out sign test with its exact P, the ordering by
  sigma1 within the five families with its exact P (Fig4_a), and splitting against
  widening (Fig6_d, with the permutation P of its rank correlation). Then the threshold of the leave-one-out test
  learned on four families and applied to the fifth, and sigma1 from the sensor records of one field alone, the records
  rebuilt from the closed forms as the plan reads them (wano/sensors.py and wano/sigma.py, about 30 seconds).
- Supplementary Note 6 (the DNS flows) and Supplementary Tables 9 and 10: the 15 DNS flows over the three seeds by
  sigma1 band, per seed, per flow and per field, and the three sigma1 bands of the benchmark flows, the DNS flows and
  all 44 flows (scripts/analyze.py, section 6).
- Supplementary Table 11: the time bandwidth of single networks (scripts/analyze.py, section 7).

Supplementary Tables 6 to 8 are not rebuilt here (scripts/paper/README.md names their sources).

Seed 0 unless a line names three seeds. An error ratio is WANO's error over the comparator's, so values below 1 favor
WANO. WANO is its split chain. WANO as deployed is the split chain where sigma1 >= 0.8 and WANO's single network
where sigma1 < 0.8. Pooled ratios use the statistics of the paper (wano/statistics.py): pair-weighted
geometric mean over the flows, case-bootstrap 95% interval (100,000 resamples, the flows in the analysis order of
wano/keys.py), W/T/L at +-2 % from the side of the first-named method and the two-sided Wilcoxon signed-rank P. The
count-coefficient ratios are the error with c = 5 or 20 over the error with c = 10, pooled the same way with 10,000
resamples (numpy default_rng(7)) and W/T/L from the side of c = 10. The rows of Supplementary Table 11 take the capped
single network of the paper, gamma_t = clip(1.5 kappa_t_hat, 1, 48), and the uncapped one, max(1, 1.5 kappa_t_hat),
from section 7 of the analysis.

Numbers are printed as in the paper: P with two decimals from 0.1, three decimals below and one significant digit
times a power of ten below 0.001 (two digits for the P of a correlation).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from wano import statistics as st  # noqa: E402
from wano.keys import DNS_FLOWS, FAMILIES, FLOWS, by_family, short  # noqa: E402
from wano.runs import read_error_table  # noqa: E402

sys.path.insert(0, str(HERE))
from wano_style import source  # noqa: E402

BANDS = (("sigma1 < 0.8", 0.0, 0.8), ("0.8 <= sigma1 < 1.2", 0.8, 1.2), ("sigma1 >= 1.2", 1.2, math.inf),
         ("All", 0.0, math.inf))
BAND_COLUMN = {"<0.8": BANDS[0][0], "0.8-1.2": BANDS[1][0], ">=1.2": BANDS[2][0], "all": BANDS[3][0]}   # source data
COUNT_BOOT, COUNT_SEED = 10_000, 7          # the case bootstrap of the count-coefficient comparisons
COMPARATORS = (("Equal GPU time", "single network (equal GPU time)"), ("Equal parameters", "equal parameters"),
               ("Best single network", "best single network"), ("Width 512", "width 512"),
               ("Dense collocation", "dense collocation"))                       # column, network of Fig5_d
BEST_KIND = {"equal parameters": "EP", "width 512": "W512", "width 192": "W192"}


# ----------------------------------------------- printing -----------------------------------------------
def half_up(v, digits: int) -> str:
    """v with this many decimals, rounded half up."""
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def fmt_p(p, digits: int = 1) -> str:
    """A P value as the paper prints it: two decimals from 0.1, three decimals below and, below 0.001, this many
    significant digits times a power of ten (0.00097 prints as 0.001, 0.00049 as 5 × 10^-4)."""
    if p is None or not math.isfinite(p):
        return "–"
    if Decimal(half_up(p, 3)) >= Decimal("0.1"):
        return half_up(p, 2)
    d = Decimal(repr(float(p)))
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal(1).scaleb(1 - digits), rounding=ROUND_HALF_UP)
    if m >= 10:
        m, e = m / 10, e + 1
    return half_up(p, 3) if e >= -3 else f"{m.quantize(Decimal(1).scaleb(1 - digits))} × 10^{e}"


def fmt_ci(ratio, ci, digits: int = 2) -> str:
    return f"{ratio:.{digits}f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def fmt_res(res, wtl=None, digits: int = 2) -> str:
    """'ratio [interval], W/T/L, P = p' of a pooled comparison (wtl: the counts in another order)."""
    w, ti, lo = wtl or res["wtl"]
    return f"{fmt_ci(res['ratio'], res['ci'], digits)}, {w}/{ti}/{lo}, P = {fmt_p(res['wilcoxon_p'])}"


def show(title: str, head, rows, right=()) -> None:
    """Print a table: its title, the column heads and the rows, each column as wide as its widest cell (the columns
    whose index is in ``right`` flush right)."""
    width = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    print("\n" + title)
    for r in [head] + rows:
        print("  ".join(str(c).rjust(w) if i in right else str(c).ljust(w)
                        for i, (c, w) in enumerate(zip(r, width))).rstrip())


# ----------------------------------------------- the runs -----------------------------------------------
def analysis():
    """scripts/analyze.py as a module, its Runs on data/paper_errors.csv and the run table scripts/paper_runs.csv."""
    spec = importlib.util.spec_from_file_location("wano_analyze", REPO / "scripts" / "analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    runs = an.Runs(read_error_table(REPO / "data" / "paper_errors.csv"))
    return an, runs, list(csv.DictReader((REPO / "scripts" / "paper_runs.csv").open()))


def by_sigma1(runs, flows=FLOWS):
    return sorted(flows, key=lambda c: runs.sigma1[c])


def band_flows(runs, lo, hi):
    """The benchmark flows with lo <= sigma1 < hi in the analysis order, the order of the case bootstrap."""
    return [c for c in FLOWS if lo <= runs.sigma1[c] < hi]


def deployed(an, runs):
    """flow -> seed-0 test errors of WANO as deployed at the picked learning rates."""
    split, single = runs.errors(FLOWS, an.SPLIT), runs.errors(FLOWS, an.SINGLE)
    return {c: (single if runs.sigma1[c] < 0.8 else split)[c] for c in FLOWS}


def flow_error(errors) -> float:
    """Geometric-mean error over the test pairs of one run."""
    return math.exp(np.mean(np.log(list(errors.values()))))


# ------------------------------ Supplementary Table 1 and Note 1 ------------------------------
def reference(case) -> str:
    """Kind of reference solution of a closed-form flow: E exact without forcing, EF exact with a closed-form forcing,
    EM exact velocity and pressure with a manufactured temperature, M manufactured."""
    return {"exact": "EF" if case.forcing is not None else "E", "exact-u/mms": "EM", "mms": "M"}[case.kind]


def table1(runs):
    """Supplementary Table 1 without the names of the flows: family, flow, horizon T, range of the nine Re, Pr, Ri,
    kind of reference, sigma1, the networks that WANO trains (with the windows of the split chain in parentheses
    where it trains a single network) and the three-seed error ratio with its range over the seeds. ^a marks the
    flow with a background stratification, ^b the flows where WANO trains a single network."""
    from wano.cases import CASES                               # the closed forms (loads torch)
    plans = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]
    a = source("Fig4_a").set_index("flow")
    rows = []
    for key in by_family():
        c, plan, r = CASES[key], plans[key], a.loc[short(key)]
        assert math.isclose(plan["sigma1"], runs.sigma1[key], rel_tol=1e-12) and plan["one_network"] == \
            (plan["sigma1"] < 0.8)
        first = key == by_family([k for k in FLOWS if k[0] == key[0]])[0]
        rows.append([f"{FAMILIES[key[0]].capitalize()} ({key[0]})" if first else "", short(key), f"{c.T:g}",
                     f"{c.re_list[0]:,.0f}–{c.re_list[-1]:,.0f}", f"{c.Pr:g}", f"{c.Ri:g}" + "^a" * (c.N2 != 0),
                     reference(c), f"{plan['sigma1']:.2f}",
                     f"1 ({plan['N']})" if plan["one_network"] else str(plan["N"]),
                     f"{r.r_gm:.2f} ({r.r_seed_min:.2f}–{r.r_seed_max:.2f})" + "^b" * plan["one_network"]])
    show("Supplementary Table 1 | The 29 benchmark flows by family and sigma1 (r: split chain / single network at "
         "equal GPU time, three seeds)",
         ["Family", "Flow", "T", "Re", "Pr", "Ri", "Ref.", "sigma1", "N", "r (seed range)"], rows,
         right=(2, 3, 4, 7, 8))
    return rows


def note1(an, runs, table):
    """Supplementary Note 1: the test pairs of the benchmark by sigma1 band and the split chains of all flows (window
    counts from data/paper_plans.json, optimizer steps of the picked seed-0 runs at 3,000 steps per window from
    scripts/paper_runs.csv, without the chains of the fixed-budget check)."""
    plans = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]
    pairs = [sum(len(runs.at(c, an.SPLIT, 0, runs.pick(c, an.SPLIT))["errors"]) for c in band_flows(runs, lo, hi))
             for _, lo, hi in BANDS]
    n = [plans[c]["N"] for c in FLOWS]
    steps = sum(int(r["steps"]) for r in table if r["flow"] in FLOWS and r["method"] == "wano" and r["seed"] == "0"
                and r["pick"] == "1" and int(r.get("window_steps") or 3000) == 3000)
    lines = [f"   {pairs[3]} test pairs: " + ", ".join(f"{k} at {b}" for (b, _, _), k in zip(BANDS[:3], pairs)),
             f"   split chains of the {len(n)} flows: N from {min(n)} to {max(n)} (median {np.median(n):g}), "
             f"{sum(n)} windows, {steps:,} optimizer steps"]
    print("\nSupplementary Note 1 | Test pairs and split chains of the benchmark\n" + "\n".join(lines))
    return lines


# ------------------------------ Supplementary Table 2 ------------------------------
def table2(an, runs):
    """Supplementary Table 2: the seed-0 learning-rate picks in units of 1e-3, the flows by sigma1."""
    rows = [[short(c), f"{runs.sigma1[c]:.2f}"] + [f"{1e3 * runs.pick(c, lab):g}" for lab in
                                                   (an.SPLIT, an.SINGLE12, an.SINGLE)] for c in by_sigma1(runs)]
    show("Supplementary Table 2 | Learning-rate picks per flow (units of 1e-3)",
         ["Flow", "sigma1", "WANO", "Single network, equal GPU time", "Single network, same steps"], rows,
         right=(1, 2, 3, 4))
    return rows


# ------------------------------ Supplementary Table 3 ------------------------------
SUBSETS = (("All", None, None), ("Velocity", "velocity", None), ("Pressure", "p", None), ("Temperature", "th", None),
           ("Interpolation Re", None, "interp"), ("Extrapolation Re", None, "extrap"))      # row, field group, test Re


def subset_error(errors, flows, field, split):
    """Geometric-mean error over the test pairs of ``flows`` with this field group and kind of test Re (None: all),
    and the number of these pairs."""
    v = [e for c in flows for (_, f, s), e in errors[c].items() if field in (None, f) and split in (None, s)]
    return math.exp(np.mean(np.log(v))), len(v)


def table3(an, runs):
    """Supplementary Table 3: per sigma1 band and over all flows, for all test pairs, each field and each kind of test
    Re, the flows that have the field, the test pairs, the geometric-mean test errors (%) of WANO as deployed and of
    the single network at equal GPU time and their pooled ratio. The rows that Fig. 5b and c draw are checked against
    the pooled rows of their source data, and the errors of the rows of Fig. 5a, which is over three seeds, against
    the seed-0 columns of its pooled rows."""
    wano, single = deployed(an, runs), runs.errors(FLOWS, an.SINGLE12)
    rows, res = [], {}
    for band, lo, hi in BANDS:
        fl = band_flows(runs, lo, hi)
        for name, field, split in SUBSETS:
            r = st.compare(wano, single, fl, split=split, field=field)
            (ew, n), (es, _) = subset_error(wano, fl, field, split), subset_error(single, fl, field, split)
            assert math.isclose(ew / es, r["ratio"], rel_tol=1e-12)
            res[(band, name)] = dict(r, error_wano=ew, error_single=es, n_pairs=n)
            rows.append([band if name == "All" else "", name, str(r["n"]), str(n), f"{100 * ew:.2f}",
                         f"{100 * es:.2f}", fmt_ci(r["ratio"], r["ci"]), "/".join(map(str, r["wtl"])),
                         fmt_p(r["wilcoxon_p"])])
    for r in source("Fig5_a").query("row_type == 'pooled'").itertuples():      # Fig. 5a: three seeds; seed 0 here
        mine = res[(BAND_COLUMN[r.group], "All")]
        assert np.allclose([mine["error_wano"], mine["error_single"]], [r.error_wano_seed0, r.error_single_network_seed0],
                           rtol=1e-9, atol=0), r.group
        assert (mine["n"], mine["n_pairs"]) == (r.n_flows, r.n_pairs), r.group
    drawn = [((BANDS[2][0], r.field_group.capitalize()), r)
             for r in source("Fig5_b").query("row_type == 'pooled'").itertuples()]
    drawn += [((BANDS[2][0], f"{r.test_re.capitalize()} Re"), r)
              for r in source("Fig5_c").query("row_type == 'pooled' and re_index != re_index").itertuples()]
    assert len(drawn) == 5
    for key, r in drawn:
        mine = res[key]
        assert np.allclose([mine["error_wano"], mine["error_single"], mine["ratio"], *mine["ci"], mine["wilcoxon_p"]],
                           [r.error_wano, r.error_single_network, r.ratio_wano_over_network, r.ci95_lo, r.ci95_hi,
                            r.wilcoxon_P], rtol=1e-9, atol=0), key
        assert (mine["n"], mine["n_pairs"], *mine["wtl"]) == (r.n_flows, r.n_pairs, r.W_wano, r.T, r.L_wano), key
    show("Supplementary Table 3 | Seed 0, the values of Fig. 5b and c (Supplementary Table 3a above is over three "
         "seeds): test errors by field and by Reynolds number of WANO as deployed and the single network at equal GPU "
         "time",
         ["Band", "Field or test Re", "Flows", "Test pairs", "WANO (%)", "Single network (%)", "Ratio", "W/T/L", "P"],
         rows, right=(2, 3, 4, 5))
    return rows


# ------------------------------ Supplementary Table 4 and Note 4 ------------------------------
def table4(an, runs):
    """Supplementary Table 4: the error ratio of WANO to each single network in the 13 flows with sigma1 >= 1.2, the
    flows by sigma1, with the equal-parameter (EP) width, the kind of the best single network and the factor m of the
    dense collocation, and the pooled ratios. The pooled rows of Fig5_d are recomputed from its flow rows, and its
    column of the single network at equal GPU time is checked against the error table. Returns the rows and, per
    comparator, the pooled comparison."""
    d = source("Fig5_d")
    fl = d[d.row_type == "flow"]
    high = band_flows(runs, 1.2, math.inf)
    assert sorted(fl.flow.unique()) == sorted(short(c) for c in high)
    n_pairs = fl[fl.network == COMPARATORS[0][1]].set_index("flow").n_pairs.to_dict()
    same = st.compare(runs.errors(FLOWS, an.SPLIT), runs.errors(FLOWS, an.SINGLE), high)
    equal = st.compare(runs.errors(FLOWS, an.SPLIT), runs.errors(FLOWS, an.SINGLE12), high)
    pooled, by = {"Same steps": same}, {}
    for name, network in COMPARATORS:
        by[name] = g = fl[fl.network == network].set_index("flow")
        pooled[name] = res = st.compare_ratios(g.ratio_wano_over_network.to_dict(), n_pairs, [short(c) for c in high])
        p = d[(d.row_type == "pooled") & (d.network == network)].iloc[0]
        assert np.allclose([res["ratio"], *res["ci"], res["wilcoxon_p"]],
                           [p.ratio_wano_over_network, p.ci95_lo, p.ci95_hi, p.wilcoxon_P], rtol=1e-9, atol=0), name
        assert (res["n"], *res["wtl"]) == (p.n_flows, p.W_wano, p["T"], p.L_wano), name
        assert math.isclose(np.median(g.gpu_time_over_wano), p.gpu_time_over_wano, rel_tol=1e-9), name
    assert all(math.isclose(by["Equal GPU time"].ratio_wano_over_network[short(c)], equal["per_flow"][c],
                            rel_tol=1e-9) for c in high)
    rows = []
    for c in by_sigma1(runs, high):
        f = short(c)
        r = {name: f"{by[name].ratio_wano_over_network[f]:.2f}" for name, _ in COMPARATORS}
        ep, best, dense = (by[name].network_detail[f] for name in ("Equal parameters", "Best single network",
                                                                   "Dense collocation"))
        rows.append([f, f"{runs.sigma1[c]:.2f}", r["Equal GPU time"], f"{same['per_flow'][c]:.2f}",
                     r["Equal parameters"], f"{int(ep.split()[1]):,d}", r["Best single network"], BEST_KIND[best],
                     r["Width 512"], r["Dense collocation"], dense.split()[0]])
    rows.append(["Pooled", "", f"{pooled['Equal GPU time']['ratio']:.2f}", f"{same['ratio']:.2f}",
                 f"{pooled['Equal parameters']['ratio']:.2f}", "", f"{pooled['Best single network']['ratio']:.2f}", "",
                 f"{pooled['Width 512']['ratio']:.2f}", f"{pooled['Dense collocation']['ratio']:.2f}", ""])
    show("Supplementary Table 4 | WANO against single networks in the 13 flows with sigma1 >= 1.2 (seed 0)",
         ["Flow", "sigma1", "Equal GPU time", "Same steps", "Equal parameters", "EP width", "Best single network",
          "Best kind", "Width 512", "Dense collocation", "m"], rows, right=(1, 2, 3, 4, 5, 6, 8, 9, 10))
    return rows, pooled


def note4(an, runs, pooled):
    """Supplementary Note 4: the pooled ratios of WANO to the single networks at sigma1 >= 1.2 with their GPU times
    relative to WANO (Fig5_d), the dense-collocation network against the width-192 network at the same steps and
    learning rate, and WANO as deployed against the single network at the same steps over all flows."""
    d = source("Fig5_d")
    fl, high = d[d.row_type == "flow"], band_flows(runs, 1.2, math.inf)
    lines = [f"   Same steps: {fmt_res(pooled['Same steps'])}"]
    for name, network in COMPARATORS:
        g = fl[fl.network == network]
        gpu = g.gpu_time_over_wano
        if name == "Width 512":
            text = " and ".join(f"{gpu[g.dim == k].iloc[0]:.1f} ({k}D)" for k in (2, 3))
        elif gpu.max() == gpu.min():                           # 1.2 times the steps under the cost model
            text = f"{gpu.iloc[0]:.2f}"
        else:
            text = f"{gpu.median():.1f} ({gpu.min():.1f}–{gpu.max():.1f})"
        lines.append(f"   {name}: {fmt_res(pooled[name])}, GPU time {text} times WANO's")
    dense = fl[fl.network == "dense collocation"].set_index("flow").ratio_wano_over_network
    ratio = {short(c): pooled["Same steps"]["per_flow"][c] / dense[short(c)] for c in high}
    n_pairs = fl[fl.network == "dense collocation"].set_index("flow").n_pairs.to_dict()
    lines.append("   Dense collocation / width 192 at the same steps and learning rate: "
                 + fmt_res(st.compare_ratios(ratio, n_pairs, [short(c) for c in high])))
    res = st.compare(deployed(an, runs), runs.errors(FLOWS, an.SINGLE), list(FLOWS))
    lines.append(f"   All {res['n']} flows, WANO as deployed / single network at the same steps: {fmt_res(res)}")
    print("\nSupplementary Note 4 | Pooled ratios of WANO to single networks at sigma1 >= 1.2 (13 flows, seed 0)\n"
          + "\n".join(lines))
    return lines


# ------------------------------ Supplementary Table 5 ------------------------------
def table5(an, runs):
    """Supplementary Table 5: the window counts with c = 10, 5 and 20 and the test error with c = 5 or 20 over the
    error with c = 10, against WANO's seed-0 run and against the geometric mean of its three seeds, per flow by sigma1
    and pooled. ^a marks a count that equals WANO's, where WANO's seed-0 run is reused and both ratios are 1. The
    three-seed ratios are those of SuppFig4_a, whose pooled rows are recomputed here, and the seed-0 ratios follow
    from them with the errors of WANO's three seeds in data/paper_errors.csv."""
    f = source("SuppFig4_a")
    keys = {short(c): c for c in FLOWS}
    cell, pooled, counts = {}, {}, {}
    for c in (5, 20):
        g = f[(f.row_type == "flow") & (f.c == c)].set_index("flow")
        assert sorted(g.index) == sorted(keys)
        three, seed0 = {}, {}
        for name, key in keys.items():
            errors = [flow_error(runs.at(key, an.SPLIT, s, runs.pick(key, an.SPLIT))["errors"]) for s in an.SEEDS]
            three[name] = float(g.ratio_to_wano[name])
            reused = not g.run_separately[name]
            assert reused == (g.N_c[name] == g.N_wano[name]) and (not reused or three[name] == 1.0)
            seed0[name] = 1.0 if reused else three[name] * math.exp(np.mean(np.log(errors))) / errors[0]
            cell[(name, c)] = [f"{v:.2f}" + "^a" * reused for v in (seed0[name], three[name])]
            counts[(name, c)] = (int(g.N_wano[name]), int(g.N_c[name]))
        order = [short(k) for k in FLOWS]
        for ref, r in (("seed 0", seed0), ("three seeds", three)):
            pooled[(c, ref)] = st.compare_ratios(r, g.n_pairs.to_dict(), order, n_boot=COUNT_BOOT, seed=COUNT_SEED)
        res, p = pooled[(c, "three seeds")], f[(f.row_type == "pooled") & (f.c == c)].iloc[0]
        assert np.allclose([res["ratio"], *res["ci"], res["wilcoxon_p"]],
                           [p.ratio_to_wano, p.ci95_lo, p.ci95_hi, p.wilcoxon_P], rtol=1e-9, atol=0), c
        assert (res["n"], *res["wtl"][::-1]) == (p.n_flows, p.W_wano, p["T"], p.L_wano), c
    rows = [[short(k), f"{runs.sigma1[k]:.2f}", str(counts[(short(k), 5)][0]), str(counts[(short(k), 5)][1]),
             str(counts[(short(k), 20)][1]), cell[(short(k), 5)][0], cell[(short(k), 20)][0], cell[(short(k), 5)][1],
             cell[(short(k), 20)][1]] for k in by_sigma1(runs)]
    rows.append(["Pooled", "", "", "", ""] + [fmt_ci(pooled[(c, ref)]["ratio"], pooled[(c, ref)]["ci"])
                                             for ref in ("seed 0", "three seeds") for c in (5, 20)])
    show("Supplementary Table 5 | Count coefficient per flow: test error with c = 5 or c = 20 over the error with "
         "c = 10", ["Flow", "sigma1", "N, c = 10", "N, c = 5", "N, c = 20", "c = 5, seed 0", "c = 20, seed 0",
                    "c = 5, three seeds", "c = 20, three seeds"], rows, right=(1, 2, 3, 4, 5, 6, 7, 8))
    lines = [f"   c = {c:<2d} against WANO's {ref:11s} {fmt_res(pooled[(c, ref)], pooled[(c, ref)]['wtl'][::-1])}"
             for ref in ("three seeds", "seed 0") for c in (5, 20)]
    print("   Pooled over the 29 flows, W/T/L from the side of c = 10:\n" + "\n".join(lines))
    return rows, lines


# ------------------------------ Supplementary Note 6 ------------------------------
def within_family():
    """sigma1 against the three-seed log r (Fig4_a, r_gm) of the 29 benchmark flows in the analysis order of
    wano/keys.py: the Spearman rho with its exact two-sided permutation P (all 29! pairings of the ranks,
    wano.statistics.spearman_exact_p), its range when each flow is left out in turn, and the leave-one-out sign test
    with its exact P (all arrangements of the win and loss labels, wano.statistics.loo_exact_p). Then the
    within-family rho (the Pearson correlation of the ranks of sigma1 and of log r taken within each family and centred
    at the family mean) with its exact two-sided permutation P (all permutations of sigma1 within the families,
    wano.statistics.within_family_exact_p) and each family's rho."""
    src = source("Fig4_a")
    a = src[src.is_dns == 0].set_index("flow")
    assert sorted(a.index) == sorted(short(c) for c in FLOWS)
    a = a.loc[[short(c) for c in FLOWS]].reset_index()
    s1, lr, fam = a.sigma1.to_numpy(), np.log(a.r_gm.to_numpy()), a.family.map(FAMILIES).to_numpy()
    rho_all = st.spearman_exact_p(s1, lr)
    loo = {c: spearmanr(np.delete(s1, i), np.delete(lr, i))[0] for i, c in enumerate(a.flow)}
    lo, hi = min(loo, key=loo.get), max(loo, key=loo.get)
    families = sorted(set(fam))
    o = st.outcome(lr)
    sign = st.loo_exact_p(np.log(s1)[o != 0], (o == 1)[o != 0])
    wf = st.within_family_exact_p(s1, lr, fam)
    lines = [f"   sigma1 and log r (three seeds, {len(a)} flows): Spearman rho = {rho_all['rho']:.2f}, exact two-sided "
             f"permutation P = {fmt_p(rho_all['p_two'], 2)} (n = {len(a)})",
             f"   each flow left out in turn: rho from {loo[lo]:.2f} (without {lo}) to {loo[hi]:.2f} (without {hi})",
             f"   leave-one-out sign test: {sign['observed_correct']} of {sign['n']} right, exact P = "
             f"{fmt_p(sign['p'], 2)} (all {sign['arrangements']:,} arrangements of the {sign['losses']} losses)",
             f"   within-family rho = {wf['rho']:.2f}, exact permutation P = {fmt_p(wf['p_two'], 2)} (all "
             f"{wf['permutations']:,} permutations of sigma1 within the families)"]
    lines += [f"      {f:30s} n = {(fam == f).sum()}  rho = {spearmanr(s1[fam == f], lr[fam == f])[0]:.3f}"
              for f in families]
    return lines


def split_vs_widen():
    """Equal windows against a width-512 network (Fig6_d, seed 0, learning rate 1e-3, same steps): the Spearman rho of
    sigma1 with the log of each flow's ratio of the two errors and its two-sided permutation P (Fig6_d, 10^9 random
    pairings of the ranks), and the pair-weighted pooled ratio
    at sigma1 < 0.8 and >= 1.2, W/T/L from the side of equal windows, with the Holm adjustment over the three bands.
    Then the gain from widening, the width-512 network against the single network of width 192, pooled the same way
    in the three bands with W/T/L from the side of width 512. The rho and the pooled ratios are checked against the
    summary rows of Fig6_d."""
    src = source("Fig6_d")
    d = src[src.row_type == "flow"].set_index("flow")
    assert sorted(d.index) == sorted(short(c) for c in FLOWS)
    rho = spearmanr(d.sigma1, np.log(d.equal_over_width512))[0]
    stored = src[src.series == "sigma1 with log(equal windows / width 512)"].iloc[0]
    assert np.isclose(rho, stored.spearman_rho, rtol=1e-9, atol=0)
    lines = [f"   Equal windows / width 512 (seed 0, learning rate 1e-3, same steps, {len(d)} flows): Spearman rho "
             f"with sigma1 = {rho:.2f}, P = {fmt_p(float(stored.spearman_p), 2)} (permutation test)"]
    summary = src[src.row_type == "band_pooled"].set_index("band")
    for col, side, shown in (("equal_over_width512", "equal windows", (0, 2)),
                             ("width512_over_single", "width 512", (0, 1, 2))):
        res = [st.compare_ratios(d[col].to_dict(), d.n_pairs.to_dict(),
                                 [short(c) for c in FLOWS if lo <= d.sigma1[short(c)] < hi]) for _, lo, hi in BANDS[:3]]
        adj = st.holm([r["wilcoxon_p"] for r in res])
        if col == "width512_over_single":
            lines.append("   Width 512 / width 192, the single network (seed 0, learning rate 1e-3, same steps), "
                         f"W/T/L from the side of {side}:")
        for i in shown:
            r, row = res[i], summary.loc[list(BAND_COLUMN)[i]]
            assert r["n"] == row.n_flows and np.allclose([r["ratio"], *r["ci"]], [row[f"{col}_pooled"],
                                                         row[f"{col}_ci_lo"], row[f"{col}_ci_hi"]], rtol=1e-9, atol=0)
            lines.append(f"      {BANDS[i][0]:19s} pooled {fmt_res(r)} (Holm {fmt_p(adj[i])})  (n = {r['n']})")
    return lines


def benchmark_flows():
    """sigma1, the three-seed log r (Fig4_a, r_gm) and the family letter of the 29 benchmark flows in the analysis order
    of wano/keys.py."""
    src = source("Fig4_a")
    a = src[src.is_dns == 0].set_index("flow").loc[[short(c) for c in FLOWS]]
    return a.sigma1.to_numpy(), np.log(a.r_gm.to_numpy()), np.array([c[0] for c in FLOWS])


def flow_ids(names) -> str:
    """The flows named, in the order of the paper's tables (wano.keys.by_family)."""
    names = set(names)
    return ", ".join(short(k) for k in by_family([k for k in FLOWS if short(k) in names]))


def leave_one_family_out():
    """The threshold of the leave-one-out sign test learned on the flows of four families and applied to the fifth, the
    family of a flow being the letter of its id: wano.statistics.best_threshold on ln sigma1 and the sign of the
    three-seed r (Fig4_a, the flows that tie left out as in the test), the cut with the most right signs midway between
    two neighboring flows, the middle cut where several tie (the lower of the two middle cuts where an even number tie,
    as best_threshold takes them). The threshold per held-out family, the right signs by sigma1 band and, over every
    cut with as many right signs on the four families, the range of the right signs outside and inside
    0.8 <= sigma1 < 1.2."""
    s1, lr, fam = benchmark_flows()
    o = st.outcome(lr)
    ids, s1, win, fam = np.array([short(c) for c in FLOWS])[o != 0], s1[o != 0], o[o != 0] == 1, fam[o != 0]
    x, band = np.log(s1), np.digitize(s1, [0.8, 1.2])      # band 0, 1, 2: sigma1 < 0.8, 0.8 <= sigma1 < 1.2, >= 1.2
    mid = band == 1
    right, lo, hi, thresholds, tied = np.zeros(x.size, bool), np.zeros(2, int), np.zeros(2, int), [], []
    for f in FAMILIES:
        out = fam == f
        xs = np.sort(x[~out])
        cuts = np.concatenate([[-np.inf], (xs[:-1] + xs[1:]) / 2, [np.inf]])          # the cuts of best_threshold
        n_right = ((x[~out][:, None] >= cuts) == win[~out][:, None]).sum(0)
        best = cuts[n_right == n_right.max()]
        th = st.best_threshold(x[~out], win[~out])
        assert th == best[(len(best) - 1) // 2]
        right[out] = (x[out] >= th) == win[out]
        ok = (x[out] >= best[:, None]) == win[out]                                     # [cut, held-out flow]
        k = np.stack([ok[:, ~mid[out]].sum(1), ok[:, mid[out]].sum(1)], 1)             # outside and inside the band
        lo, hi = lo + k.min(0), hi + k.max(0)
        thresholds.append(f"{f} {math.exp(th):.3f}")
        if best.size > 1:
            tied.append(f"{f} held out " + ", ".join(f"{math.exp(c):.3f}" for c in best))
    n = np.bincount(band, minlength=3)
    r = np.bincount(band, weights=right, minlength=3).astype(int)
    lines = ["   threshold with the family held out: " + ", ".join(thresholds),
             "   right signs of the gain: " + ", ".join(f"{r[i]} of {n[i]} at {BANDS[i][0]}" for i in range(3)),
             f"   {BANDS[1][0]}: the split chain won in {flow_ids(ids[mid & win])} and lost in "
             f"{flow_ids(ids[mid & ~win])}"]
    if tied:
        lines.append("   cuts with as many right signs on the four families: " + "; ".join(tied))
    span = [f"{a} of {m}" if a == b else f"{a} to {b} of {m}" for a, b, m in zip(lo, hi, ((~mid).sum(), mid.sum()))]
    lines.append(f"   with any of these cuts: right signs {span[0]} outside {BANDS[1][0]}, {span[1]} inside")
    return lines


ONE_FIELD = {"velocity": "velocity", "p": "pressure", "th": "temperature"}         # field group, name


def field_sigma1(key):
    """Worker: sigma1 of a benchmark flow from its training-sensor record as the plan reads it (wano.sensors), with all
    field groups and with each group alone, the other groups set to zero, so that wano.sigma.sigma1 drops them as it
    drops a group with a mean energy below 1e-20. A group gives no sigma1 where its own energy is below that floor
    ("zero") or its record never changes ("steady")."""
    sys.path.insert(0, str(REPO))
    import torch
    torch.set_num_threads(1)
    from wano.cases import lookup
    from wano.sensors import sensor_points, sensor_series
    from wano.sigma import sigma1
    case = lookup(key)
    q = sensor_series(case, sensor_points(case))
    d = q.shape[-1] - 2
    out = {"all": sigma1(q, case.T), "none": {}}
    for g, cols in zip(ONE_FIELD, (list(range(d)), [d], [d + 1])):
        v = q[..., cols]
        if np.mean(np.sum(v ** 2, -1)) <= 1e-20:
            out["none"][g] = "zero"
        elif np.all(v == v[:, :1]):
            out["none"][g] = "steady"
        else:
            one = np.zeros_like(q)
            one[..., cols] = v
            out[g] = sigma1(one, case.T)
    return out


def one_field():
    """sigma1 from the sensor records of one field group alone with the constants of the plan unchanged (field_sigma1,
    the flows in parallel, the slowest first), with the sigma1 of all groups checked against data/paper_plans.json. Per
    group the flows that give a sigma1, its Spearman rho with the three-seed log r (Fig4_a) and that of the plan's
    sigma1 over the same flows, and the flows where it changes the decision to split (sigma1 >= 0.8), against the
    measured gain where it splits a flow in which the split chain lost (r > 1) or trains a single network where the
    split chain won (r < 1)."""
    keys = sorted(FLOWS, key=lambda k: k not in ("I1_surge_pipe_heat_3d", "I2_couette_startstop_heat_2d"))
    with ProcessPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        rec = dict(zip(keys, ex.map(field_sigma1, keys)))
    s1, lr, _ = benchmark_flows()
    plans = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]
    plan = np.array([plans[c]["sigma1"] for c in FLOWS])
    assert np.allclose([rec[c]["all"] for c in FLOWS], plan, rtol=1e-9, atol=0)
    assert np.allclose(s1, plan, rtol=1e-12, atol=0)
    ids = [short(c) for c in FLOWS]
    lines, changes = [], []                  # changes: field group, flow index, split, against the measured gain
    for g, name in ONE_FIELD.items():
        fl = [i for i, c in enumerate(FLOWS) if g in rec[c]]
        v = np.array([rec[FLOWS[i]][g] for i in fl])
        changed = [(g, i, s >= 0.8, bool(lr[i] > 0 if s >= 0.8 else lr[i] < 0))
                   for i, s in zip(fl, v) if (s >= 0.8) != (s1[i] >= 0.8)]
        lines.append(f"   {name:11s}  n = {len(fl)}  rho = {spearmanr(v, lr[fl])[0]:.2f}  all fields on the same flows "
                     f"{spearmanr(s1[fl], lr[fl])[0]:.2f}  decision changed in {len(changed)} flows "
                     f"({flow_ids(ids[ch[1]] for ch in changed)}), against the measured gain in "
                     f"{sum(ch[3] for ch in changed)} ({flow_ids(ids[ch[1]] for ch in changed if ch[3])})")
        changes += changed
    none = [(g, why, [ids[i] for i, c in enumerate(FLOWS) if rec[c]["none"].get(g) == why])
            for g in ONE_FIELD for why in ("steady", "zero")]
    lines.append("   no sigma1: " + "; ".join(f"the {ONE_FIELD[g]} of {flow_ids(f)} ({why})"
                                             for g, why, f in none if f))
    lost = [ids[i] for _, i, split, against in changes if against and split]
    won = [ids[i] for _, i, split, against in changes if against and not split]
    lines.append(f"   all three fields: {len(changes)} changed decisions, {len(lost) + len(won)} against the measured "
                 f"gain: {len(lost)} split {flow_ids(lost)}, where the split chain lost, and {len(won)} trained a "
                 f"single network in {flow_ids(won)}, where it won")
    lines += [f"   not against the measured gain: {ids[i]}, {ONE_FIELD[g]} alone sigma1 = {rec[FLOWS[i]][g]:.2f}, "
              f"{'split' if split else 'a single network'} where the split chain {'lost' if lr[i] > 0 else 'won'} "
              f"(r = {math.exp(lr[i]):.2f})" for g, i, split, against in changes if not against]
    return lines


def note6():
    """Supplementary Note 6: the ordering by sigma1 (all flows and within the families) and splitting against
    widening, the threshold learned on four families and applied to the fifth, and sigma1 from one field."""
    lines = within_family() + split_vs_widen()
    print("\nSupplementary Note 6 | sigma1 and the gain from splitting, splitting against widening\n"
          + "\n".join(lines))
    family = leave_one_family_out()
    print("\nSupplementary Note 6 | leave one family out (the threshold of the leave-one-out test learned on four "
          "families and applied to the fifth, three-seed r)\n" + "\n".join(family))
    field = one_field()
    print("\nSupplementary Note 6 | sigma1 from one field (the records of one field group alone, the constants of the "
          "plan unchanged; rho with the three-seed log r)\n" + "\n".join(field))
    return lines + family + field


# ------------------------------ Supplementary Table 11 ------------------------------
CONFIGS8 = (("single", "Same steps"), ("single_x1.2", "Equal GPU time"), ("single_lr1e-3", "1e-3"))
# the comparisons of Supplementary Table 11b in its order: its label, the comparison of section 7 and the bands shown
TABLE8B = (("WANO, equal GPU time", "split_over_single_x12", (0, 1, 2, 3)),
           ("WANO as deployed, equal GPU time", "wano_over_single_x12", (0, 3)),
           ("Equal windows, Table 1", "table1_equal_over_single", (0, 1, 2, 3)),
           ("WANO, Table 1", "table1_split_over_single", (0, 1, 2, 3)))
ANALYSIS_BAND = ("sigma1 < 0.8", "0.8 <= sigma1 < 1.2", "sigma1 >= 1.2", "all")     # the bands of scripts/analyze.py


def same_result(a, b) -> bool:
    """Whether two pooled comparisons have the same ratio, interval, W/T/L and P."""
    return a["wtl"] == b["wtl"] and np.allclose([a["ratio"], *a["ci"], a["wilcoxon_p"]],
                                                [b["ratio"], *b["ci"], b["wilcoxon_p"]], rtol=1e-12, atol=0,
                                                equal_nan=True)


def check_left_out8(t) -> int:
    """The comparisons of section 7 that Supplementary Table 11b leaves out repeat its values: those with the single
    network at the same steps are the same with either single network, the better-of single network for sigma1 < 0.8
    gives the better-of column of WANO as deployed, and WANO as deployed equals WANO where sigma1 >= 0.8. Returns the
    number of comparisons left out."""
    left = [k for k, v in t.items() if isinstance(v, dict) and "better_of" in v and k not in {c for _, c, _ in TABLE8B}]
    assert sorted(left) == ["split_over_single", "wano_better_one_over_single", "wano_better_one_over_single_x12",
                            "wano_over_single"], left
    for band in ANALYSIS_BAND:
        for key in ("split_over_single", "wano_over_single"):
            assert same_result(t[key]["capped"][band], t[key]["better_of"][band]), (key, band)
        for key in ("wano_over_single", "wano_over_single_x12"):
            assert same_result(t["wano_better_one_" + key[5:]]["better_of"][band], t[key]["better_of"][band]), band
    for band in ANALYSIS_BAND[1:3]:
        for base in ("capped", "better_of"):
            assert same_result(t["wano_over_single_x12"][base][band], t["split_over_single_x12"][base][band]), band
    return len(left)


def table8(an, runs, table):
    """Supplementary Table 11 from section 7 of scripts/analyze.py. Part a, per flow where the cap of the time
    bandwidth binds, by sigma1 with the DNS flow last: the uncapped bandwidth and, per configuration, the picks of
    the capped and the uncapped network in units of 1e-3, the test-error ratio uncapped / capped and the better of the
    two networks by the training-Re error. Part b: the pooled ratios by sigma1 band with the capped and with the
    better-of single network. Returns the rows of both parts."""
    t, _ = an.section_time_cap(runs, table)
    rows_a = []
    for c in sorted(t["flows"], key=lambda c: (c in DNS_FLOWS, runs.sigma1[c])):
        rec = t["flows"][c]
        row = [short(c), f"{rec['sigma1']:.2f}", f"{rec['sigma_t_uncapped']:.1f}"]
        for key, _ in CONFIGS8:
            q = rec.get(key)
            cells = ["", "", ""] if q is None or q["uncapped_over_capped"] is None else [
                f"{1e3 * q['lr_capped']:g} / {1e3 * q['lr_uncapped']:g}", f"{q['uncapped_over_capped']:.3f}",
                q["better"].capitalize()]
            row += cells[key == "single_lr1e-3":]              # one learning rate, so no picks
        rows_a.append(row)
    head = ["Flow", "sigma1", "Uncapped gamma_t"]
    head += [f"{name}, {col}" for _, name in CONFIGS8[:2] for col in ("picks", "uncapped / capped", "better of")]
    head += [f"{CONFIGS8[2][1]}, {col}" for col in ("uncapped / capped", "better of")]
    show("Supplementary Table 11a | Single network over [0, T] with and without the cap on its time bandwidth (seed 0):"
         " capped gamma_t = 48, uncapped gamma_t = max(1, 1.5 kappa_t_hat), picks in units of 1e-3", head, rows_a,
         right=(1, 2, 3, 4, 6, 7, 9))
    rows_b = []
    for label, key, bands in TABLE8B:
        for i in bands:
            cap, bet = (t[key][base][ANALYSIS_BAND[i]] for base in ("capped", "better_of"))
            rows_b.append([label if i == bands[0] else "", f"{BANDS[i][0]} ({bet['n']})", fmt_res(cap, digits=3),
                           fmt_res(bet, digits=3)])
    dns = t["dns"]
    if dns["pooled"]["better_of"]:                     # every DNS flow where the cap binds has its uncapped network
        rows_b.append(["WANO, equal GPU time, DNS flows", f"All {dns['pooled']['better_of']['n']}",
                       fmt_res(dns["pooled"]["capped"], digits=3), fmt_res(dns["pooled"]["better_of"], digits=3)])
    both = [c for c in DNS_FLOWS if c in dns and dns[c]["better_of"]]
    rows_b += [["WANO, equal GPU time, DNS flows" if i == 0 and not dns["pooled"]["better_of"] else "",
                f"{short(c)} (1)", f"{dns[c]['capped']['ratio']:.3f}", f"{dns[c]['better_of']['ratio']:.3f}"]
               for i, c in enumerate(both)]
    show("Supplementary Table 11b | Pooled ratios to the capped and to the better-of single network by sigma1 band "
         "(seed 0)", ["Comparison", "Band (n)", "Capped single network", "Better-of single network"], rows_b)
    print(f"   Left out of the table, as the same values appear in it: the {check_left_out8(t)} comparisons of "
          "section 7 with the single network at the same steps or with the better-of single network for sigma1 < 0.8, "
          "and WANO as deployed at sigma1 >= 0.8")
    only = [short(c) for c in DNS_FLOWS if c in dns.get("pending", [])]
    if only:
        print("   DNS flows where only the capped single network was trained (no better-of value): " + ", ".join(only))
    return rows_a, rows_b


# ------------------------------ Supplementary Note 6 (DNS) and Tables 9 and 10 ------------------------------
BAND10 = (("sigma1 < 0.8", "sigma1 < 0.8, where WANO trains a single network"),
          ("0.8 <= sigma1 < 1.2", "0.8 <= sigma1 < 1.2"), ("sigma1 >= 1.2", "sigma1 >= 1.2"),
          ("all", "All 15 DNS flows"))
FIELD_GROUPS = ("velocity", "p", "th")


def fmt_p11(p) -> str:
    """The Wilcoxon P of Supplementary Tables 9 and 10: 1.00 from 0.995, 0.125 (the least P of four flows) as it is,
    two decimals from 0.1, two significant digits from 0.01, one from 0.001 and one times a power of ten below."""
    if p >= 0.995:
        return "1.00"
    if p == 0.125:
        return "0.125"
    if p >= 0.01:
        return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.1g}"
    e = math.floor(math.log10(p))
    m = round(p / 10 ** e)
    if m == 10:
        m, e = 1, e + 1
    return f"{m} × 10^{e}"


def dns_tables(an, runs):
    """Section 6 of scripts/analyze.py: the bands of the benchmark flows, the DNS flows and all flows."""
    out, _ = an.dns_bands(runs)
    return out


def note6_dns(an, runs, b):
    """Supplementary Note 6, the DNS flows: the pooled ratio r of the split chain to the single network at equal GPU
    time per seed and sigma1 band, W/T/L per seed, and the flows whose outcome changes across the seeds."""
    d = b["DNS"]
    lines = []
    for key, text in BAND10[:3]:
        r = d["split_over_single_x12"][key]
        lines.append(f"   {text:48s} (n = {r['n']}) pooled r per seed " + ", ".join(f"{x:.3f}" for x in r["per_seed"])
                     + "; W/T/L per seed " + ", ".join("/".join(map(str, w)) for w in r["wtl_per_seed"]))
    names = {1: "win", 0: "tie", -1: "loss"}
    for c, row in d["per_flow"].items():
        out = [names[int(o)] for o in st.outcome(np.log(row["r_per_seed"]))]
        if len(set(out)) > 1:
            lines.append(f"   {short(c)} (sigma1 {row['sigma1']:.2f}): r per seed "
                         + ", ".join(f"{x:.3f}" for x in row["r_per_seed"]) + " (" + ", ".join(out) + ")")
    print("\nSupplementary Note 6, the DNS flows | Three seeds by sigma1 band (r: split chain / single network at equal "
          "GPU time)\n" + "\n".join(lines))
    return lines


def table10(an, runs, b):
    """Supplementary Table 9: per DNS flow by sigma1 band, sigma1, N, r per seed and over the three seeds, r per field
    group, WANO as deployed / single network at equal GPU time and the split chain (picked rate) / equal windows
    (1e-3), all over the three seeds; per band the pooled values (pooled_seeds, two-level bootstrap with the band's
    seed) and over all 15 flows."""
    d = b["DNS"]
    plans = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]
    rows = []
    for key, text in BAND10:
        first = True
        if key != "all":
            lo, hi = next((lo, hi) for name, lo, hi in BANDS if name == key)
            for c in sorted((c for c in DNS_FLOWS if lo <= runs.sigma1[c] < hi), key=runs.sigma1.get):
                f = d["per_flow"][c]
                rows.append([text if first else "", short(c), f"{f['sigma1']:.2f}", str(plans[c]["N"]),
                             "/".join(f"{x:.3f}" for x in f["r_per_seed"]), f"{f['r']:.3f}"]
                            + [f"{f['r_' + g]:.3f}" if f["r_" + g] is not None else "" for g in FIELD_GROUPS]
                            + [f"{f['wano_over_single_x12']:.3f}", f"{f['split_over_equal']:.3f}"])
                first = False
        r, w, e = (d[k][key] for k in ("split_over_single_x12", "wano_over_single_x12", "split_over_equal"))
        rows.append([text if first else "", "Pooled", "", "", "/".join(f"{x:.3f}" for x in r["per_seed"]),
                     f"{r['ratio']:.3f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"]
                    + [f"{d['split_over_single_x12_' + g][key]['ratio']:.3f}" for g in FIELD_GROUPS]
                    + [f"{w['ratio']:.3f}", f"{e['ratio']:.3f}"])
    show("Supplementary Table 9 | Results of the 15 DNS flows by sigma1 band (three seeds; r: split chain / single "
         "network at equal GPU time)", ["Band", "Flow", "sigma1", "N", "r per seed", "r, three seeds", "r, velocity",
                                        "r, pressure", "r, theta", "WANO as deployed / single network",
                                        "Split chain / equal windows"], rows, right=(2, 3))
    lines = [f"   sigma1 < 0.8: split chain / WANO's single network {fmt_res(d['split_over_one_network'])} "
             f"(n = {d['split_over_one_network']['n']})",
             f"   WANO as deployed / single network at equal GPU time: sigma1 < 0.8 "
             f"{fmt_res(d['wano_over_single_x12']['sigma1 < 0.8'])}; all 15 {fmt_res(d['wano_over_single_x12']['all'])}",
             f"   split chain / equal windows at 1e-3: the {d['split_over_equal_split_flows']['n']} flows that WANO "
             f"splits {fmt_res(d['split_over_equal_split_flows'])}; all 15 {fmt_res(d['split_over_equal']['all'])}"]
    print("\n".join(lines))
    return rows


def table11(an, runs, b):
    """Supplementary Table 10: per sigma1 band and over all flows, the pooled ratio of the split chain to the single
    network at equal GPU time with its two-level bootstrap interval, W/T/L and the Wilcoxon P, for the 29 benchmark
    flows, the 15 DNS flows and all 44 flows (the bootstrap draws the flows in the order of wano/keys.py, the
    benchmark flows first); and WANO as deployed against the same single network."""
    groups = ("benchmark", "DNS", "all")

    def cell(r):
        return (f"{r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}], {'/'.join(map(str, r['wtl']))}, "
                f"P = {fmt_p11(r['wilcoxon_p'])}")

    rows = []
    for key, label in (("sigma1 < 0.8", "sigma1 < 0.8"), ("0.8 <= sigma1 < 1.2", "0.8 <= sigma1 < 1.2"),
                       ("sigma1 >= 1.2", "sigma1 >= 1.2"), ("all", "All flows")):
        rs = [b[g]["split_over_single_x12"][key] for g in groups]
        rows.append([f"{label} ({', '.join(str(r['n']) for r in rs)})"] + [cell(r) for r in rs])
    for key, label in (("sigma1 < 0.8", "WANO as deployed, sigma1 < 0.8"), ("all", "WANO as deployed, all flows")):
        rs = [b[g]["wano_over_single_x12"][key] for g in groups]
        rows.append([f"{label} ({', '.join(str(r['n']) for r in rs)})"] + [cell(r) for r in rs])
    show("Supplementary Table 10 | Error ratio of the split chain to the single network at equal GPU time by sigma1 "
         "band in the benchmark flows, the DNS flows, and all 44 flows (three seeds)",
         ["sigma1 band (n: benchmark, DNS, all)", "29 benchmark flows", "15 DNS flows", "All 44 flows"], rows)
    holm = [", ".join(fmt_p11(b[g]["split_over_single_x12"][k]["wilcoxon_p_holm"]) for k in
                      ("sigma1 < 0.8", "0.8 <= sigma1 < 1.2", "sigma1 >= 1.2")) for g in groups]
    print(f"   Holm-adjusted P over the three bands: benchmark flows {holm[0]}; DNS flows {holm[1]}; all 44 flows "
          f"{holm[2]}")
    return rows


def main():
    an, runs, table = analysis()
    assert sorted(runs.sigma1) == sorted(FLOWS + DNS_FLOWS)
    table1(runs)
    note1(an, runs, table)
    table2(an, runs)
    spec = importlib.util.spec_from_file_location("wano_supp_table3", HERE / "supp_table3.py")
    t3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t3)
    t3.table3a(an, runs)
    t3.table3b(an, runs)
    t3.table3c(an, runs)
    table3(an, runs)
    _, pooled = table4(an, runs)
    note4(an, runs, pooled)
    table5(an, runs)
    note6()
    b = dns_tables(an, runs)
    note6_dns(an, runs, b)
    table10(an, runs, b)        # Supplementary Table 9
    table11(an, runs, b)        # Supplementary Table 10
    table8(an, runs, table)     # Supplementary Tables 11a and 11b


if __name__ == "__main__":
    main()
