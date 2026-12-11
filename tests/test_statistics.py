"""The statistics of the paper on synthetic errors with known answers, analyze.py on a small synthetic results tree,
and analyze.py on the error table of the paper's runs (data/paper_errors.csv), which must give the paper's numbers."""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO
from wano import statistics as st
from wano.runs import read_error_table, write_error_table


def _errs(scale, n_re=5, rng=None):
    """Test errors of one run: 5 test Re x 3 field groups, all equal to scale (times a little noise)."""
    out = {}
    for i in range(n_re):
        for f in ("velocity", "p", "th"):
            noise = 1.0 if rng is None else float(rng.uniform(0.9, 1.1))
            out[(str(i), f, "interp" if i < 3 else "extrap")] = scale * noise
    return out


def test_compare_known_ratios():
    flows = [f"flow{i}" for i in range(12)]
    base = {c: _errs(1.0) for c in flows}
    meth = {c: _errs(0.5 if i < 8 else (1.01 if i < 10 else 2.0)) for i, c in enumerate(flows)}
    r = st.compare(meth, base, flows)
    expected = math.exp((8 * math.log(0.5) + 2 * math.log(1.01) + 2 * math.log(2.0)) / 12)
    assert r["ratio"] == pytest.approx(expected, rel=1e-12)
    assert r["wtl"] == [8, 2, 2] and r["n"] == 12
    assert r["ci"][0] <= r["ratio"] <= r["ci"][1]
    assert 0 < r["wilcoxon_p"] < 1 and 0 < r["sign_p"] < 1
    assert st.compare(meth, base, flows + ["missing"])["missing"] == ["missing"]
    one = st.flow_log_ratio(meth["flow0"], base["flow0"])
    assert one["log"] == pytest.approx(math.log(0.5)) and (one["n"], one["bad"]) == (15, 0)


def test_errors_and_training_error():
    ev = dict(per_re={str(i): dict(split="train" if i in (1, 3, 5, 7) else ("extrap" if i in (0, 8) else "interp"),
                                   metrics=dict(velocity=dict(mean_rel=0.1 * (i + 1)), p=None, th=dict(mean_rel=0.2)))
                      for i in range(9)})
    e = st.errors(ev)
    assert len(e) == 10 and ("0", "velocity", "extrap") in e and ("2", "th", "interp") in e
    assert st.train_error(ev) == pytest.approx(math.exp(np.mean(np.log([0.2, 0.4, 0.6, 0.8] + [0.2] * 4))))


def test_pooled_seeds_and_sigma1_relation():
    rng = np.random.default_rng(0)
    s1 = np.linspace(0.2, 4.0, 20)
    logr = -0.5 * np.log(s1)[:, None] + 0.01 * rng.standard_normal((20, 3))     # the gain grows with sigma1
    pairs = np.full((20, 3), 15.0)
    r = st.pooled_seeds(logr, logr * pairs, pairs)
    assert r["n"] == 20 and len(r["per_seed"]) == 3 and r["ci"][0] < r["ratio"] < r["ci"][1]
    rel = st.sigma1_relation(logr, s1, pairs, n_boot=500, nperm=2000)
    assert rel["rho"] == pytest.approx(-1.0) and rel["auc"] == 1.0 and rel["loo_accuracy"] == 1.0
    assert s1[logr.mean(1) > 0].max() < rel["logistic_crossing"] < s1[logr.mean(1) < 0].min()
    assert len(rel["rho_per_seed"]) == 3 and rel["crossing_ci"][0] <= rel["logistic_crossing"] <= rel["crossing_ci"][1]
    small = st.pooled_seeds(logr[:8], logr[:8] * pairs[:8], pairs[:8])          # 8 flows: the same bootstrap
    assert small["n"] == 8 and small["ci"][0] < small["ratio"] < small["ci"][1]
    assert st.pooled_seeds(logr[:1], logr[:1] * pairs[:1], pairs[:1])["ci"] == [None, None]     # no interval for 1


def test_holm():
    assert st.holm([0.04, None, 0.01, 0.03]) == pytest.approx([0.06, None, 0.03, 0.06])
    assert st.holm([0.5, float("nan"), 0.9]) == pytest.approx([1.0, None, 1.0])                # monotone step-down


def test_spearman_exact_p():
    """The dynamic program of the exact Spearman P counts every pairing of the ranks: the counts of D against all
    permutations for n = 6 and 7 and every K, and P = 2/n! for a perfect order and min(1, ...) at rho = 0."""
    import itertools
    for n in (6, 7):
        d_max = n * (n * n - 1) // 3
        counts = np.zeros(d_max + 1)
        for perm in itertools.permutations(range(n)):
            counts[sum((i - j) ** 2 for i, j in enumerate(perm))] += 1
        for k in range(d_max + 1):
            assert np.array_equal(st.spearman_tail_counts(n, k), counts[:k + 1]), (n, k)
    x = np.arange(8.0)
    r = st.spearman_exact_p(x, -x ** 3)
    assert (r["rho"], r["D"], r["K"]) == (-1.0, 168, 0) and r["p_two"] == pytest.approx(2 / math.factorial(8))
    assert st.spearman_exact_p([1, 2, 3, 4, 5], [2, 5, 3, 1, 4])["p_two"] == 1.0


def test_crossing_rows_match_logistic_crossing():
    """The row-wise crossing of the bootstrap equals logistic_crossing on each row (ties left out)."""
    rng = np.random.default_rng(3)
    LX = np.log(rng.uniform(0.1, 5.0, (60, 12)))
    O = rng.choice([-1, 0, 1], size=LX.shape, p=[0.4, 0.2, 0.4])
    O[0] = 1                                                                      # no loss: no crossing
    rows = st.crossing_rows(LX, O)
    one = [st.logistic_crossing(LX[i][O[i] != 0], (O[i][O[i] != 0] == 1).astype(float)) if (O[i] != 0).any()
           else float("nan") for i in range(LX.shape[0])]
    assert np.isnan(rows[0]) and np.isfinite(rows).sum() > 20
    assert rows == pytest.approx(np.array(one), rel=1e-9, nan_ok=True)


def test_analyze_on_synthetic_results(tmp_path):
    """analyze.py reads run files and rebuilds its sections; here three flows with fixed errors, and one run with other
    settings than the paper's, which is left out."""
    flows = ["P1_womersley_heat", "T2_eigen_lattice_jerks", "O2_mms_vortex_merger"]
    sig = {"P1_womersley_heat": 0.46, "T2_eigen_lattice_jerks": 3.43, "O2_mms_vortex_merger": 1.18}
    level = {"wano_noguard": 0.5, "single": 1.0, "single_x1.2": 0.9, "equal": 0.8}
    results = tmp_path / "results"
    for c in flows:
        for label, e in level.items():
            for lr in ((1e-3,) if label == "equal" else (1e-3, 2e-3)):
                for seed in (0, 1000003, 2000003):
                    if seed and lr != 1e-3:
                        continue
                    split = {i: "train" if i % 2 else ("extrap" if i in (0, 8) else "interp") for i in range(9)}
                    per_re = {str(i): dict(Re=float(i), split=split[i],
                                           metrics={f: dict(mean_rel=e * (1.5 if lr == 2e-3 else 1.0))
                                                    for f in ("velocity", "p", "th")}) for i in range(9)}
                    meta = dict(flow=c, label=label, lr=lr, seed=seed, plan=dict(sigma1=sig[c]))
                    p = results / c / f"{label}_{lr}_{seed}.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(dict(meta=meta, eval=dict(per_re=per_re))))
                    if c == flows[0] and label == "wano_noguard" and lr == 1e-3 and seed == 0:   # a short demo run
                        per_re = json.loads(json.dumps(per_re))
                        for r in per_re.values():
                            r["metrics"]["velocity"]["mean_rel"] = 50.0
                        p = results / c / f"{label}_{lr}_{seed}_ws50.json"
                        p.write_text(json.dumps(dict(meta=dict(meta, paper_settings=False),
                                                     eval=dict(per_re=per_re))))
    res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "analyze.py"), "--results", str(results),
                          "--export-errors", str(tmp_path / "errors.csv")], check=True, capture_output=True, text=True)
    assert "3 of 29 benchmark flows" in res.stdout and "1 run with other settings left out" in res.stdout
    numbers = json.loads((results / "paper_numbers.json").read_text())
    assert numbers["table1"]["all"]["split_over_single"]["ratio"] == pytest.approx(0.5)
    assert numbers["equal_gpu_time"]["all"]["split_over_single_x12"]["ratio"] == pytest.approx(0.5 / 0.9)
    assert numbers["picks"]["picks"]["wano_noguard"]["P1_womersley_heat"] == 1e-3
    # the exported error table gives the same numbers
    out = tmp_path / "from_table.json"
    subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "analyze.py"), "--errors",
                    str(tmp_path / "errors.csv"), "--out", str(out)], check=True, capture_output=True, text=True)
    assert json.loads(out.read_text()) == numbers


def test_error_table_round_trip(tmp_path):
    """data/paper_errors.csv lists the 1039 runs of scripts/paper_runs.csv and rewrites to itself."""
    table = REPO / "data" / "paper_errors.csv"
    runs = list(read_error_table(table))
    assert len(runs) == 1039 and sum(len(j["eval"]["per_re"]) for j in runs) == 1039 * 9
    assert write_error_table(runs, tmp_path / "again.csv") == 1039
    assert (tmp_path / "again.csv").read_bytes() == table.read_bytes()


def test_analyze_reproduces_the_paper(tmp_path):
    """analyze.py on the errors of the paper's 1039 runs: Table 1 at seed 0 and, as --table1-csv, its source-data table
    over three seeds (byte for byte), equal GPU time,
    the single-network rule, the three seeds with the bootstrap intervals of every band and the sigma1 relation (with
    the t-approximation P of rho and its range with each flow left out in turn), the Holm-adjusted P, the DNS ratios
    and the learning-rate picks of scripts/paper_runs.csv."""
    out = tmp_path / "paper_numbers.json"
    subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "analyze.py"), "--out", str(out), "--table1-csv",
                    str(tmp_path / "Table1.csv")], check=True, capture_output=True, text=True)
    n = json.loads(out.read_text())
    shipped = REPO / "scripts" / "paper" / "source_data" / "Table1.csv"
    with open(tmp_path / "Table1.csv", newline="") as f:
        again = list(csv.DictReader(f))
    assert len(again) == 29 + 4 * 3 and {r["row_type"] for r in again[:29]} == {"flow"}
    with open(shipped, newline="") as f:
        for a, b in zip(csv.DictReader(f), again):          # the same rows; floats to the last bit on another machine
            assert a.keys() == b.keys()
            for k in a:
                try:
                    assert float(a[k]) == pytest.approx(float(b[k]), rel=1e-12), (a["flow"], k)
                except ValueError:
                    assert a[k] == b[k], (a["flow"], k)

    def ratio(r, value, ci=None, wtl=None):
        assert round(r["ratio"], 3) == value
        if ci is not None:
            assert [round(x, 2) for x in r["ci"]] == ci
        if wtl is not None:
            assert r["wtl"] == wtl

    assert (n["picks"]["table_agree"], n["picks"]["table_disagree"]) == (129, 0)
    assert (n["picks"]["table_agree_nocap"], n["picks"]["table_disagree_nocap"]) == (23, 0)
    assert n["picks"]["open_brackets"] == {}
    t1 = n["table1"]
    assert [t1[b]["n"] for b in ("sigma1 < 0.8", "0.8 <= sigma1 < 1.2", "sigma1 >= 1.2", "all")] == [8, 8, 13, 29]
    ratio(t1["all"]["split_over_single"], 0.677, [0.55, 0.82], [22, 1, 6])
    ratio(t1["sigma1 >= 1.2"]["split_over_single"], 0.463, [0.34, 0.62], [13, 0, 0])
    ratio(t1["sigma1 < 0.8"]["equal_over_single"], 0.983, [0.85, 1.19], [4, 1, 3])
    ratio(n["equal_gpu_time"]["sigma1 >= 1.2"]["split_over_single_x12"], 0.438, [0.31, 0.60], [12, 1, 0])
    rule = n["one_network_rule"]
    ratio(rule["one_network_over_split"], 0.678, [0.55, 0.81], [7, 1, 0])
    ratio(rule["wano_over_single_x12"], 0.699, [0.56, 0.86], [16, 1, 12])
    ratio(rule["wano_over_single"], 0.643, [0.51, 0.79], [17, 8, 4])
    seeds = n["three_seeds"]
    bands = seeds["split_over_single_x12"]
    ratio(bands["all"], 0.779, [0.60, 1.00], [17, 0, 12])
    ratio(bands["sigma1 >= 1.2"], 0.447, [0.32, 0.61], [13, 0, 0])
    ratio(bands["sigma1 >= 1.7"], 0.385, [0.27, 0.55], [10, 0, 0])
    ratio(bands["sigma1 < 0.8"], 1.616, [1.35, 2.00], [0, 0, 8])
    ratio(bands["0.8 <= sigma1 < 1.2"], 0.947, [0.80, 1.14], [4, 0, 4])
    assert [round(x, 4) for x in bands["sigma1 < 0.8"]["ci"]] == [1.3540, 2.0043]
    assert [round(x, 4) for x in bands["0.8 <= sigma1 < 1.2"]["ci"]] == [0.7954, 1.1437]
    assert [round(x, 4) for x in bands["sigma1 >= 1.2"]["ci"]] == [0.3225, 0.6096]
    assert [bands[b]["wilcoxon_p_holm"] for b in ("sigma1 < 0.8", "0.8 <= sigma1 < 1.2", "sigma1 >= 1.2")] \
        == pytest.approx([0.015625, 0.546875, 0.000732421875], rel=1e-12)
    assert t1["sigma1 >= 1.2"]["split_over_single"]["wilcoxon_p_holm"] == pytest.approx(0.000732421875, rel=1e-12)
    assert round(t1["sigma1 >= 1.2"]["split_over_equal"]["wilcoxon_p_holm"], 3) == 0.119
    assert n["equal_gpu_time"]["sigma1 >= 1.2"]["split_over_single_x12"]["wilcoxon_p_holm"] \
        == pytest.approx(0.00146484375, rel=1e-12)
    rel = seeds["sigma1_relation"]
    assert rel["n"] == 29
    assert round(rel["rho"], 3) == -0.904 and [round(x, 2) for x in rel["rho_ci"]] == [-0.94, -0.76]
    assert rel["rho_p_t"] == pytest.approx(1.8298e-11, rel=1e-4)         # t approximation, n = 29: P = 1.8e-11
    loo = rel["rho_leave_one_out"]                                         # each flow left out: -0.93 to -0.89
    assert (round(loo["min"], 3), loo["min_without"]) == (-0.925, "P5")
    assert (round(loo["max"], 3), loo["max_without"]) == (-0.893, "S1")
    assert [round(x, 3) for x in rel["rho_per_seed"]] == [-0.894, -0.876, -0.878]
    assert round(rel["rho_other_seeds"], 3) == -0.885
    assert round(rel["auc"], 3) == 0.966 and (rel["loo_correct"], rel["loo_n"]) == (25, 29)
    assert round(rel["logistic_crossing"], 3) == 1.029 and [round(x, 2) for x in rel["crossing_ci"]] == [0.80, 1.24]
    ratio(seeds["split_over_equal"], 0.659, [0.49, 0.82], [22, 1, 6])
    dns = n["dns"]
    assert [round(dns[k]["split_over_single_x12"]["ratio"], 3) for k in
            ("DNS3_vortices_passive", "DNS2_hot_spot", "DNS1_osc_heat")] == [0.678, 0.973, 0.837]
    ratio(dns["pooled"], 1.060, [0.90, 1.24], [7, 0, 8])
    ratio(dns["pooled_split_over_equal"], 1.026, [0.98, 1.08], [5, 3, 7])
