"""The control analyses of scripts/analyze.py: the single network with and without the time cap (section 7), the DNS
flows at three seeds (section 6) and equal windows at the split chain's learning rate in I5 and I6 (section 8).

On the paper's error table (data/paper_errors.csv) every control comparison has its pinned value, and the capped single
network repeats the values of sections 2 to 4 and 6. Taking the 197 control runs out of the table leaves sections 2 to
5 and the seed-0 DNS values unchanged and turns the comparisons that need them into 'pending'. Synthetic control runs
with known answers check the arithmetic, including the learning-rate bracket of the uncapped network when only part
of its grid has been run. The run names, the error-table rows and the bandwidth rule of the uncapped network are
checked as well.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys

import pytest

from conftest import REPO
from wano.keys import DNS_FLOWS
from wano.runs import read_error_table, run_label, run_name, time_bandwidth, write_error_table
from wano.statistics import train_error

TABLE = REPO / "data" / "paper_errors.csv"
RUN_TABLE = REPO / "scripts" / "paper_runs.csv"
BANDS = ("sigma1 < 0.8", "0.8 <= sigma1 < 1.2", "sigma1 >= 1.2", "all")
# the flows where 1.5 kappa_t_hat > 48, so that the cap binds on the time bandwidth of the single network over [0, T]
CAPPED = {"P1_womersley_heat", "P2_womersley_pipe_heat_3d", "P4_stokes_beats", "P5_burgers_breathing_3d",
          "I3_surge_channel_heat_2d", "I7_burgers_stretch_episodes_3d", "T1_lamb_oseen_shuttle", "S1_shear_echo_2d",
          "S4_kelvin_liftup_jerks_3d", "S5_kelvin_multi_orr_2d", "O3_rotating_hills_spinup", "DNS1_osc_heat",
          "DNS5_pulsing_shear_mode", "DNS6_pulsing_shear_spots", "DNS7_pulsing_offset_mode", "DNS8_systolic_shear_spots",
          "DNS9_pulsing_offset_spots"}
# the DNS flows where the cap binds and only the capped single network was trained
CAPPED_ONLY = {"DNS5_pulsing_shear_mode", "DNS6_pulsing_shear_spots", "DNS7_pulsing_offset_mode",
               "DNS8_systolic_shear_spots", "DNS9_pulsing_offset_spots"}
MATCHED = ("I5_pulsed_lattice_switching_2d", "I6_abc_switching_3d")
SEEDS = (0, 1000003, 2000003)
# synthetic control runs: the uncapped network is 0.8 x the capped one (all errors, every rate) in one flow of each
# band and in DNS1, 1.25 x elsewhere; the split chain at the seeds 1000003 and 2000003 of the DNS flows is 0.9 x and
# 1.1 x its seed-0 run (the single networks and equal windows 1 x); equal windows at 2e-3 in I5 and I6 are 0.1 x those
# at 1e-3
UNCAPPED_BETTER = {"P1_womersley_heat", "S5_kelvin_multi_orr_2d", "T1_lamb_oseen_shuttle", "DNS1_osc_heat"}
SEED_FACTOR = {1000003: 0.9, 2000003: 1.1}
N_CONTROL = 197          # control runs in the error table: 77 uncapped single networks, 114 DNS seed runs, 6 equal 2e-3
N_BUDGET = 52            # runs of the fixed 30,000-step check that are not runs of the other sections (section 9)


def is_budget(label) -> bool:
    """A run of the fixed-budget check: a split chain at other steps per window (_ws) or a single network with a steps
    factor other than 1 and 1.2."""
    return "_ws" in label or (label.startswith("single_x") and label not in ("single_x1.2", "single_x1.2_nocap"))


def analyze(out_dir, *args):
    out = out_dir / "numbers.json"
    res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "analyze.py"), "--out", str(out), *args],
                         check=True, capture_output=True, text=True)
    return json.loads(out.read_text()), res.stdout


def scaled(run, factor, **meta):
    j = json.loads(json.dumps(run))
    j["meta"].update(meta)
    for r in j["eval"]["per_re"].values():
        for m in r["metrics"].values():
            if m:
                m["mean_rel"] *= factor
    return j


def is_control(flow, label, lr, seed) -> bool:
    """A control run: a single network without the time cap, a DNS flow at a seed other than 0, or equal windows at a
    learning rate other than 1e-3 (and, taken out with them, the runs of the fixed-budget check)."""
    return (label.endswith("_nocap") or (flow in DNS_FLOWS and int(seed) != 0)
            or (label == "equal" and float(lr) != 1e-3) or is_budget(label))


def base_runs():
    """The runs of the error table without the control runs and the fixed-budget runs."""
    return [j for j in read_error_table(TABLE)
            if not is_control(j["meta"]["flow"], j["meta"]["label"], j["meta"]["lr"], j["meta"]["seed"])]


def base_run_rows():
    """The rows of the run table without the control runs and the fixed-budget runs."""
    with open(RUN_TABLE, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if not (r["no_time_cap"] == "1" or (r["flow"] in DNS_FLOWS and r["seed"] != "0")
                                    or (r["method"] == "equal" and float(r["lr"]) != 1e-3)
                                    or r["window_steps"] != "3000" or r["steps_factor"] not in ("1", "1.2"))]


def write_run_table(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def synthetic_controls(runs):
    """Control runs made from the paper's runs (see the factors above)."""
    out = []
    for j in runs:
        m = j["meta"]
        c, label, lr, seed = m["flow"], m["label"], m["lr"], m["seed"]
        if seed == 0 and c in CAPPED and label in ("single", "single_x1.2"):
            out.append(scaled(j, 0.8 if c in UNCAPPED_BETTER else 1.25, label=label + "_nocap"))
        if seed == 0 and c in DNS_FLOWS and label in ("wano_noguard", "single_x1.2", "equal", "single"):
            for s, f in SEED_FACTOR.items():
                out.append(scaled(j, f if label == "wano_noguard" else 1.0, seed=s))
        if c in MATCHED and label == "equal" and lr == 1e-3:
            out.append(scaled(j, 0.1, lr=2e-3))
    return out


@pytest.fixture(scope="module")
def paper(tmp_path_factory):
    return analyze(tmp_path_factory.mktemp("paper"))


@pytest.fixture(scope="module")
def base_tables(tmp_path_factory):
    """The error table and the run table without the control runs."""
    work = tmp_path_factory.mktemp("base_tables")
    write_error_table(base_runs(), work / "errors.csv")
    write_run_table(work / "runs.csv", base_run_rows())
    return work / "errors.csv", work / "runs.csv"


@pytest.fixture(scope="module")
def base(tmp_path_factory, base_tables):
    errors, runs = base_tables
    return analyze(tmp_path_factory.mktemp("base"), "--errors", str(errors), "--table", str(runs))


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory, base_tables):
    work = tmp_path_factory.mktemp("synthetic")
    runs = base_runs()
    write_error_table(runs + synthetic_controls(runs), work / "errors.csv")
    return analyze(work, "--errors", str(work / "errors.csv"), "--table", str(base_tables[1]))


def test_names_and_bandwidth_rule():
    assert run_label("single", True, 1.0, False) == "single_nocap"
    assert run_label("single", True, 1.2, False) == "single_x1.2_nocap"
    assert run_name("single", True, 1.2, 1e-3, 0, False) == "single_x1.2_nocap_lr1e-3_seed0"
    assert [run_name(*a) for a in (("single", True, 1.2, 1e-3, 0), ("wano", False, 1.0, 2e-3, 1000003))] == \
        ["single_x1.2_lr1e-3_seed0", "wano_noguard_lr2e-3_seed1000003"]                 # with the time cap: no suffix
    kt = {p.stem: json.loads(p.read_text())["kappa_t_hat"] for p in (REPO / "data" / "scales").glob("*.json")}
    assert {k for k, v in kt.items() if time_bandwidth(v, time_cap=False) > time_bandwidth(v)} == CAPPED
    assert all(time_bandwidth(v) == min(max(1.5 * v, 1.0), 48.0) for v in kt.values())
    assert all(time_bandwidth(v, n, False) == time_bandwidth(v, n) for v in kt.values() for n in (4, 20))


def test_error_table_keeps_its_rows_when_runs_are_added(tmp_path):
    """Adding runs to the error table inserts their rows and leaves the other rows byte for byte as they were: the table
    without the control runs, with synthetic control runs added and with the control runs added (the shipped table)."""
    runs = base_runs()
    write_error_table(runs, tmp_path / "base.csv")
    extra = synthetic_controls(runs)
    write_error_table(runs + extra, tmp_path / "more.csv")
    keys = {(j["meta"]["flow"], j["meta"]["label"], repr(j["meta"]["lr"]), str(j["meta"]["seed"])) for j in runs}
    for path, n_extra in ((tmp_path / "more.csv", len(extra)), (TABLE, N_CONTROL + N_BUDGET)):
        lines = path.read_text().splitlines(keepends=True)
        kept = [lines[0]] + [line for line in lines[1:] if tuple(line.split(",")[:4]) in keys]
        assert "".join(kept).encode() == (tmp_path / "base.csv").read_bytes()
        assert len(lines) - len(kept) == 9 * n_extra
        assert {j["meta"]["label"] for j in read_error_table(path)} >= {"single_nocap", "single_x1.2_nocap"}


def test_capped_baseline_gives_the_papers_values(paper):
    """With the capped single network the time-cap section repeats sections 2 to 4 and 6."""
    n, _ = paper
    tc = n["time_cap"]
    assert set(tc["flows"]) == CAPPED
    assert all(r["sigma_t_capped"] == 48.0 and r["sigma_t_uncapped"] > 48.0 for r in tc["flows"].values())
    assert all(tc["flows"][c]["single_x1.2"]["better"] is None and not tc["flows"][c]["single_x1.2"]["uncapped_rates"]
               for c in CAPPED_ONLY)
    for band in BANDS:
        assert tc["split_over_single_x12"]["capped"][band] == n["equal_gpu_time"][band]["split_over_single_x12"]
        assert tc["split_over_single"]["capped"][band] == n["equal_gpu_time"][band]["split_over_single"]
        assert tc["table1_split_over_single"]["capped"][band] == n["table1"][band]["split_over_single"]
        assert tc["table1_equal_over_single"]["capped"][band] == n["table1"][band]["equal_over_single"]
    for k in ("ratio", "ci", "wtl"):
        assert tc["wano_over_single_x12"]["capped"]["all"][k] == n["one_network_rule"]["wano_over_single_x12"][k]
        assert tc["wano_over_single"]["capped"]["all"][k] == n["one_network_rule"]["wano_over_single"][k]
    assert tc["dns"]["pooled"]["capped"] == n["dns"]["pooled"]
    assert tc["dns"]["DNS1_osc_heat"]["capped"]["ratio"] == n["dns"]["DNS1_osc_heat"]["split_over_single_x12"][
        "ratio"]


def test_pending_runs_are_reported(base):
    """Without the control runs every comparison that needs them is reported as pending."""
    n, text = base
    tc, dns, mr = n["time_cap"], n["dns"]["three_seeds"], n["matched_rate"]
    assert all(r["single_x1.2"]["better"] is None for r in tc["flows"].values())
    assert tc["split_over_single_x12"]["better_of"]["all"] is None and "better of pending" in text
    assert dns["split_over_single_x12"]["pooled"] is None and "pooled over 15: pending" in text
    assert all(mr[c]["equal_over_split_seed_mean"] is None for c in MATCHED) and "/ split pending" in text
    assert round(n["dns"]["pooled"]["ratio"], 3) == 1.060
    bands = n["dns"]["bands"]
    assert all(bands["DNS"]["split_over_single_x12"][b] is None for b in BANDS)
    assert bands["benchmark"]["split_over_single_x12"]["all"]["n"] == 29
    assert len(n["fixed_budget"]["pending"]) == 26 and "9. Fixed budget" in text      # all but S4, I5 and P3


def test_control_runs_leave_the_papers_sections(base, paper):
    """The control runs leave sections 2 to 5 and the seed-0 DNS values as they are without them."""
    (nb, tb), (n, t) = base, paper
    assert tb.split("\n2. ")[1].split("\n6. ")[0] == t.split("\n2. ")[1].split("\n6. ")[0]
    for key in ("table1", "equal_gpu_time", "one_network_rule", "three_seeds"):
        assert nb[key] == n[key]
    for key in DNS_FLOWS + ("pooled", "pooled_split_over_equal"):
        assert nb["dns"][key] == n["dns"][key]
    assert (n["picks"]["table_agree"], n["picks"]["table_disagree"]) == (129, 0)
    assert (n["picks"]["table_agree_nocap"], n["picks"]["table_disagree_nocap"]) == (23, 0)


def test_control_values(paper):
    """The values of the control runs (sections 6 to 8)."""
    n, text = paper
    tc, d, mr = n["time_cap"], n["dns"]["three_seeds"], n["matched_rate"]
    uncapped = {(c, k) for c, r in tc["flows"].items() for k, q in r.items()
                if isinstance(q, dict) and q["better"] == "uncapped"}
    assert uncapped == {("I3_surge_channel_heat_2d", "single_x1.2"), ("I7_burgers_stretch_episodes_3d", "single_x1.2"),
                        ("P4_stokes_beats", "single_lr1e-3"), ("S4_kelvin_liftup_jerks_3d", "single_lr1e-3"),
                        ("DNS1_osc_heat", "single_x1.2")}
    assert round(tc["flows"]["DNS1_osc_heat"]["single_x1.2"]["uncapped_over_capped"], 3) == 2.247
    assert [round(tc[k]["better_of"]["all"]["ratio"], 3) for k in
            ("split_over_single_x12", "split_over_single", "wano_over_single_x12", "wano_over_single",
             "table1_equal_over_single", "table1_split_over_single")] == [0.777, 0.714, 0.700, 0.643, 0.818, 0.679]
    assert round(tc["split_over_single_x12"]["better_of"]["sigma1 >= 1.2"]["ratio"], 3) == 0.438
    assert round(tc["dns"]["DNS1_osc_heat"]["capped"]["ratio"], 3) == 0.837
    assert round(tc["dns"]["DNS1_osc_heat"]["better_of"]["ratio"], 3) == 0.372
    assert tc["dns"]["pooled"]["better_of"] is None and set(tc["dns"]["pending"]) == CAPPED_ONLY
    assert round(tc["dns"]["pooled"]["capped"]["ratio"], 3) == 1.060
    r = d["split_over_single_x12"]
    assert [round(r["flows"][c]["ratio"], 3) for c in DNS_FLOWS] == [0.707, 0.858, 0.662, 1.284, 1.585, 1.080, 1.676,
                                                                    1.100, 1.255, 0.853, 1.730, 0.664, 1.245, 0.910,
                                                                    0.723]
    assert round(r["pooled"]["ratio"], 3) == 1.042 and [round(x, 2) for x in r["pooled"]["ci"]] == [0.88, 1.23]
    assert r["pooled"]["wtl"] == [7, 0, 8] and r["pooled"]["wtl_per_seed"] == [[7, 0, 8], [5, 1, 9], [7, 0, 8]]
    r = d["split_over_equal"]
    assert [round(r["flows"][c]["ratio"], 3) for c in DNS_FLOWS] == [0.930, 0.954, 1.109, 1.126, 1.042, 0.886, 0.870,
                                                                    1.026, 0.873, 1.005, 1.073, 1.004, 0.807, 0.858,
                                                                    0.593]
    assert round(r["pooled"]["ratio"], 3) == 0.943 and r["pooled"]["wtl"] == [8, 2, 5]
    # Supplementary Tables 9 and 10: r and WANO as deployed by sigma1 band
    b = n["dns"]["bands"]

    def cell(x):
        return f"{x['ratio']:.3f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] {'/'.join(map(str, x['wtl']))}"

    assert [cell(b["DNS"]["split_over_single_x12"][k]) for k in BANDS] == [
        "1.311 [1.15, 1.52] 0/0/6", "0.971 [0.71, 1.36] 3/0/2", "0.788 [0.68, 0.90] 4/0/0", "1.042 [0.88, 1.23] 7/0/8"]
    assert [cell(b["all"]["split_over_single_x12"][k]) for k in BANDS] == [
        "1.471 [1.30, 1.70] 0/0/14", "0.957 [0.81, 1.14] 7/0/6", "0.509 [0.38, 0.66] 17/0/0", "0.862 [0.72, 1.02] 24/0/20"]
    assert [cell(b["DNS"]["wano_over_single_x12"][k]) for k in ("sigma1 < 0.8", "all")] == [
        "1.047 [0.99, 1.10] 1/0/5", "0.951 [0.84, 1.09] 8/0/7"]
    assert [cell(b["all"]["wano_over_single_x12"][k]) for k in ("sigma1 < 0.8", "all")] == [
        "1.082 [1.04, 1.13] 2/0/12", "0.782 [0.67, 0.90] 26/0/18"]
    assert cell(b["DNS"]["split_over_one_network"]) == "1.252 [1.11, 1.42] 0/1/5"
    assert cell(b["DNS"]["split_over_equal_split_flows"]) == "0.927 [0.83, 1.01] 5/2/2"
    assert [round(b["DNS"]["split_over_single_x12"][k]["wilcoxon_p_holm"], 4) for k in BANDS[:3]] == [0.0938, 1.0, 0.25]
    assert [round(mr[c]["equal_over_split_seed_mean"], 3) for c in MATCHED] == [32.282, 8.894]
    assert [round(mr[MATCHED[0]]["seeds"][str(s)]["equal_over_split"], 3) for s in SEEDS] == [18.267, 26.524, 69.435]
    assert [round(mr[MATCHED[1]]["seeds"][str(s)]["equal_over_split"], 3) for s in SEEDS] == [8.372, 10.386, 8.090]
    after = text.split("\n6. ")[1]
    assert "open bracket (" not in text and "pending" not in after.split("\n7. ")[0]
    # in sections 7 to 9 only the uncapped network and the better-of single network of DNS5-DNS9 are pending
    pend = [line.strip() for line in after.split("\n") if "pending" in line]
    assert pend.count("single x1.2  pick 2e-3 capped; uncapped pending") == 5
    assert sorted(line.split()[0] for line in pend if "better of pending" in line and "DNS" in line) == \
        ["DNS5", "DNS6", "DNS7", "DNS8", "DNS9"]
    assert len(pend) == 5 + 5 + 1 and pend[-1] == "pooled over 15: better of pending"


def test_time_cap_runs(paper):
    """Every uncapped pick is one of the uncapped rates with its bracket closed, the better-of choice follows the
    training-Re error, and every comparison has its better-of value."""
    n, _ = paper
    tc = n["time_cap"]
    for c, r in tc["flows"].items():
        for k in ("single", "single_x1.2", "single_lr1e-3"):
            if k not in r or c in CAPPED_ONLY:
                continue
            q = r[k]
            assert q["lr_uncapped"] in q["uncapped_rates"] and q["uncapped_over_capped"] > 0
            assert q["better"] == ("uncapped" if q["train_error_uncapped"] < q["train_error_capped"] else "capped")
            assert q["bracket"] == (None if k == "single_lr1e-3" else "closed") and not q["bracket_missing"]
    for key in ("split_over_single_x12", "split_over_single", "wano_over_single_x12", "wano_over_single",
                "wano_better_one_over_single_x12", "wano_better_one_over_single", "table1_equal_over_single",
                "table1_split_over_single"):
        assert all(tc[key]["better_of"][b] for b in BANDS) and not tc[key]["pending"]
    assert tc["dns"]["DNS1_osc_heat"]["better_of"] and tc["dns"]["pooled"]["better_of"] is None


def test_dns_seed_runs(paper):
    n, _ = paper
    d = n["dns"]["three_seeds"]
    assert d["split_over_single_x12"]["pending"] == d["split_over_equal"]["pending"] == []
    for key in ("split_over_single_x12", "split_over_equal"):
        r = d[key]
        assert set(r["flows"]) == set(DNS_FLOWS) and r["pooled"]["n"] == 15
        assert r["pooled"]["ci"][0] <= r["pooled"]["ratio"] <= r["pooled"]["ci"][1]
    assert d["split_over_single_x12"]["pooled"]["per_seed"][0] == pytest.approx(n["dns"]["pooled"]["ratio"],
                                                                                   rel=1e-12)


def test_matched_rate_runs(paper):
    n, _ = paper
    mr = n["matched_rate"]
    for c in MATCHED:
        assert mr[c]["lr"] == 2e-3 and all(mr[c]["seeds"][str(s)]["equal_over_split"] > 0 for s in SEEDS)


def test_time_cap_on_synthetic_runs(synthetic, base):
    n, text = synthetic
    p = base[0]
    tc, tp = n["time_cap"], p["time_cap"]
    for c, r in tc["flows"].items():
        f = 0.8 if c in UNCAPPED_BETTER else 1.25
        for k, q in r.items():
            if not isinstance(q, dict):
                continue
            assert q["better"] == ("uncapped" if f < 1 else "capped"), (c, k)
            assert q["uncapped_over_capped"] == pytest.approx(f, rel=1e-12)
            assert q["lr_uncapped"] == q["lr_capped"]
            assert q["bracket"] == (None if k == "single_lr1e-3" else "closed")
    # WANO as deployed trains the capped single network (sigma1 < 0.8), so against the better-of baseline it moves like
    # the split chain: by 1 / 0.8 in the flows where the uncapped network is better, P1 among them
    for key in ("split_over_single_x12", "split_over_single", "wano_over_single_x12", "wano_over_single",
                "table1_split_over_single", "table1_equal_over_single"):
        assert tc[key]["pending"] == []
        for band in BANDS:
            cap, best = tc[key]["capped"][band], tc[key]["better_of"][band]
            assert cap == tp[key]["capped"][band]                   # the capped baseline does not move
            for c, v in cap["per_flow"].items():
                assert best["per_flow"][c] == pytest.approx(v / (0.8 if c in UNCAPPED_BETTER else 1.0), rel=1e-12)
            assert best["n"] == cap["n"] and best["ratio"] > cap["ratio"]   # every band holds a flow of each kind
    low = tc["wano_over_single"]["better_of"]["sigma1 < 0.8"]["per_flow"]
    assert low["P1_womersley_heat"] == pytest.approx(1.25, rel=1e-12)
    assert all(v == 1.0 for c, v in low.items() if c != "P1_womersley_heat")
    # WANO with the better-of single network: there WANO's single network is the better-of single network itself
    for key in ("wano_better_one_over_single", "wano_better_one_over_single_x12"):
        assert tc[key]["capped"] is None and tc[key]["pending"] == []
    low = tc["wano_better_one_over_single"]["better_of"]["sigma1 < 0.8"]
    assert low["ratio"] == 1.0 and low["wtl"] == [0, low["n"], 0]
    assert tc["dns"]["DNS1_osc_heat"]["better_of"]["ratio"] == pytest.approx(
        tc["dns"]["DNS1_osc_heat"]["capped"]["ratio"] / 0.8, rel=1e-12)
    sec7 = text.split("\n7. ")[1].split("\n8. ")[0]
    assert "pending" not in sec7 and ": open bracket (" not in sec7
    assert n["picks"]["open_brackets"] == {}


def partial_grid_runs(runs):
    """Uncapped runs over part of the learning-rate grid: T1 single x1.2 at 5e-4 (1 x the capped run) and 1e-3 (0.8 x),
    a pick at the upper edge of its runs with 2e-3 not run; I3 single at 4e-3 (1 x) and 8e-3 (half the training-Re
    error of the capped pick), a pick at the end of the grid; S1 single x1.2 at its three capped rates (1.25 x)."""
    out = []
    at = {(j["meta"]["flow"], j["meta"]["label"], j["meta"]["lr"]): j for j in runs if j["meta"]["seed"] == 0}
    i3 = "I3_surge_channel_heat_2d"
    f8 = 0.5 * train_error(at[(i3, "single", 4e-3)]["eval"]) / train_error(at[(i3, "single", 8e-3)]["eval"])
    for c, label, lr, f in (("T1_lamb_oseen_shuttle", "single_x1.2", 5e-4, 1.0),
                            ("T1_lamb_oseen_shuttle", "single_x1.2", 1e-3, 0.8),
                            (i3, "single", 4e-3, 1.0), (i3, "single", 8e-3, f8),
                            *(("S1_shear_echo_2d", "single_x1.2", lr, 1.25) for lr in (1e-3, 2e-3, 4e-3))):
        out.append(scaled(at[(c, label, lr)], f, label=label + "_nocap"))
    return out


def run_table_with_time_cap(path, extra):
    """The run table without the control runs (no_time_cap 0 in every row) and rows of the uncapped network: extra =
    [(flow, steps_factor, lr, pick)]."""
    rows = base_run_rows()
    for c, fac, lr, pick in extra:
        rows.append(dict(flow=c, method="single", no_guard="0", steps_factor=fac, lr=repr(lr), seed="0", pick=str(pick),
                         steps="0", no_time_cap="1"))
    write_run_table(path, rows)


def test_open_bracket_of_the_uncapped_pick(tmp_path, base_tables):
    """With part of the uncapped learning-rate grid (on the table without the control runs), a pick at the edge of its
    runs is an open bracket and every better-of comparison that holds the flow is pending; the end of the grid closes a
    bracket, and so does the pick of the run table, whose uncapped rows are checked against the uncapped picks and leave
    the paper's 93 picks alone."""
    runs = base_runs()
    write_error_table(runs + partial_grid_runs(runs), tmp_path / "errors.csv")
    n, text = analyze(tmp_path, "--errors", str(tmp_path / "errors.csv"), "--table", str(base_tables[1]))
    tc = n["time_cap"]
    t1, i3, s1 = (tc["flows"][c] for c in ("T1_lamb_oseen_shuttle", "I3_surge_channel_heat_2d", "S1_shear_echo_2d"))
    q = t1["single_x1.2"]
    assert (q["lr_uncapped"], q["bracket"], q["bracket_missing"], q["better"]) == (1e-3, "open", [2e-3], None)
    assert q["uncapped_over_capped"] is None and t1["single"]["bracket"] is None      # no uncapped run there
    assert "pick 1e-3 capped, 1e-3 uncapped (of 5e-4 1e-3): open bracket (2e-3 not run); better of pending" in text
    assert "T1_lamb_oseen_shuttle" in tc["split_over_single_x12"]["pending"]
    assert tc["split_over_single_x12"]["better_of"]["sigma1 >= 1.2"] is None
    q = i3["single"]
    assert (q["lr_uncapped"], q["bracket"], q["better"]) == (8e-3, "closed", "uncapped")
    q = s1["single_x1.2"]
    assert (q["lr_uncapped"], q["bracket"], q["better"]) == (2e-3, "closed", "capped")
    assert q["uncapped_over_capped"] == pytest.approx(1.25, rel=1e-12)
    assert n["picks"]["open_brackets"] == {"single_x1.2_nocap T1": ["2e-3"]}
    assert (n["picks"]["table_agree"], n["picks"]["table_disagree"]) == (129, 0)

    # the run table with the column no_time_cap: T1's pick confirmed (bracket closed), I3's row names another pick
    run_table = tmp_path / "runs.csv"
    run_table_with_time_cap(run_table, [("T1_lamb_oseen_shuttle", "1.2", 5e-4, 0),
                                        ("T1_lamb_oseen_shuttle", "1.2", 1e-3, 1),
                                        ("I3_surge_channel_heat_2d", "1", 4e-3, 1),
                                        ("I3_surge_channel_heat_2d", "1", 8e-3, 0)])
    (tmp_path / "t").mkdir()
    m, text = analyze(tmp_path / "t", "--errors", str(tmp_path / "errors.csv"), "--table", str(run_table))
    p = m["picks"]
    assert (p["table_agree"], p["table_disagree"], p["table_agree_nocap"], p["table_disagree_nocap"]) == (129, 0, 1, 1)
    assert p["open_brackets"] == {}
    assert "single networks without the time cap: 1 equal, 1 different" in text
    assert (p["table_agree"], p["table_disagree"]) == (129, 0)
    q = m["time_cap"]["flows"]["T1_lamb_oseen_shuttle"]["single_x1.2"]
    assert (q["bracket"], q["better"]) == ("closed", "uncapped")
    assert q["uncapped_over_capped"] == pytest.approx(0.8, rel=1e-12)
    assert m["time_cap"]["flows"]["I3_surge_channel_heat_2d"]["single"]["lr_uncapped"] == 8e-3


def test_dns_seeds_on_synthetic_runs(synthetic):
    n, text = synthetic
    d = n["dns"]["three_seeds"]
    f = (0.9 * 1.1) ** (1 / 3)
    for key, seed0 in (("split_over_single_x12", "split_over_single_x12"), ("split_over_equal", None)):
        r = d[key]
        assert r["pending"] == [] and r["pooled"]["n"] == 15
        for c in DNS_FLOWS:
            q = r["flows"][c]
            base = q["per_seed"][0]
            if seed0:                                            # the seed-0 ratio of section 6 (picked rates)
                assert base == pytest.approx(n["dns"][c][seed0]["ratio"], rel=1e-12)
            assert q["per_seed"][1:] == pytest.approx([base * 0.9, base * 1.1], rel=1e-12)
            assert q["ratio"] == pytest.approx(base * f, rel=1e-12)
        assert r["pooled"]["ci"][0] <= r["pooled"]["ratio"] <= r["pooled"]["ci"][1]
    assert d["split_over_single_x12"]["pooled"]["per_seed"][0] == pytest.approx(n["dns"]["pooled"]["ratio"],
                                                                                   rel=1e-12)


def test_matched_rate_on_synthetic_runs(synthetic, tmp_path):
    n, _ = synthetic
    for c in MATCHED:
        r = n["matched_rate"][c]
        assert r["lr"] == 2e-3
        for s in SEEDS:
            q = r["seeds"][str(s)]
            assert q["equal_over_split"] == pytest.approx(0.1 * q["equal_1e3_over_split"], rel=1e-12)
            assert q["diverged"] == dict(equal=None, equal_1e3=None, split=None)       # the table omits it
        assert r["equal_over_split_seed_mean"] == pytest.approx(0.1 * r["equal_1e3_over_split_seed_mean"], rel=1e-12)
    # run files record divergence: I5 and I6 as run files, one network diverged in the equal windows at 2e-3
    runs = base_runs()
    results = tmp_path / "results"
    for i, j in enumerate(j for j in runs + synthetic_controls(runs) if j["meta"]["flow"] in MATCHED):
        m = j["meta"]
        m["diverged_models"] = int(m["flow"] == MATCHED[0] and m["label"] == "equal" and m["lr"] == 2e-3
                                   and m["seed"] == 2000003)
        p = results / m["flow"] / f"run{i}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(j))
    m, text = analyze(tmp_path, "--results", str(results))
    assert m["matched_rate"][MATCHED[0]]["seeds"]["2000003"]["diverged"] == dict(equal=1, equal_1e3=0, split=0)
    assert m["matched_rate"][MATCHED[1]]["seeds"]["0"]["diverged"] == dict(equal=0, equal_1e3=0, split=0)
    assert "seed 2000003: equal 2e-3 / split" in text and "diverged 1 | 0 | 0" in text
    assert math.isclose(m["matched_rate"][MATCHED[0]]["equal_over_split_seed_mean"],
                        n["matched_rate"][MATCHED[0]]["equal_over_split_seed_mean"], rel_tol=1e-12)


def test_three_seed_tables_exact_p_and_fixed_budget(paper):
    """The runs at the seeds 1000003 and 2000003 at learning rate 1e-3 and at the same steps, and the fixed-budget runs:
    Table 1 over three seeds with its Holm adjustment (section 2), WANO as deployed over three seeds (section 4), the
    exact permutation P of rho and of the leave-one-out sign test (section 5), and the fixed 30,000-step check
    (section 9), as the paper prints them."""
    n, text = paper

    def cell(r, digits=2):
        return f"{r['ratio']:.{digits}f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}], {'/'.join(map(str, r['wtl']))}"

    t1 = n["table1_three_seeds"]
    cols = ("equal_over_single", "split_over_equal", "split_over_single")
    assert [cell(t1["sigma1 < 0.8"][k]) for k in cols] == ["1.03 [0.90, 1.22], 4/0/4", "1.12 [0.97, 1.27], 2/0/6",
                                                          "1.16 [0.98, 1.42], 2/0/6"]
    assert [cell(t1["0.8 <= sigma1 < 1.2"][k]) for k in cols] == ["1.24 [0.73, 3.26], 5/0/3", "0.63 [0.24, 1.03], 4/1/3",
                                                                 "0.78 [0.70, 0.91], 7/0/1"]
    assert [cell(t1["sigma1 >= 1.2"][k]) for k in cols] == ["0.63 [0.42, 0.96], 10/0/3", "0.73 [0.53, 0.92], 9/1/3",
                                                           "0.46 [0.35, 0.60], 13/0/0"]
    assert [cell(t1["all"][k]) for k in cols] == ["0.87 [0.65, 1.23], 19/0/10", "0.79 [0.58, 0.98], 15/2/12",
                                                 "0.68 [0.56, 0.83], 22/0/7"]
    assert [round(t1[b][k]["wilcoxon_p"], 3) for b in ("sigma1 < 0.8", "sigma1 >= 1.2", "all") for k in cols] == \
        [0.945, 0.078, 0.148, 0.021, 0.027, 0.0, 0.041, 0.198, 0.001]
    assert [round(t1["sigma1 >= 1.2"][k]["wilcoxon_p_holm"], 4) for k in cols] == [0.0645, 0.0798, 0.0007]
    rs = n["one_network_rule_three_seeds"]
    assert cell(rs["wano_over_single_x12"]["all"]) == "0.70 [0.56, 0.86], 18/0/11"
    assert round(rs["wano_over_single_x12"]["all"]["wilcoxon_p"], 3) == 0.011
    assert cell(rs["wano_over_single"]["all"]) == "0.65 [0.52, 0.79], 17/9/3"
    assert cell(rs["wano_over_single"]["sigma1 >= 1.2"]) == "0.41 [0.29, 0.56], 13/0/0"
    assert cell(rs["split_over_one_network"]) == "1.45 [1.23, 1.79], 0/1/7"
    rel = n["three_seeds"]["sigma1_relation"]
    assert rel["rho_p_method"] == "exact" and f"{rel['rho_p_two']:.1e}" == "1.5e-10"
    assert rel["rho_p_two"] == pytest.approx(2 * 647094886279359820000 / math.factorial(29), rel=1e-12)
    assert (rel["loo_p_hits"], rel["loo_p_arrangements"]) == (9360, 51895935) and f"{rel['loo_perm_p']:.1e}" == "1.8e-04"
    assert [f"{x:.2f}" for x in rel["loo_thresholds"]] == ["1.14", "1.17"]
    fb = n["fixed_budget"]
    assert fb["n"] == 29 and f"{fb['rho']:.2f}" == "-0.83" and fb["rho_p_method"] == "exact"
    assert f"{fb['rho_p_two']:.1e}" == "6.7e-08"
    high = fb["bands"]["sigma1 >= 1.2"]
    assert (f"{high['ratio']:.2f}", high["wtl"]) == ("0.49", [13, 0, 0])
    assert {c: r["window_steps"] for c, r in fb["flows"].items() if r["window_steps"] != 3000} and \
        all(r["present"] for r in fb["flows"].values())
    assert "9. Fixed budget" in text and "exact permutation P 1.80e-04 = 9,360/51,895,935" in text
