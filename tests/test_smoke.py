"""A 20-step CPU run of every method on one small flow (S1, sigma1 0.11, N = 4: 4 windows of 5 steps, or a single
network of 20 steps, 24 at equal GPU time; the single network also without the time cap, which binds in S1),
evaluated on a reduced evaluation set; rebuilding a run from its folder; the command-line scripts."""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

import wano.evaluate as ev
from conftest import REPO
from wano.cases import CASES
from wano.keys import DNS_FLOWS
from wano.chain import load_run, run_method
from wano.planner import make_plan
from wano.statistics import errors, train_error
from wano.trainer import TrainConfig

FLOW = "S1_shear_echo_2d"
SMALL = dict(pool_data=2048, pool_pde=2048, pool_bc=1024, n_data=256, n_pde=256, n_bc=256, log_every=1)
CPU = torch.device("cpu")
# (method, guard, steps factor, time cap) -> (what is trained, number of windows, total steps) on S1 with 5 steps per
# window
CONFIGS = {("wano", True, 1.0, True): ("one network", 1, 20), ("wano", False, 1.0, True): ("window chain", 4, 20),
           ("single", True, 1.0, True): ("one network", 1, 20), ("single", True, 1.2, True): ("one network", 1, 24),
           ("equal", True, 1.0, True): ("window chain", 4, 20), ("single", True, 1.0, False): ("one network", 1, 20)}


@pytest.fixture(scope="module")
def plan():
    return make_plan(CASES[FLOW])


@pytest.fixture()
def small_eval(monkeypatch):
    """A reduced evaluation set (256 points x 6 times) so that the smoke runs evaluate in seconds."""
    def eval_points(case):
        from wano.sampling import interior_sobol
        return interior_sobol(case, 256, seed=12345), np.linspace(0.0, case.T, 6)
    monkeypatch.setattr(ev, "eval_points", eval_points)


@pytest.mark.parametrize("config", list(CONFIGS),
                         ids=lambda c: f"{c[0]}-guard{int(c[1])}-x{c[2]:g}" + ("" if c[3] else "-nocap"))
def test_method_runs(config, plan, small_eval, tmp_path):
    method, guard, factor, time_cap = config
    trained, n_windows, steps = CONFIGS[config]
    case = CASES[FLOW]
    run = run_method(case, method, TrainConfig(**SMALL), tmp_path / "runs", CPU, guard=guard, steps_factor=factor,
                     window_steps=5, plan=plan, time_cap=time_cap)
    m = run.meta
    assert (m["trained"], m["n_windows"], m["steps_total"], m["diverged_models"]) == (trained, n_windows, steps, 0)
    assert m["time_cap"] is time_cap and m["label"].endswith("_nocap") is not time_cap
    if trained == "one network":                       # S1: 1.5 kappa_t_hat = 85.8, capped at 48 unless uncapped
        assert m["sigmas"]["t"] == (48.0 if time_cap else 1.5 * plan.scales["kappa_t_hat"])
    expected = [0.0, case.T]
    if trained == "window chain":
        expected = plan.edges if method == "wano" else plan.equal_edges
    assert m["edges"] == expected
    assert m["paper_settings"] is False and "_ws5_cfg" in m["name"]          # 5 steps per window, small pools
    for w in m["windows"]:
        assert all(np.isfinite(v) for v in w["final"].values())
    out = ev.evaluate_run(case, run.windows, tmp_path / "cache")
    e = errors(out)
    assert len(e) == 10 and all(np.isfinite(v) and v > 0 for v in e.values())     # p = 0 in S1: 5 Re x 2 groups
    assert np.isfinite(train_error(out))


def test_rebuilt_run_predicts_the_same(plan, tmp_path):
    case = CASES[FLOW]
    run = run_method(case, "wano", TrainConfig(**SMALL), tmp_path / "runs", CPU, guard=False, window_steps=5, plan=plan)
    again = load_run(case, tmp_path / "runs" / FLOW / run.meta["name"], CPU)
    X = [np.random.default_rng(0).uniform(lo, hi, 64) for lo, hi in case.domain]
    ts = np.linspace(0.0, case.T, 9)
    Re = case.re_list[2]
    assert np.array_equal(ev.predict(run.windows, X, ts, Re), ev.predict(again.windows, X, ts, Re))


def test_train_script(tmp_path):
    """scripts/train.py end to end (without the evaluation, which takes minutes on a CPU); settings other than the
    paper's are part of the run name; with the default log interval of 100 steps, each window of 2 steps logs its last
    step and the run file is strict JSON; flags that do not apply to a method are refused."""
    cmd = [sys.executable, "-B", str(REPO / "scripts" / "train.py"), "--flow", FLOW, "--method", "equal", "--device",
           "cpu", "--threads", "1", "--window-steps", "2", "--no-eval", "--results", str(tmp_path / "results"),
           "--runs", str(tmp_path / "runs")] + [f"--config={k}={v}" for k, v in SMALL.items() if k != "log_every"]
    subprocess.run(cmd, check=True, capture_output=True)
    files = list((tmp_path / "results" / FLOW).glob("equal_lr1e-3_seed0_ws2_cfg*.json"))
    assert len(files) == 1
    out = json.loads(files[0].read_text(), parse_constant=lambda c: pytest.fail(f"{c} in the run file"))
    assert out["meta"]["steps_total"] == 8 and out["meta"]["n_windows"] == 4 and out["meta"]["paper_settings"] is False
    for k, w in enumerate(out["meta"]["windows"]):
        with open(tmp_path / "runs" / FLOW / out["meta"]["name"] / f"train_window_{k}.csv", newline="") as fh:
            assert [r["step"] for r in csv.DictReader(fh)] == ["2"], k
        assert all(np.isfinite(v) for v in w["final"].values()), k
    for bad in (["--method", "single", "--no-guard"], ["--method", "equal", "--steps-factor", "1.2"],
                ["--method", "wano", "--no-time-cap"]):
        res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "train.py"), "--flow", FLOW] + bad,
                             capture_output=True, text=True)
        assert res.returncode == 2 and "applies to --method" in res.stderr


def test_run_paper_table():
    """scripts/run_paper.py lists the 1039 runs of the paper, 688 of them marked pick, 77 of them single networks without
    the time cap, 26 split chains of the fixed-budget check at other steps per window and 275 runs of the 15 DNS flows;
    every run of the table is one run of data/paper_errors.csv."""
    res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "run_paper.py"), "--dry", "--results",
                          str(REPO / "no_such_folder")], check=True, capture_output=True, text=True)
    assert res.stdout.startswith("1039 runs selected") and res.stdout.count("train.py") == 1039
    assert "(36.95 M optimizer steps)" in res.stdout.split("\n")[0]
    assert sum(f"--flow {c} " in line for line in res.stdout.split("\n") for c in DNS_FLOWS) == 275
    assert res.stdout.count("--no-time-cap") == 77 and res.stdout.count("--window-steps") == 26
    res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "run_paper.py"), "--dry", "--picks-only",
                          "--results", str(REPO / "no_such_folder")], check=True, capture_output=True, text=True)
    assert res.stdout.startswith("688 runs selected")
    from wano.runs import lr_tag, read_error_table
    spec = importlib.util.spec_from_file_location("run_paper", REPO / "scripts" / "run_paper.py")
    run_paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_paper)
    with (REPO / "scripts" / "paper_runs.csv").open() as fh:
        names = {(r["flow"], run_paper.run_name(r)) for r in csv.DictReader(fh)}
    table = set()
    for j in read_error_table(REPO / "data" / "paper_errors.csv"):
        m = j["meta"]
        label, ws = m["label"], ""
        if "_ws" in label:
            label, ws = label.split("_ws")
            ws = f"_ws{ws}"
        table.add((m["flow"], f"{label}_lr{lr_tag(m['lr'])}_seed{m['seed']}{ws}"))
    assert len(names) == len(table) == 1039 and names == table


def test_run_paper_time_cap_column(tmp_path):
    """A run table with the column no_time_cap: 1 runs the single network without the time cap, under its own name."""
    table = tmp_path / "runs.csv"
    table.write_text("flow,method,no_guard,steps_factor,lr,seed,pick,steps,no_time_cap\n"
                     "T1_lamb_oseen_shuttle,single,0,1.2,0.002,0,0,61200,1\n"
                     "T1_lamb_oseen_shuttle,single,0,1.2,0.001,0,1,61200,0\n")
    res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "run_paper.py"), "--dry", "--table", str(table),
                          "--results", str(tmp_path / "results")], check=True, capture_output=True, text=True)
    cmds = [line for line in res.stdout.splitlines() if "train.py" in line]
    assert len(cmds) == 2 and cmds[0].endswith("--steps-factor 1.2 --no-time-cap")
    assert "--no-time-cap" not in cmds[1]
    spec = importlib.util.spec_from_file_location("run_paper", REPO / "scripts" / "run_paper.py")
    run_paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_paper)
    with table.open() as fh:
        names = [run_paper.run_name(r) for r in csv.DictReader(fh)]
    assert names == ["single_x1.2_nocap_lr2e-3_seed0", "single_x1.2_lr1e-3_seed0"]


def test_run_paper_budget_rows(tmp_path):
    """The rows of the fixed-budget check: the split chain at 30,000 / N steps per window (--window-steps, run name
    with _ws) and the single network with the steps factor 30,000 / (3,000 N), here T1 (N = 17)."""
    table = tmp_path / "runs.csv"
    table.write_text("flow,method,no_guard,steps_factor,lr,seed,pick,steps,no_time_cap,window_steps\n"
                     "T1_lamb_oseen_shuttle,wano,1,1,0.001,0,1,30005,0,1765\n"
                     "T1_lamb_oseen_shuttle,single,0,0.5882352941176471,0.001,0,1,30000,0,3000\n")
    res = subprocess.run([sys.executable, "-B", str(REPO / "scripts" / "run_paper.py"), "--dry", "--table", str(table),
                          "--results", str(tmp_path / "results")], check=True, capture_output=True, text=True)
    cmds = [line for line in res.stdout.splitlines() if "train.py" in line]
    assert cmds[0].endswith("--no-guard --window-steps 1765") and cmds[1].endswith("--steps-factor 0.5882352941176471")
    spec = importlib.util.spec_from_file_location("run_paper", REPO / "scripts" / "run_paper.py")
    run_paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_paper)
    with table.open() as fh:
        names = [run_paper.run_name(r) for r in csv.DictReader(fh)]
    assert names == ["wano_noguard_lr1e-3_seed0_ws1765", "single_x0.588235_lr1e-3_seed0"]
    assert round(17 * 3000 * 0.5882352941176471) == 30000
