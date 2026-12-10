"""Run the training runs of the paper, listed in scripts/paper_runs.csv, several at a time.

    python scripts/run_paper.py --dry                       # print the commands
    python scripts/run_paper.py --picks-only --jobs 10       # the 688 runs at the picked or fixed learning rates
    python scripts/run_paper.py --jobs 10                    # all 1039 runs (the learning-rate brackets included)
    python scripts/run_paper.py --flows T5_tg_chirp_sweep T4_tg_uniform_sweep --seeds 0

Each row of the table is one call of scripts/train.py with its flow, method, no_guard, steps_factor, lr, seed,
no_time_cap (1: --no-time-cap) and window_steps (--window-steps where it is not 3000). steps is the run's total step
budget, and pick = 1 marks the learning rate chosen by the error at the 4 training Re and the runs at fixed rates
(equal windows, the seeds 1000003 and 2000003 at the seed-0 picks and at 1e-3 for Table 1, and the fixed-budget runs
at 30,000 steps: the split chain at round(30,000 / N) steps per window, the single network with the steps factor
30,000 / (3,000 N)). A run whose run file exists is skipped, so the command can be repeated after an interruption. The
runs share the GPU; the paper ran 6 to 18 at a time on one RTX 6000 Ada (48 GB).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "scripts" / "paper_runs.csv"
sys.path.insert(0, str(REPO))
from wano import runs  # noqa: E402


def window_steps(row) -> int:
    return int(row.get("window_steps") or 3000)


def run_name(row) -> str:
    """The name of the run file train.py writes for this row (with _ws<steps> for other steps per window)."""
    ws = window_steps(row)
    return runs.run_name(row["method"], row["no_guard"] != "1", float(row["steps_factor"]), float(row["lr"]),
                         int(row["seed"]), row.get("no_time_cap") != "1") + (f"_ws{ws}" if ws != 3000 else "")


def command(row, a) -> list[str]:
    cmd = [sys.executable, "-B", str(REPO / "scripts" / "train.py"), "--flow", row["flow"], "--method", row["method"],
           "--lr", row["lr"], "--seed", row["seed"], "--device", a.device, "--threads", str(a.threads),
           "--results", str(a.results), "--runs", str(a.runs), "--cache", str(a.cache)]
    if row["no_guard"] == "1":
        cmd.append("--no-guard")
    if float(row["steps_factor"]) != 1.0:
        cmd += ["--steps-factor", row["steps_factor"]]
    if row.get("no_time_cap") == "1":
        cmd.append("--no-time-cap")
    if window_steps(row) != 3000:
        cmd += ["--window-steps", str(window_steps(row))]
    if a.data_dir:
        cmd += ["--data-dir", str(a.data_dir)]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--picks-only", action="store_true", help="only the runs at the picked learning rates")
    ap.add_argument("--flows", nargs="+", help="only these flows")
    ap.add_argument("--seeds", nargs="+", type=int, help="only these seeds")
    ap.add_argument("--jobs", type=int, default=1, help="runs at a time")
    ap.add_argument("--dry", action="store_true", help="print the commands only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per run")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--cache", type=Path, default=REPO / "cache")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--logs", type=Path, default=REPO / "logs")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(a.table.open()))
    rows = [r for r in rows if (not a.picks_only or r["pick"] == "1") and (not a.flows or r["flow"] in a.flows)
            and (not a.seeds or int(r["seed"]) in a.seeds)]
    todo = [r for r in rows if not (a.results / r["flow"] / f"{run_name(r)}.json").exists()]
    print(f"{len(rows)} runs selected, {len(rows) - len(todo)} done, {len(todo)} to run "
          f"({sum(int(r['steps']) for r in todo) / 1e6:.2f} M optimizer steps)", flush=True)
    if a.dry:
        for r in todo:
            print(" ".join(command(r, a)))
        return
    a.logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    todo.sort(key=lambda r: -int(r["steps"]))                   # longest first
    running, failed, t0 = [], [], time.time()
    while todo or running:
        while todo and len(running) < a.jobs:
            r = todo.pop(0)
            log = open(a.logs / f"{r['flow']}__{run_name(r)}.log", "w")
            running.append((subprocess.Popen(command(r, a), stdout=log, stderr=subprocess.STDOUT, env=env), r, log))
        time.sleep(5)
        for item in list(running):
            p, r, log = item
            if p.poll() is not None:
                log.close(); running.remove(item)
                status = {0: "ok", 2: "diverged"}.get(p.returncode, f"failed ({p.returncode})")
                if p.returncode not in (0, 2):
                    failed.append(f"{r['flow']} {run_name(r)}")
                print(f"[{(time.time() - t0) / 3600:6.2f} h] {r['flow']} {run_name(r)}: {status}; {len(todo)} queued, "
                      f"{len(running)} running", flush=True)
    if failed:
        print("failed runs:\n  " + "\n  ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
