"""Names of runs, reading of run files and the error table, without torch (analysis and figure scripts import this).

The error table (data/paper_errors.csv for the runs of the paper) holds what the statistics read from a run file: per
run (flow, label, lr, seed, sigma1) and Reynolds number (index, value, split), the error mean_rel of the field groups
velocity, p and th (empty where the flow has no such group). Floats are written exactly (repr), so the statistics are
the same from the table as from the run files. The label names the whole configuration (a single network without the
time cap is single_nocap or single_x1.2_nocap), and the rows are sorted, so adding runs to a table inserts their rows
and leaves every other row as it was.

Also the Fourier bandwidth rule of the time axis (wano.chain.make_model uses it; the analysis reads it to state the
bandwidths of a configuration): sigma_t = clip(1.5 kappa_t_hat / n_eff, 1, 48), and without the cap of 48,
max(1, 1.5 kappa_t_hat), for a single network trained with time_cap=False.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ERROR_GROUPS = ("velocity", "p", "th")
TABLE_COLUMNS = ("flow", "label", "lr", "seed", "sigma1", "re_index", "Re", "split") + ERROR_GROUPS
NO_TIME_CAP = "_nocap"           # label suffix of a single network without the cap of its time bandwidth
SIGMA_GAIN, SIGMA_MIN, SIGMA_MAX = 1.5, 1.0, 48.0      # Fourier bandwidth = clip(1.5 kappa_hat, 1, 48) per axis


def time_bandwidth(kappa_t_hat: float, n_eff: int = 1, time_cap: bool = True) -> float:
    """Fourier bandwidth of the time axis of every window of an n_eff-window chain, whatever its length (n_eff = 1:
    a single network over [0, T]): clip(1.5 kappa_t_hat / n_eff, 1, 48), or max(1, 1.5 kappa_t_hat / n_eff) with
    time_cap=False."""
    s = SIGMA_GAIN * kappa_t_hat / n_eff
    return float(min(max(s, SIGMA_MIN), SIGMA_MAX) if time_cap else max(s, SIGMA_MIN))


def run_label(method: str, guard: bool = True, steps_factor: float = 1.0, time_cap: bool = True) -> str:
    """The configuration's name in file names and tables: wano, wano_noguard, single, single_x1.2, equal, and
    single_nocap, single_x1.2_nocap for the single networks without the time cap."""
    if method == "wano" and not guard:
        label = "wano_noguard"
    elif steps_factor != 1.0:
        label = f"{method}_x{steps_factor:g}"
    else:
        label = method
    return label if time_cap else label + NO_TIME_CAP


def lr_tag(lr: float) -> str:
    """2e-3, 5e-4, 6.25e-5: the learning rate in file names."""
    m, e = f"{lr:e}".split("e")
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


def run_name(method: str, guard: bool, steps_factor: float, lr: float, seed: int, time_cap: bool = True) -> str:
    """<label>_lr<lr>_seed<seed>, the name of a run's file and folder (with the paper's settings)."""
    return f"{run_label(method, guard, steps_factor, time_cap)}_lr{lr_tag(lr)}_seed{seed}"


def read_runs(results_dir: Path):
    """Every run file <results_dir>/<flow>/<name>.json, yielded as its parsed content."""
    for p in sorted(Path(results_dir).glob("*/*.json")):
        yield json.loads(p.read_text())


def write_error_table(runs, path: Path) -> int:
    """Write the error table of run files (parsed, as read_runs yields them) that hold an evaluation; returns the
    number of runs written. Rows are sorted by flow, label, seed, lr and Re index."""
    rows = []
    for j in runs:
        if "eval" not in j:
            continue
        m = j["meta"]
        head = [m["flow"], m["label"], repr(float(m["lr"])), int(m["seed"]), repr(float(m["plan"]["sigma1"]))]
        for i, r in j["eval"]["per_re"].items():
            errs = [repr(float(r["metrics"][g]["mean_rel"])) if r["metrics"].get(g) else "" for g in ERROR_GROUPS]
            rows.append(head + [int(i), repr(float(r["Re"])), r["split"]] + errs)
    rows.sort(key=lambda w: (w[0], w[1], w[3], float(w[2]), w[5]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(TABLE_COLUMNS)
        w.writerows(rows)
    return len({tuple(w[:4]) for w in rows})


def read_error_table(path: Path):
    """The runs of an error table, yielded in the form of run files as far as the statistics read them: meta (flow,
    label, lr, seed, plan.sigma1) and eval.per_re (Re, split and metrics[group].mean_rel)."""
    runs = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["flow"], row["label"], row["lr"], row["seed"])
            if key not in runs:
                runs[key] = dict(meta=dict(flow=row["flow"], label=row["label"], lr=float(row["lr"]),
                                           seed=int(row["seed"]), plan=dict(sigma1=float(row["sigma1"]))),
                                 eval=dict(per_re={}))
            metrics = {g: (dict(mean_rel=float(row[g])) if row[g] != "" else None) for g in ERROR_GROUPS}
            runs[key]["eval"]["per_re"][row["re_index"]] = dict(Re=float(row["Re"]), split=row["split"],
                                                                metrics=metrics)
    yield from runs.values()
