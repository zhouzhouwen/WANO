"""Run one method on one flow: plan before training, then train the window chain or the single network.

Methods (scripts/train.py --method):
  wano    the plan decides: one network over [0, T] when sigma1 < 0.8, otherwise the window chain at WANO's cuts;
          guard=False always trains the chain (the paper's split chain)
  single  one network over [0, T] for round(steps_factor x N x window_steps) steps (steps_factor 1.2: equal GPU time);
          time_cap=False removes the cap of 48 on its time bandwidth (sigma_t = max(1, 1.5 kappa_t_hat))
  equal   the window chain at N equal-length windows, with WANO's N, steps per window, overlap and hand-off

The chain: window k trains on [t_k, t_{k+1} + 0.2 (t_{k+1} - t_k)] (the last window on [t_{N-1}, T]) and owns
[t_k, t_{k+1}); it learns the increment from the state handed over at t_k, the previous window's field frozen there
(hard initial condition), with the pressure free after a hand-off; it starts from a copy of the previous window's
weights and loss weights. Every window trains window_steps steps (3000 in the paper).

Weights and logs go to <runs>/<flow>/<run name>/ (window_k.pt written atomically). A finished window is reused on a
rerun only if its interval, budget, architecture and training configuration match; otherwise the run stops with an
explicit error. A run with other settings than the paper's (window_steps, or a TrainConfig that differs in more than
lr and seed) has them in its name (settings_suffix), so it never meets the windows of a run with the paper's settings.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .cases.base import Case
from .exact import field_names
from .fields import ExactIC, FrozenAt, WindowField
from .model import OperatorNet
from .planner import Plan, make_plan
from .runs import SIGMA_GAIN, SIGMA_MAX, SIGMA_MIN, run_label, run_name, time_bandwidth
from .trainer import TrainConfig, WindowTrainer

METHODS = ("wano", "single", "equal")
WINDOW_STEPS = 3000
OVERLAP = 0.2
# sha256 of the package source, recorded in every checkpoint and run file
CODE_VERSION = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.rglob("*.py")))
                              ).hexdigest()[:16]


@dataclass
class Run:
    case: Case
    plan: Plan
    windows: list = field(default_factory=list)      # WindowField in time order
    meta: dict = field(default_factory=dict)


def settings_suffix(cfg: TrainConfig, window_steps: int) -> str:
    """'' for the paper's settings (WINDOW_STEPS steps per window, the default TrainConfig apart from lr and seed);
    otherwise '_ws<window steps>' and/or '_cfg<first 8 hex digits of the sha256 of the changed TrainConfig fields>'."""
    out = "" if window_steps == WINDOW_STEPS else f"_ws{window_steps}"
    ref = TrainConfig(lr=cfg.lr, seed=cfg.seed).signature()
    changed = {k: v for k, v in cfg.signature().items() if ref[k] != v}
    if changed:
        out += "_cfg" + hashlib.sha256(json.dumps(changed, sort_keys=True).encode()).hexdigest()[:8]
    return out


def make_model(case: Case, scales: dict, n_eff: int, seed: int = 0, time_cap: bool = True) -> OperatorNet:
    """The network of a window of an n_eff-window chain (n_eff = N for every window, whatever its length) or of the
    single network (n_eff = 1). The spatial bandwidths are clip(1.5 kappa_x_hat, 1, 48) and the temporal one
    clip(1.5 kappa_t_hat / n_eff, 1, 48), or max(1, 1.5 kappa_t_hat / n_eff) with time_cap=False
    (wano.runs.time_bandwidth); ``seed`` sets the initial weights and the Fourier features."""
    sx = [float(np.clip(SIGMA_GAIN * k, SIGMA_MIN, SIGMA_MAX)) for k in scales["kappa_x_hat"]]
    st = time_bandwidth(scales["kappa_t_hat"], n_eff, time_cap)
    torch.manual_seed(seed)
    model = OperatorNet(case.dim, len(field_names(case.dim)), sx, st, seed=seed)
    if case.extra.get("periodic"):                    # periodic DNS box: integer spatial frequencies
        from .cases.dns import snap_periodic
        snap_periodic(model, case.extra["periodic"])
    return model


def _save_window(path: Path, model: OperatorNet, scales, t0, t1, info, cfg: TrainConfig):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save({"state": model.state_dict(), "scales": np.asarray(scales).tolist(), "t0": float(t0), "t1": float(t1),
                "sigmas": model.sigmas, "n_params": model.n_params(), "info": info, "cfg": cfg.signature(),
                "code_version": CODE_VERSION}, tmp)
    os.replace(tmp, path)


def _check_ckpt(ck, t0, t1, budget, model, cfg, path):
    bad = []
    if abs(float(ck["t0"]) - float(t0)) > 1e-9 or abs(float(ck["t1"]) - float(t1)) > 1e-9:
        bad.append(f"window [{ck['t0']},{ck['t1']}] != requested [{t0},{t1}]")
    if int(ck["info"]["budget"]) != int(budget):
        bad.append(f"budget {ck['info']['budget']} != requested {budget}")
    if ck.get("sigmas") != model.sigmas or ck.get("n_params") != model.n_params():
        bad.append("architecture differs")
    if ck.get("cfg") != cfg.signature():
        bad.append("TrainConfig differs")
    if bad:
        raise RuntimeError(f"stale checkpoint {path}: " + "; ".join(bad) + ". Delete the run folder to retrain.")


def train_or_load_window(case, scales, cfg, t0, t1, background, model, budget, path: Path, log_path, device,
                         resume=True, lam0=None, free=None):
    """Train one window (or load it from ``path`` when a matching checkpoint exists) and return it as a WindowField
    with its run information."""
    if resume and path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        _check_ckpt(ck, t0, t1, budget, model, cfg, path)
        model.load_state_dict(ck["state"])
        wf = WindowField(case, model, ck["scales"], t0, t1, background, device, free=free)
        return wf, dict(ck["info"], loaded=True)
    tr = WindowTrainer(case, scales, cfg, t0, t1, background, model, device, log_path, free=free)
    info = tr.train(budget, lam0=lam0)
    _save_window(path, tr.model, tr.inc_scales, t0, t1, info, cfg)
    wf = WindowField(case, tr.model, tr.inc_scales, t0, t1, background, device, free=free)
    return wf, info


def _window_record(k, t0, t1, owns, wf, info) -> dict:
    return dict(k=k, t0=t0, t1=t1, owns=owns, sigma_t=float(wf.model.sigmas["t"]), steps=int(info["steps"]),
                budget=int(info["budget"]), wall_s=float(info["wall_s"]), diverged=bool(info.get("diverged", False)),
                final=info.get("final"), lam=info.get("lam"), eps=info.get("eps"), scales=info.get("scales"),
                loaded=bool(info.get("loaded", False)))


def _train_single(run: Run, cfg, steps, out: Path, device, resume, time_cap=True):
    case, scales, T = run.case, run.plan.scales, run.case.T
    model = make_model(case, scales, 1, seed=cfg.seed, time_cap=time_cap)
    wf, info = train_or_load_window(case, scales, cfg, 0.0, T, [ExactIC(case)], model, steps, out / "window_0.pt",
                                    out / "train_window_0.csv", device, resume)
    run.windows = [wf]
    run.meta.update(trained="one network", n_windows=1, edges=[0.0, T],
                    windows=[_window_record(0, 0.0, T, [0.0, T], wf, info)])


def _train_chain(run: Run, cfg, edges, window_steps, out: Path, device, resume):
    case, scales, T = run.case, run.plan.scales, run.case.T
    n = len(edges) - 1
    F = len(field_names(case.dim))
    prev, model, lam_prev, records = None, None, None, []
    for k in range(n):
        t0, t1 = float(edges[k]), float(edges[k + 1])
        if k < n - 1:                                     # training interval extends past the owned interval
            t1 = min(T, t1 + OVERLAP * (t1 - t0))
        bg = [ExactIC(case)] if k == 0 else [FrozenAt(prev, t0)]
        if model is None:
            model = make_model(case, scales, n, seed=cfg.seed)
        else:
            model = copy.deepcopy(model)                  # warm start from the previous window
            for p in model.parameters():
                p.requires_grad_(True)
        free = None
        if k > 0:                                         # the first window keeps the exact initial pressure
            free = np.zeros(F, bool); free[case.dim] = True
        wf, info = train_or_load_window(case, scales, cfg, t0, t1, bg, model, window_steps, out / f"window_{k}.pt",
                                        out / f"train_window_{k}.csv", device, resume, lam0=lam_prev, free=free)
        run.windows.append(wf); prev = wf; model = wf.model
        lam_prev = info.get("lam")
        records.append(_window_record(k, t0, t1, [float(edges[k]), float(edges[k + 1])], wf, info))
    run.meta.update(trained="window chain", n_windows=n, edges=[float(e) for e in edges], windows=records)


def run_method(case: Case, method: str, cfg: TrainConfig, runs_dir: Path, device: torch.device, guard: bool = True,
               steps_factor: float = 1.0, window_steps: int = WINDOW_STEPS, resume: bool = True,
               plan: Plan | None = None, cache_dir: Path | None = None, time_cap: bool = True) -> Run:
    """Plan (unless ``plan`` is given), train and record one run. Returns the trained windows and the run's meta.
    ``cache_dir`` keeps the scales of a flow that has no shipped scales file (wano.scales.load_scales); time_cap=False
    trains the single network without the cap of 48 on its time bandwidth."""
    if method not in METHODS:
        raise ValueError(f"method {method!r} is not one of {METHODS}")
    if steps_factor != 1.0 and method != "single":
        raise ValueError("steps_factor applies to the single network only")
    if not guard and method != "wano":
        raise ValueError("guard=False (--no-guard) applies to the method wano only")
    if not time_cap and method != "single":
        raise ValueError("time_cap=False (--no-time-cap) applies to the method single only")
    plan = plan or make_plan(case, cfg.n_sensors, cfg.sensor_seed, cache_dir)
    suffix = settings_suffix(cfg, window_steps)
    name = run_name(method, guard, steps_factor, cfg.lr, cfg.seed, time_cap) + suffix
    out = Path(runs_dir) / case.key / name
    out.mkdir(parents=True, exist_ok=True)
    run = Run(case, plan)
    run.meta = dict(flow=case.key, method=method, guard=bool(guard), steps_factor=float(steps_factor),
                    time_cap=bool(time_cap), label=run_label(method, guard, steps_factor, time_cap), name=name,
                    lr=float(cfg.lr), seed=int(cfg.seed), window_steps=int(window_steps), paper_settings=not suffix,
                    plan=plan.summary())
    one_network = method == "single" or (method == "wano" and guard and plan.one_network)
    if one_network:
        steps = int(round(plan.N * window_steps * steps_factor))
        _train_single(run, cfg, steps, out, device, resume, time_cap)
    else:
        edges = plan.edges if method == "wano" else plan.equal_edges
        _train_chain(run, cfg, edges, window_steps, out, device, resume)
    models = [w.model for w in run.windows]
    run.meta.update(steps_total=sum(w["steps"] for w in run.meta["windows"]),
                    wall_train_s=sum(w["wall_s"] for w in run.meta["windows"]),
                    diverged_models=sum(w["diverged"] for w in run.meta["windows"]),
                    sigmas=models[0].sigmas, n_models=len(models), n_params_per_model=models[0].n_params(),
                    n_params_total=sum(m.n_params() for m in models), train_config=cfg.signature(),
                    code_version=CODE_VERSION)
    if case.extra.get("grid"):                           # DNS flow: data provenance and boundary treatment
        from .cases.dns import boundary_record
        run.meta["grid"] = boundary_record(case, models)
    tmp = out / f"meta.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(run.meta, indent=1)); os.replace(tmp, out / "meta.json")
    return run


def load_run(case: Case, run_dir: Path, device: torch.device) -> Run:
    """Rebuild a trained run from its folder (meta.json and window_k.pt) for evaluation: every window gets its stored
    weights, increment scales and interval, the frozen hand-off of the previous window and the free pressure after a
    hand-off, exactly as in training."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    plan = Plan(**{k: meta["plan"][k] for k in ("flow", "T", "sigma1", "N", "one_network", "edges", "equal_edges")},
                monitor_t=[], monitor=[])
    run = Run(case, plan, meta=meta)
    F = len(field_names(case.dim))
    prev = None
    for k in range(int(meta["n_windows"])):
        ck = torch.load(run_dir / f"window_{k}.pt", map_location=device, weights_only=True)
        sig = ck["sigmas"]
        model = OperatorNet(case.dim, F, sig["x"], sig["t"])
        model.load_state_dict(ck["state"])            # the Fourier matrix is a buffer: the trained one is restored
        t0, t1 = float(ck["t0"]), float(ck["t1"])
        free = None
        if k > 0:
            free = np.zeros(F, bool); free[case.dim] = True
        bg = [ExactIC(case)] if k == 0 else [FrozenAt(prev, t0)]
        prev = WindowField(case, model, ck["scales"], t0, t1, bg, device, free=free)
        run.windows.append(prev)
    return run
