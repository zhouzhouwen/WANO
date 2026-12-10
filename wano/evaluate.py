"""Evaluation on a fixed Sobol point set x a uniform time grid, at all 9 Re of a flow.

The paper's metric is the time-averaged, energy-floored relative L2 error per field group (velocity as a vector, p, th)
    mean_rel = mean_t ||q_hat - q||_x(t) / max(||q||_x(t), eta ||q||_{x,t}),   eta = 0.1,
with ||.||_x the RMS over the 16384 points and ||.||_{x,t} over points and times; the global relative L2 and the
worst-time error are recorded too. A field that is identically zero is reported as None (p in P4, I2, S1, S6, O4).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .cases.base import Case
from .exact import field_names, fields_np
from .sampling import interior_sobol, test_re, train_re

ETA = 0.1
N_EVAL_POINTS = 16384


def eval_points(case: Case):
    """16384 interior Sobol points (seed 12345) and 201 (2D) or 101 (3D) uniform times on [0, T]."""
    X = interior_sobol(case, N_EVAL_POINTS, seed=12345)
    n_t = 201 if case.dim == 2 else 101
    return X, np.linspace(0.0, case.T, n_t)


def _signature(X, ts, Re) -> str:
    h = hashlib.sha256()
    for a in X:
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    h.update(np.ascontiguousarray(ts, np.float64).tobytes()); h.update(np.float64(Re).tobytes())
    return h.hexdigest()[:16]


def _spot_check(case: Case, out: np.ndarray, X, ts, Re) -> bool:
    """Recompute a few (t, x) samples of a cached reference from the flow (catches a changed flow definition)."""
    ix = np.arange(0, X[0].size, max(1, X[0].size // 64)); Xs = [a[ix] for a in X]
    for k in np.linspace(0, ts.size - 1, 4).astype(int):
        ex = fields_np(case, Xs, np.full(ix.size, ts[k]), Re).astype(np.float32)
        if not np.allclose(out[k, ix], ex, rtol=1e-4, atol=1e-5 * (np.abs(ex).max() + 1e-30)):
            return False
    return True


def reference(case: Case, i_re: int, cache_dir: Path) -> np.ndarray:
    """The reference solution on the evaluation set at Re index i_re: [n_t, n_x, F] float32, cached in
    cache_dir/eval_ref/<flow>/ under a signature of (points, times, Re) and checked by shape and a spot check."""
    X, ts = eval_points(case); Re = case.re_list[i_re]
    d = Path(cache_dir) / "eval_ref" / case.key
    p = d / f"Re_{i_re}_{_signature(X, ts, Re)}.npy"
    shape = (ts.size, X[0].size, len(field_names(case.dim)))
    if p.exists():
        try:
            out = np.load(p)
        except (OSError, ValueError):
            out = None
        if out is not None and out.shape == shape and _spot_check(case, out, X, ts, Re):
            return out
    d.mkdir(parents=True, exist_ok=True)
    out = np.empty(shape, np.float32)
    for it, t in enumerate(ts):
        out[it] = fields_np(case, X, np.full(X[0].size, t), Re)
    tmp = d / f"{p.stem}.{os.getpid()}.tmp.npy"; np.save(tmp, out); os.replace(tmp, p)
    return out


def predict(windows: list, X, ts, Re) -> np.ndarray:
    """Chain prediction [n_t, n_x, F]: window k owns [t_k, t_{k+1}); the last window owns its end point."""
    edges = np.array([w.t0 for w in windows] + [windows[-1].t1])
    k_of = np.clip(np.searchsorted(edges, ts, side="right") - 1, 0, len(windows) - 1)
    n = X[0].size
    out = np.empty((ts.size, n, len(field_names(windows[0].case.dim))), np.float32)
    for it, t in enumerate(ts):
        out[it] = windows[int(k_of[it])].values(X, np.full(n, t), Re)
    return out


def metrics(pred: np.ndarray, ref: np.ndarray, dim: int, eta: float = ETA) -> dict:
    names = field_names(dim); d = dim
    res = {}

    def one(err2_t, ref2_t, key):
        # err2_t, ref2_t: [n_t] mean-over-x squared norms
        num = np.sqrt(err2_t); den = np.sqrt(ref2_t); tot = np.sqrt(ref2_t.mean())
        if tot < 1e-12:
            res[key] = None; return
        e_t = num / np.maximum(den, eta * tot)
        res[key] = dict(mean_rel=float(e_t.mean()), l2=float(np.sqrt(err2_t.sum() / ref2_t.sum())),
                        max_rel=float(e_t.max()), curve=e_t.astype(np.float32).tolist())
    err2 = ((pred.astype(np.float64) - ref) ** 2).mean(1)        # [n_t, F]
    ref2 = (ref.astype(np.float64) ** 2).mean(1)
    for f, name in enumerate(names):
        one(err2[:, f], ref2[:, f], name)
    one(err2[:, :d].sum(1), ref2[:, :d].sum(1), "velocity")
    return res


def evaluate_run(case: Case, windows: list, cache_dir: Path) -> dict:
    """Errors of a trained run at all 9 Re; ``split`` marks each Re as train, interp or extrap."""
    X, ts = eval_points(case)
    tr = set(np.round(train_re(case), 6)); te = test_re(case)
    split = {}
    for i, Re in enumerate(case.re_list):
        split[i] = "train" if round(Re, 6) in tr else ("extrap" if Re in te["extrap"] else "interp")
    per_re = {}
    for i, Re in enumerate(case.re_list):
        ref = reference(case, i, cache_dir)
        pred = predict(windows, X, ts, Re)
        m = metrics(pred, ref, case.dim)
        per_re[str(i)] = dict(Re=float(Re), split=split[i], metrics=m)
    return dict(case=case.key, n_points=X[0].size, n_times=int(ts.size), t=ts.tolist(), per_re=per_re)
