"""Closed-form utilities shared by training, evaluation and the per-flow scales.

* ``fields_np``   evaluate a flow's closed form (numpy, float64) at scattered points
* ``fd_derivs``   4th-order central differences of the closed form (the spatial derivatives of the analytic initial
                  condition, the residual normalisers and the scales)
* ``sources_np``  body force and heat source that make the closed form satisfy the equations exactly (zero, a closed
                  form, or torch autograd for the manufactured flows)

Field order is fixed: 2D ``[u, v, p, th]``, 3D ``[u, v, w, p, th]``; velocity components come first and the last
spatial axis (index dim - 1) is the buoyancy direction.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .cases.base import Case, NPX, THX

# Large closed-form evaluations (collocation pools) are split into point chunks evaluated on a thread pool; numpy
# releases the GIL inside its loops. It matters for the series solutions (I1, I2, I3), whose pool redraws dominate a
# run. The chunks give the same values as one serial call for every flow except P5, whose series is summed once per
# chunk of distinct times (differences of up to 4e-16); WANO_EXACT_THREADS is therefore part of the configuration
# (default 6, the value of every run of the paper).
EXACT_THREADS = int(os.environ.get("WANO_EXACT_THREADS", "6"))
CHUNK_MIN = 4096
_POOL = None


def vel_names(dim: int) -> list[str]:
    return ["u", "v", "w"][:dim]


def field_names(dim: int) -> list[str]:
    return vel_names(dim) + ["p", "th"]


def _as_arrays(X, t):
    X = tuple(np.ascontiguousarray(np.asarray(a, np.float64)) for a in X)
    t = np.asarray(t, np.float64)
    n = X[0].shape
    return X, np.broadcast_to(t, n).copy() if t.shape != n else t


def fields_np(case: Case, X, t, Re: float) -> np.ndarray:
    """Closed form at scattered points. Returns [n, F] float64 in canonical field order."""
    global _POOL
    X, t = _as_arrays(X, t)
    n = X[0].shape
    if EXACT_THREADS > 1 and len(n) == 1 and n[0] >= 2 * CHUNK_MIN:
        k = min(EXACT_THREADS, n[0] // CHUNK_MIN)
        e = np.linspace(0, n[0], k + 1).astype(int)
        _POOL = _POOL or ThreadPoolExecutor(max_workers=EXACT_THREADS)
        parts = _POOL.map(lambda ab: _fields_serial(case, tuple(a[ab[0]:ab[1]] for a in X), t[ab[0]:ab[1]], Re),
                          zip(e[:-1], e[1:]))
        return np.concatenate(list(parts), 0)
    return _fields_serial(case, X, t, Re)


def _fields_serial(case: Case, X, t, Re: float) -> np.ndarray:
    d = case.fields(NPX, X, t, float(Re))
    n = X[0].shape
    cols = []
    for f in field_names(case.dim):
        v = np.asarray(d[f], np.float64)
        cols.append(np.broadcast_to(v, n) if v.shape != n else v)
    return np.stack(cols, -1)


def fd_derivs(case: Case, X, t, Re: float, hx: float | None = None, ht: float | None = None, need_dt: bool = True):
    """4th-order central differences of the closed form.

    Returns ``base [n,F]``, ``grad [n,F,d]``, ``second [n,F,d]`` (pure second derivatives
    per axis), ``dt [n,F]`` (None with ``need_dt=False``). Step sizes default to the per-flow values ``fd_hx``,
    ``fd_ht``."""
    X, t = _as_arrays(X, t)
    hx = float(case.fd_hx if hx is None else hx)
    ht = float(case.fd_ht if ht is None else ht)
    base = fields_np(case, X, t, Re)
    n, F = base.shape
    grad = np.zeros((n, F, case.dim)); second = np.zeros((n, F, case.dim))
    for ax in range(case.dim):
        vals = {}
        for s in (-2, -1, 1, 2):
            Xs = list(X); Xs[ax] = Xs[ax] + s * hx
            vals[s] = fields_np(case, Xs, t, Re)
        grad[:, :, ax] = (-vals[2] + 8 * vals[1] - 8 * vals[-1] + vals[-2]) / (12 * hx)
        second[:, :, ax] = (-vals[2] + 16 * vals[1] - 30 * base + 16 * vals[-1] - vals[-2]) / (12 * hx * hx)
    if not need_dt:
        return base, grad, second, None
    vt = {s: fields_np(case, X, t + s * ht, Re) for s in (-2, -1, 1, 2)}
    dt = (-vt[2] + 8 * vt[1] - 8 * vt[-1] + vt[-2]) / (12 * ht)
    return base, grad, second, dt


def _autograd_sources(case: Case, X, t, Re: float) -> dict[str, np.ndarray]:
    """Manufactured f, q from torch autograd (float64) of the same closed form."""
    Xt = [torch.tensor(np.asarray(a, np.float64), requires_grad=True) for a in X]
    tt = torch.tensor(np.asarray(t, np.float64), requires_grad=True)
    Fd = case.fields(THX, tuple(Xt), tt, float(Re))
    vel = vel_names(case.dim)
    nu = 1.0 / Re; ka = 1.0 / (Re * case.Pr)
    up = case.dim - 1

    def g(f, w):
        if not (torch.is_tensor(f) and f.requires_grad):
            return torch.zeros_like(w)
        r = torch.autograd.grad(f.sum(), w, create_graph=True, allow_unused=True)[0]
        return torch.zeros_like(w) if r is None else r

    def lap(f):
        out = 0.0
        for xi in Xt:
            out = out + g(g(f, xi), xi)
        return out

    def full(v):
        return torch.broadcast_to(torch.as_tensor(v, dtype=torch.float64), tt.shape)

    out = {}
    grads = {c: [g(Fd[c], xi) for xi in Xt] for c in vel}
    for i, c in enumerate(vel):
        ui = Fd[c]
        conv = sum(full(Fd[vel[j]]) * grads[c][j] for j in range(case.dim))
        gp = g(Fd["p"], Xt[i])
        fi = g(ui, tt) + conv + gp - nu * lap(ui)
        if i == up and case.Ri:
            fi = fi - case.Ri * full(Fd["th"])
        out["f" + "xyz"[i]] = full(fi).detach().numpy()
    th = Fd["th"]
    gth = [g(th, xi) for xi in Xt]
    q = g(th, tt) + sum(full(Fd[vel[j]]) * gth[j] for j in range(case.dim)) - ka * lap(th)
    if case.N2:
        q = q + case.N2 * full(Fd[vel[up]])
    out["q"] = full(q).detach().numpy()
    return out


def sources_np(case: Case, X, t, Re: float) -> np.ndarray:
    """Body force and heat source at scattered points: ``[n, d+1]`` = (f_x, f_y, [f_z], q)."""
    X, t = _as_arrays(X, t)
    n = X[0].shape[0]
    if case.mms:
        s = _autograd_sources(case, X, t, Re)
        cols = [s["f" + "xyz"[i]] for i in range(case.dim)] + [s["q"]]
    elif case.forcing is not None:
        s = case.forcing(X, t, float(Re))
        cols = [np.broadcast_to(np.asarray(s["f" + "xyz"[i]], np.float64), n) for i in range(case.dim)]
        q = s.get("q")
        cols.append(np.zeros(n) if q is None else np.broadcast_to(np.asarray(q, np.float64), n))
    else:
        return np.zeros((n, case.dim + 1))
    return np.stack([np.asarray(c, np.float64) for c in cols], -1)


def residual_terms_np(case: Case, X, t, Re: float):
    """Every term of the non-dimensional equations at scattered points (for the residual normalisers and for the test
    that the exact solution has zero residual).

    Returns dict of arrays: ``div [n]``, momentum terms ``[n, d]`` (dt, conv, gradp, visc,
    buoy, f) and energy terms ``[n]`` (dt, adv, strat, diff, q), plus the residuals."""
    base, grad, second, dt = fd_derivs(case, X, t, Re)
    src = sources_np(case, X, t, Re)
    d = case.dim; up = d - 1
    nu = 1.0 / Re; ka = 1.0 / (Re * case.Pr)
    u = base[:, :d]; th = base[:, d + 1]
    div = np.einsum("nii->n", grad[:, :d, :])
    conv = np.einsum("nj,nij->ni", u, grad[:, :d, :])
    gradp = grad[:, d, :]
    visc = nu * second[:, :d, :].sum(-1)
    buoy = np.zeros_like(u); buoy[:, up] = case.Ri * th
    f = src[:, :d]
    r_m = dt[:, :d] + conv + gradp - visc - buoy - f
    adv = np.einsum("nj,nj->n", u, grad[:, d + 1, :])
    diff = ka * second[:, d + 1, :].sum(-1)
    strat = case.N2 * u[:, up]
    q = src[:, d]
    r_e = dt[:, d + 1] + adv + strat - diff - q
    return dict(div=div, grad_u=grad[:, :d, :],
                mom=dict(dt=dt[:, :d], conv=conv, gradp=gradp, visc=visc, buoy=buoy, f=f),
                energy=dict(dt=dt[:, d + 1], adv=adv, strat=strat, diff=diff, q=q), r_m=r_m, r_e=r_e,
                base=base, grad=grad, second=second, dt=dt)
