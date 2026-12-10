"""What a window is once trained, and the backgrounds that carry the hard initial condition.

A window's field is ``q(x,t;mu) = A(x;mu) + phi(tau) s_f N(mu_hat, x_hat, tau)`` with phi(tau) = (1 + tau)/2 and tau the
window-local time, so q equals the background A at the window start. The backgrounds are

* ``ExactIC``             the analytic field at t = 0 (the first window, and the single network over [0, T])
* ``FrozenAt(prev, t_k)`` the previous window's field at the hand-off time t_k, frozen in time (every later window)

Every term provides ``values`` and ``with_derivs`` in physical units as float64 numpy, so that the next window can
precompute its background on its collocation pools. ``Re`` is a scalar or a per-point array: networks take it per
point, so a whole pool goes through a chain in one batched pass; only the closed forms are grouped by distinct Re.
"""
from __future__ import annotations

import numpy as np
import torch

from .cases.base import Case
from .exact import fd_derivs, field_names, fields_np
from .model import OperatorNet, forward_with_derivs
from .sampling import Normaliser


def _same_re(a, b) -> bool:
    """Re match for the caches: scalars by value, per-point arrays by identity."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is b
    return float(a) == float(b)


def _by_re(X, Re, fn):
    """``fn(X, scalar Re)``, evaluated per distinct value when ``Re`` is a per-point array."""
    if np.ndim(Re) == 0:
        return fn(X, float(Re))
    Re = np.asarray(Re); outs = None
    for R in np.unique(Re):
        m = Re == R
        part = fn([a[m] for a in X], float(R))
        part = part if isinstance(part, tuple) else (part,)
        if outs is None:
            outs = [np.zeros((Re.size,) + p.shape[1:]) for p in part]
        for o, p in zip(outs, part):
            o[m] = p
    return tuple(outs) if len(outs) > 1 else outs[0]


class ExactIC:
    """q_IC(x; mu) = the exact solution at t = 0 (part of the problem statement for any mu).

    Independent of t, so the last evaluation per (point set, Re) is reused, with the identity-keyed cache of
    ``FrozenAt``: some closed forms are expensive."""

    def __init__(self, case: Case):
        self.case = case
        self._cache = {}

    def _get(self, X, Re, kind, fn):
        c = self._cache.get(kind)
        if not (c is not None and len(c["ref"]) == len(X) and all(a is b for a, b in zip(c["ref"], X))
                and _same_re(c["Re"], Re)):
            c = self._cache[kind] = dict(ref=tuple(X), Re=Re, val=_by_re(X, Re, fn))
        return c["val"]

    def values(self, X, t, Re):
        return self._get(X, Re, "v", lambda Xs, R: fields_np(self.case, Xs, np.zeros(Xs[0].shape[0]), R))

    def with_derivs(self, X, t, Re):
        def fn(Xs, R):
            base, grad, second, _ = fd_derivs(self.case, Xs, np.zeros(Xs[0].shape[0]), R, need_dt=False)
            return base, grad, second.sum(-1), np.zeros_like(base)
        return self._get(X, Re, "d", fn)


class FrozenAt:
    """``inner(x, t_fixed; mu)``: time-independent, so d/dt = 0. Caches the last evaluation per (point set, Re) so
    that an evaluation sweep over many times costs one chain pass per (Re, window); the cache keeps references to the
    coordinate arrays and matches them by identity."""

    def __init__(self, inner, t_fixed: float):
        self.inner, self.t_fixed = inner, float(t_fixed)
        self._cache = None

    def _hit(self, X, Re, kind):
        c = self._cache
        return (c is not None and len(c["ref"]) == len(X) and all(a is b for a, b in zip(c["ref"], X))
                and _same_re(c["Re"], Re) and c["kind"] == kind)

    def values(self, X, t, Re):
        if not self._hit(X, Re, "v"):
            v = self.inner.values(X, np.full(X[0].shape[0], self.t_fixed), Re)
            self._cache = dict(ref=tuple(X), Re=Re, kind="v", val=v)
        return self._cache["val"].copy()                  # copies: a caller cannot change the cache

    def with_derivs(self, X, t, Re):
        if not self._hit(X, Re, "d"):
            A, g, lap, _ = self.inner.with_derivs(X, np.full(X[0].shape[0], self.t_fixed), Re)
            self._cache = dict(ref=tuple(X), Re=Re, kind="d", val=(A, g, lap))
        A, g, lap = self._cache["val"]
        return A.copy(), g.copy(), lap.copy(), np.zeros_like(A)


class WindowField:
    """A trained window: background terms + phi(tau) s N. Evaluates the network in chunks and returns float64 numpy in
    physical units. ``free`` fields (the pressure of every window after the first) have neither a background nor the
    phi ramp: the network gives them directly."""

    def __init__(self, case: Case, model: OperatorNet, scales: np.ndarray, t0: float, t1: float,
                 background: list, device: torch.device, free=None):
        self.case, self.model, self.device = case, model.to(device).eval(), device
        self.scales = np.asarray(scales, np.float64)            # [F]
        self.t0, self.t1 = float(t0), float(t1)
        self.background = list(background)
        self.norm = Normaliser(case, t0, t1)
        F = len(field_names(case.dim))
        self.free = np.zeros(F, bool) if free is None else np.asarray(free, bool)
        self.hard_np = (~self.free).astype(np.float64)
        self.hard_t = torch.tensor(self.hard_np, dtype=torch.float32, device=device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _inputs(self, X, t, Re):
        n = X[0].shape[0]
        xh = torch.tensor(self.norm.x_hat(X), dtype=torch.float32, device=self.device)
        tau = torch.tensor(self.norm.tau(np.broadcast_to(t, (n,))), dtype=torch.float32, device=self.device)[:, None]
        mu = torch.tensor(np.broadcast_to(self.norm.mu_hat(Re), (n,)), dtype=torch.float32, device=self.device)[:, None]
        return mu, xh, tau

    def phi(self, tau):
        return 0.5 * (1.0 + tau)

    def phi_eff(self, tau):
        return self.phi(tau) * self.hard_t + (1.0 - self.hard_t)

    def model_values(self, X, t, Re, chunk: int = 65536) -> np.ndarray:
        """phi(tau) s N, the trainable part only: [n, F]."""
        mu, xh, tau = self._inputs(X, t, Re)
        out = []
        with torch.no_grad():
            for i in range(0, xh.shape[0], chunk):
                N = self.model(mu[i:i + chunk], xh[i:i + chunk], tau[i:i + chunk])
                out.append(self.phi_eff(tau[i:i + chunk]) * N)
        return torch.cat(out, 0).double().cpu().numpy() * self.scales

    def model_with_derivs(self, X, t, Re, chunk: int = 16384):
        """phi s N and its physical derivatives: value, grad [n,F,d], laplacian [n,F], d/dt [n,F]."""
        mu, xh, tau = self._inputs(X, t, Re)
        dx = torch.tensor(self.norm.dx_scale, dtype=torch.float32, device=self.device)   # [d]
        dt = float(self.norm.dt_scale)
        vals, grads, laps, dts = [], [], [], []
        for i in range(0, xh.shape[0], chunk):
            m, x, ta = mu[i:i + chunk], xh[i:i + chunk], tau[i:i + chunk]
            v, gx, gt, lx = forward_with_derivs(self.model, m, x, ta, second=True)
            ph = self.phi_eff(ta)                                                # [c,F]
            vals.append((ph * v).detach())
            grads.append((ph[:, :, None] * gx * dx).detach())
            laps.append((ph * (lx * dx ** 2).sum(-1)).detach())
            dts.append((v * (0.5 * dt * self.hard_t) + ph * gt * dt).detach())  # d phi/dt = dt_scale/2 (hard fields)
        s = self.scales
        cat = lambda L: torch.cat(L, 0).double().cpu().numpy()
        return cat(vals) * s, cat(grads) * s[None, :, None], cat(laps) * s, cat(dts) * s

    def background_values(self, X, t, Re):
        n = X[0].shape[0]; F = len(field_names(self.case.dim))
        A = np.zeros((n, F))
        for term in self.background:
            A = A + term.values(X, t, Re)
        return A * self.hard_np

    def background_with_derivs(self, X, t, Re):
        n = X[0].shape[0]; F = len(field_names(self.case.dim)); d = self.case.dim
        A, g, lap, dtA = np.zeros((n, F)), np.zeros((n, F, d)), np.zeros((n, F)), np.zeros((n, F))
        for term in self.background:
            a, gg, ll, tt = term.with_derivs(X, t, Re)
            A = A + a; g = g + gg; lap = lap + ll; dtA = dtA + tt
        h = self.hard_np
        return A * h, g * h[None, :, None], lap * h, dtA * h

    def values(self, X, t, Re):
        return self.background_values(X, t, Re) + self.model_values(X, t, Re)

    def with_derivs(self, X, t, Re):
        A, g, lap, dtA = self.background_with_derivs(X, t, Re)
        v, gv, lv, dv = self.model_with_derivs(X, t, Re)
        return A + v, g + gv, lap + lv, dtA + dv
