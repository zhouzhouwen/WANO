"""Point sampling (interior, boundary, Reynolds number) and the normalisation of the network inputs.

All samplers return physical coordinates as a list of ``d`` float64 arrays. Boxes sample their faces in proportion to
their area; the two pipes (P2, I1: r <= 1, z in [0, 2]) sample the wall cylinder and the two end discs.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .cases.base import Case


def interior_uniform(case: Case, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    if case.mask is None:
        return [rng.uniform(lo, hi, n) for lo, hi in case.domain]
    X = [np.empty(0) for _ in case.domain]         # rejection sampling for the pipe
    while X[0].size < n:
        cand = [rng.uniform(lo, hi, 2 * n) for lo, hi in case.domain]
        keep = case.mask(cand)
        X = [np.concatenate([a, b[keep]]) for a, b in zip(X, cand)]
    return [a[:n].copy() for a in X]


def interior_sobol(case: Case, n: int, seed: int = 0) -> list[np.ndarray]:
    """Deterministic scrambled-Sobol interior set: the sensors (seed 4242), the evaluation points (seed 12345) and
    the points of the per-flow scales (seed 0)."""
    eng = qmc.Sobol(d=case.dim, scramble=True, seed=seed)
    m = int(np.ceil(np.log2(max(n, 2) * (2 if case.mask else 1))))
    u = eng.random_base2(m)
    X = [lo + (hi - lo) * u[:, i] for i, (lo, hi) in enumerate(case.domain)]
    if case.mask is not None:
        keep = case.mask(X)
        X = [a[keep] for a in X]
        assert X[0].size >= n, "pipe rejection left too few points"
    return [a[:n].copy() for a in X]


def boundary(case: Case, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    if case.mask is not None:
        return _pipe_boundary(case, n, rng)
    d = case.dim
    areas = []
    for ax in range(d):
        a = 1.0
        for j, (lo, hi) in enumerate(case.domain):
            if j != ax:
                a *= (hi - lo)
        areas += [a, a]
    areas = np.asarray(areas); counts = rng.multinomial(n, areas / areas.sum())
    X = [np.empty(n) for _ in range(d)]
    k = 0
    for ax in range(d):
        for side in (0, 1):
            m = counts[2 * ax + side]
            if m == 0:
                continue
            for j, (lo, hi) in enumerate(case.domain):
                X[j][k:k + m] = case.domain[j][side] if j == ax else rng.uniform(lo, hi, m)
            k += m
    return X


def _pipe_boundary(case: Case, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    (z0, z1) = case.domain[2]
    wall = 2 * np.pi * (z1 - z0); disc = np.pi
    counts = rng.multinomial(n, np.array([wall, disc, disc]) / (wall + 2 * disc))
    xs, ys, zs = [], [], []
    m = counts[0]
    th = rng.uniform(0, 2 * np.pi, m); xs.append(np.cos(th)); ys.append(np.sin(th)); zs.append(rng.uniform(z0, z1, m))
    for z, m in ((z0, counts[1]), (z1, counts[2])):
        r = np.sqrt(rng.uniform(0, 1, m)); th = rng.uniform(0, 2 * np.pi, m)
        xs.append(r * np.cos(th)); ys.append(r * np.sin(th)); zs.append(np.full(m, z))
    return [np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)]


class Normaliser:
    """Maps physical (x, t, Re) to network inputs in [-1, 1]: x over the box (the bounding box of a pipe), t over the
    window's training interval [t0, t1], log Re over the flow's 9 Reynolds numbers."""

    def __init__(self, case: Case, t0: float, t1: float):
        self.lo = np.array([a for a, _ in case.domain]); self.hi = np.array([b for _, b in case.domain])
        self.L = self.hi - self.lo
        self.t0, self.t1 = float(t0), float(t1)
        self.lre0, self.lre1 = np.log(case.re_list[0]), np.log(case.re_list[-1])

    def x_hat(self, X) -> np.ndarray:                       # [n, d]
        return np.stack([2 * (np.asarray(a) - lo) / L - 1 for a, lo, L in zip(X, self.lo, self.L)], -1)

    def tau(self, t) -> np.ndarray:
        return 2 * (np.asarray(t) - self.t0) / (self.t1 - self.t0) - 1

    def mu_hat(self, Re) -> np.ndarray:
        return 2 * (np.log(np.asarray(Re, np.float64)) - self.lre0) / (self.lre1 - self.lre0) - 1

    @property
    def dx_scale(self) -> np.ndarray:                       # d x_hat / d x
        return 2.0 / self.L

    @property
    def dt_scale(self) -> float:                            # d tau / d t
        return 2.0 / (self.t1 - self.t0)


def re_levels(case: Case, n_levels: int = 24) -> np.ndarray:
    """Reynolds numbers at which the physics is enforced: n_levels log-uniform values from the smallest to the largest
    training Re, united with the four training Re (26 distinct values for every flow)."""
    tr = train_re(case)
    lv = np.geomspace(tr[0], tr[-1], n_levels)
    return np.unique(np.concatenate([lv, tr]))


def train_re(case: Case) -> np.ndarray:
    return np.asarray([case.re_list[i] for i in (1, 3, 5, 7)], np.float64)


def test_re(case: Case) -> dict[str, list[float]]:
    return {"interp": [case.re_list[i] for i in (2, 4, 6)], "extrap": [case.re_list[0], case.re_list[8]]}
