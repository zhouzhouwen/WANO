"""sigma1 and the window count, from the training-sensor series alone, before any training.

Window k of a chain learns the change of the solution from the state handed over at its start. Splitting pays when
that learning target keeps growing with the window length (drift, decay, displacement, onset) and not when it stays
bounded (periodic forcing, bursts that return). With q the sensor series at the 4 training Re:

    I(a, b) = RMS over [a, b] of the energy-floored relative increment q(t) - q(a),
    sigma1  = I(0, T) / mean(I(0, T/2), I(T/2, T)),
    N       = clip(round(10 sigma1), 4, 20),

and a single network over [0, T] (no split) when sigma1 < 0.8. sigma1 is about 2 for a steady drift on a large mean,
sqrt(2) for a random walk on a large mean, 1 for a periodic signal and below 1 for a burst in mid-horizon that dies out.
"""
from __future__ import annotations

import numpy as np

ONE_NETWORK_BELOW = 0.8          # sigma1 below this: WANO trains a single network over [0, T]
N_REF, N_MIN, N_MAX = 10.0, 4, 20
ETA = 0.1                        # energy floor, as in the error metric


def sigma1(q: np.ndarray, T: float, ncol: int = 96) -> float:
    """sigma1 of a sensor series q [n_re, n_t, n_sensors, F] sampled on linspace(0, T, n_t).

    Field groups: velocity (all components together), p, th; a group with mean energy below 1e-20 is dropped (p = 0
    in some flows). Each group is normalised by its energy, floored at ETA^2 times its time mean, and I(a, b) is
    evaluated on ncol points of [a, b], linearly interpolated in the series."""
    q = q.astype(np.float64)
    n_re, n_t, n_s, F = q.shape; d = F - 2
    t = np.linspace(0.0, T, n_t); T = float(T)
    groups = [list(range(d)), [d], [d + 1]]                                 # velocity, p, th
    e2 = np.stack([np.mean(np.sum(q[..., gr] ** 2, -1), -1) for gr in groups], -1)          # [n_re, n_t, G]
    keep = [i for i in range(3) if e2[..., i].mean() > 1e-20]
    groups = [groups[i] for i in keep]; e2 = e2[..., keep]
    scale = np.sqrt(np.maximum(e2, ETA ** 2 * e2.mean(1, keepdims=True)))
    fidx = [f for gr in groups for f in gr]; gof = [i for i, gr in enumerate(groups) for f in gr]
    q, sc = q[..., fidx], scale[..., gof]
    w = 1.0 / np.sqrt(len(groups) * n_re * n_s)

    def I(a, b):
        tt = np.linspace(a, b, ncol)
        j = np.clip(np.searchsorted(t, tt), 1, t.size - 1)
        lam = (tt - t[j - 1]) / (t[j] - t[j - 1])
        Q = q[:, j - 1] * (1 - lam)[None, :, None, None] + q[:, j] * lam[None, :, None, None]
        S = sc[:, j - 1] * (1 - lam)[None, :, None] + sc[:, j] * lam[None, :, None]
        R = (Q - Q[:, :1]) / S[:, :, None, :] * w
        return float(np.sqrt(np.sum(R ** 2) / ncol))

    return I(0.0, T) / (0.5 * (I(0.0, T / 2) + I(T / 2, T)))


def window_count(s1: float, n_ref: float = N_REF, n_min: int = N_MIN, n_max: int = N_MAX) -> int:
    """N = clip(round(n_ref sigma1), n_min, n_max) with Python's round (half to even)."""
    return int(np.clip(round(n_ref * s1), n_min, n_max))
