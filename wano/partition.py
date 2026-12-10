"""Where to cut: equal cumulative load by dynamic programming, with a penalty for cutting inside a burst.

The load density is rho(t) = 1 + alpha M(t) with alpha = beta / ((1 - beta) <M>), i.e. rho = 1 + M/<M> at beta = 0.5:
half of the load follows the monitor M(t), half is uniform in time (beta -> 1 recovers plain equidistribution of M).
With C(t) the cumulative load and Lbar = C(T)/N, the N windows minimise

    sum_k ((L_k - Lbar) / Lbar)^2 + lam * sum_{interior cuts} max(0, M(t_cut)/M_loc(t_cut) - 1)^2,

L_k = C(t_{k+1}) - C(t_k), M_loc the moving average of M over one mean window T/N, subject to window lengths in
[0.25, 3] T/N, over cut candidates on the monitor grid. The first window is at most T/8 (planned_edges).
"""
from __future__ import annotations

import numpy as np

FIRST_WINDOW_DIVISOR = 8         # the first window is at most T/8


def load_density(M, beta: float = 0.5) -> np.ndarray:
    """rho(t) = 1 + alpha M(t), alpha = beta / ((1 - beta) <M>), <M> the arithmetic mean over the grid."""
    M = np.asarray(M, float)
    return M if beta >= 1.0 else 1.0 + (beta / ((1.0 - beta) * M.mean())) * M


def cumulative_load(t, rho) -> np.ndarray:
    """C(t) on the grid by the trapezoidal rule, C(0) = 0."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(t))])


def equal_load_cuts(t, M, N: int, beta: float = 0.5, lam: float = 2.0, dmin_frac: float = 0.25,
                    dmax_frac: float = 3.0) -> np.ndarray:
    """The N + 1 window edges minimising the objective of the module docstring, exactly, by dynamic programming over
    (window index, end point) on the grid t."""
    t = np.asarray(t, float); M = np.asarray(M, float)
    n = t.size - 1; T = t[-1] - t[0]
    C = cumulative_load(t, load_density(M, beta))
    Lbar = C[-1] / N
    w = max(1, int(round((n / N))))
    ker = np.ones(2 * (w // 2) + 1) / (2 * (w // 2) + 1)
    Mloc = np.convolve(np.pad(M, w // 2, mode="edge"), ker, mode="valid")
    cut = lam * np.maximum(0.0, M / np.maximum(Mloc, 1e-12) - 1.0) ** 2
    dmin, dmax = dmin_frac * T / N, dmax_frac * T / N
    f = np.full((N + 1, n + 1), np.inf); arg = np.zeros((N + 1, n + 1), int)
    f[0, 0] = 0.0
    for k in range(1, N + 1):
        for j in range(1, n + 1):
            L = t[j] - t[:j]
            ok = (L >= dmin - 1e-12) & (L <= dmax + 1e-12)
            if not ok.any():
                continue
            cost = f[k - 1, :j] + ((C[j] - C[:j] - Lbar) / Lbar) ** 2 + (cut[j] if j < n else 0.0)
            cost = np.where(ok, cost, np.inf)
            i = int(np.argmin(cost)); f[k, j] = cost[i]; arg[k, j] = i
    edges = [n]
    for k in range(N, 0, -1):
        edges.append(arg[k, edges[-1]])
    return t[np.array(edges[::-1])]


def planned_edges(t, M, N: int, k0: float | None = FIRST_WINDOW_DIVISOR, beta: float = 0.5,
                  lam: float = 2.0) -> np.ndarray:
    """WANO's windows: the equal-load partition of [0, T] into N windows with the first window at most T/k0. When the
    cap binds, the first window is [0, T/k0] and the rest of the horizon gets its own partition into N - 1 windows on
    the monitor grid of [T/k0, T]."""
    t = np.asarray(t, float); M = np.asarray(M, float); T = float(t[-1])
    full = equal_load_cuts(t, M, N=N, beta=beta, lam=lam)
    if k0 is None or full[1] <= T / k0 + 1e-9 * T:
        return full
    t1 = T / k0
    tr = np.concatenate([[t1], t[t > t1 + 1e-9 * T]])                     # the monitor grid of [T/k0, T]
    rest = equal_load_cuts(tr, np.interp(tr, t, M), N=N - 1, beta=beta, lam=lam)
    return np.concatenate([[0.0], rest])


def equal_edges(T: float, N: int) -> np.ndarray:
    """N windows of equal length."""
    return np.linspace(0.0, float(T), N + 1)
