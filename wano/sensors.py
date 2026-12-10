"""The sparse sensors: their positions, their time series at the training Re, and the scales recomputed from them.

The sensors are the first 32 (2D) or 64 (3D) points of a scrambled Sobol sequence (seed 4242) inside the domain, the
same for every Re, window, method and training seed. Each sensor records every field at the 4 training Re.
"""
from __future__ import annotations

import numpy as np

from .cases.base import Case
from .exact import field_names, fields_np
from .sampling import interior_sobol, train_re
from .scales import monitor_curve

SENSOR_SEED = 4242


def sensor_points(case: Case, n_sensors: int = 0, seed: int = SENSOR_SEED) -> list[np.ndarray]:
    """Fixed interior sensor positions; n_sensors = 0 means 32 in 2D and 64 in 3D."""
    n = n_sensors or (32 if case.dim == 2 else 64)
    return interior_sobol(case, n, seed=seed)


def sensor_series(case: Case, X, n_t: int = 2401) -> np.ndarray:
    """Every field at the sensors X on linspace(0, T, n_t) at the 4 training Re: [n_re, n_t, n_sensors, F]. The points
    are evaluated in one time-major call per Re: the series of P5 depends on how its times are chunked (see
    exact.py)."""
    ns = X[0].size
    t = np.linspace(0.0, case.T, n_t)
    Xr = [np.tile(a, n_t) for a in X]; tr_ = np.repeat(t, ns)
    return np.stack([fields_np(case, Xr, tr_, Re).reshape(n_t, ns, -1) for Re in train_re(case)])


def sensor_scales(case: Case, scales: dict, X) -> dict:
    """The scales a run trains with: the data weights (E_train) and the monitor M(t) from the sensor time series only;
    field_rms, res_norm and the bandwidths stay those of the flow (wano.scales)."""
    tr = train_re(case)
    tE = np.asarray(scales["E_t"])
    F = len(field_names(case.dim))
    E = np.zeros((len(tr), tE.size, F))
    for ir, Re in enumerate(tr):
        for it, t in enumerate(tE):
            E[ir, it] = np.mean(fields_np(case, X, np.full(X[0].size, t), Re) ** 2, 0)
    out = dict(scales, E_train=E.tolist())
    out["monitor_t"], out["monitor"] = monitor_curve(case, X, tr, E.mean((0, 1)))
    return out
