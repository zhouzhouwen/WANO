"""The bridge from the DNS to WANO: WANO's own point sets and times, at which a run stores the solution, and the plan
(sigma1, N, cuts) computed with WANO's functions on the stored sensor series.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wano.cases.base import Case  # noqa: E402
from wano.cases.dns import hermite5  # noqa: E402,F401  (re-exported: the quintic interpolation of the sensor series)
from wano.evaluate import _signature, eval_points  # noqa: E402
from wano.partition import planned_edges  # noqa: E402
from wano.sampling import interior_sobol, train_re  # noqa: E402
from wano.scales import N_E_T, N_MONITOR_T  # noqa: E402
from wano.sensors import sensor_points, sensor_scales, sensor_series  # noqa: E402
from wano.sigma import sigma1, window_count  # noqa: E402

VAL_SEED = 777            # 16 held-out validation sensors stored next to the 32 training sensors (never trained on)


def _no_fields(xp, X, t, Re):
    raise KeyError("placeholder flow: no field data")


def wano_case(flow, fields=_no_fields, fd_ht=1e-4, fd_hx=1e-4):
    """A WANO Case with the flow's domain, horizon and Re list (fields: a function serving data at WANO's points)."""
    return Case(key=flow.key, title=flow.title, dim=2, kind="exact", family="DNS", domain=flow.domain, T=float(flow.T),
                re_list=list(flow.re_list), Pr=flow.Pr, fields=fields, forcing=flow.forcing_np, Ri=flow.Ri, N2=flow.N2,
                fd_hx=fd_hx, fd_ht=fd_ht)


def point_sets(flow):
    """Every point set and time grid at which WANO reads the DNS (exactly WANO's own constructions)."""
    c = wano_case(flow)
    Xs = sensor_points(c)                                             # 32 training sensors, Sobol seed 4242
    Xv = interior_sobol(c, 16, seed=VAL_SEED)                         # 16 held-out validation sensors
    Xe, te = eval_points(c)                                           # 16384 Sobol points (seed 12345), 201 times
    Xst = interior_sobol(c, 4096, seed=0)                             # points of the per-flow scales
    Tc = c.T
    ts48 = np.linspace(0.0, Tc, 48 + 1)[:-1] + 0.5 * Tc / 48           # times of the residual normalisers and rms
    tE = np.linspace(0.0, Tc, N_E_T)                                  # data-weight times (= monitor times)
    tM = np.linspace(0.0, Tc, N_MONITOR_T)
    tS = np.linspace(0.0, Tc, 2401)                                   # sigma1 sensor-series times
    sig = {i: _signature(Xe, te, Re) for i, Re in enumerate(c.re_list)}
    return dict(sensors=Xs, val_sensors=Xv, eval_X=Xe, eval_t=te, stats_X=Xst, stats_t48=ts48, E_t=tE, monitor_t=tM,
                sigma_t=tS, eval_sig=sig, train_re=train_re(c).tolist())


def hermite(t, q, dq, tq):
    """Cubic Hermite interpolation (extrapolation outside [t0, t_end] from the end intervals) of series sampled at the
    increasing times t: q, dq [n_t, ...] -> values at tq [m] -> [m, ...]."""
    tq = np.asarray(tq, np.float64)
    k = np.clip(np.searchsorted(t, tq, side="right") - 1, 0, t.size - 2)
    h = t[k + 1] - t[k]
    s = (tq - t[k]) / h
    sh = (slice(None),) + (None,) * (q.ndim - 1)
    s = s[sh]; hh = h[sh]
    h00 = (1 + 2 * s) * (1 - s) ** 2
    h10 = s * (1 - s) ** 2
    h01 = s * s * (3 - 2 * s)
    h11 = s * s * (s - 1)
    return h00 * q[k] + h10 * hh * dq[k] + h01 * q[k + 1] + h11 * hh * dq[k + 1]


class SensorData:
    """Dense sensor series per Re: t [n_t], X (x, y) [P], q, dq, d2q [n_t, P, 4] (u, v, p, th) in float64, served at any
    time by quintic Hermite interpolation."""

    def __init__(self, X):
        self.x, self.y = (np.asarray(a, np.float64) for a in X)
        self.order = np.argsort(self.x)
        self.xs = self.x[self.order]
        self.series = {}

    def add(self, Re, t, q, dq, d2q):
        self.series[float(Re)] = tuple(np.asarray(a, np.float64) for a in (t, q, dq, d2q))

    def index(self, x, y):
        i = np.clip(np.searchsorted(self.xs, x), 0, self.xs.size - 1)
        j = self.order[i]
        if not (np.array_equal(self.x[j], x) and np.array_equal(self.y[j], y)):
            raise KeyError("query point is not a stored sensor")
        return j

    def fields(self, xp, X, t, Re):
        x, y = (np.asarray(a, np.float64) for a in X)
        t = np.broadcast_to(np.asarray(t, np.float64), x.shape)
        if float(Re) not in self.series:
            raise KeyError(f"no DNS series at Re={Re}")
        ts, q, dq, d2q = self.series[float(Re)]
        j = self.index(x.ravel(), y.ravel())
        res = np.empty((x.size, 4))
        tq = t.ravel()
        for jj in np.unique(j):
            m = j == jj
            res[m] = hermite5(ts, q[:, jj, :], dq[:, jj, :], d2q[:, jj, :], tq[m])
        res = res.reshape(x.shape + (4,))
        return dict(u=res[..., 0], v=res[..., 1], p=res[..., 2], th=res[..., 3])


def plan_from_series(flow, data: SensorData):
    """sigma1, N, the sensor monitor and WANO's cuts, computed with WANO's functions on the DNS sensor series of the 4
    training Re (as wano.planner.make_plan does for a closed-form flow)."""
    c = wano_case(flow, fields=data.fields)
    X = sensor_points(c)
    s1 = float(sigma1(sensor_series(c, X), c.T))
    N = window_count(s1)
    st = sensor_scales(c, dict(E_t=np.linspace(0.0, c.T, N_E_T).tolist()), X)
    t, M = np.asarray(st["monitor_t"]), np.asarray(st["monitor"])
    edges = planned_edges(t, M, N)
    return dict(sigma1=s1, N=N, edges=[float(e) for e in edges], monitor_t=t.tolist(), monitor=M.tolist(),
                M_mean=float(M.mean()), M_max=float(M.max()))
