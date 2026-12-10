"""Set-up of one DNS run (grid, solver, initial spectral state), the stop-driven integration loop, and the analytic
initial condition at arbitrary points (what WANO imposes at t = 0 at every Re).

The initial pressure solves lap p = -d_i d_j(u_i u_j) + Ri d_y th (+ div f) with zero mean; it is the Fourier series
p0_hat, computed once on an n0 = 128 grid with the solver's own pressure routine and evaluated exactly at the points
(``p0_convergence`` compares n0 = 128 with n0 = 256).
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from flows import FLOWS
from solver import BQ2D, ForcingTerm, PointSet, Spectral

N0 = 128


def setup(flow, Re, n, workers=4):
    """Spectral grid, solver and the 2/3-truncated initial state (omega_hat, th_hat) of a flow at Re on an n x n
    grid. The forcing terms are flow.forcing_terms, then flow.re_terms(Re) (terms with a second time derivative of
    their profile, which may depend on Re); every spatial part is projected on the 2/3 band with zero domain mean."""
    sp = Spectral(n, flow.L, workers)
    X, Y = sp.grid()
    terms = []
    re_terms = getattr(flow, "re_terms", None)
    for a, da, d2a, fx, fy, q in ([(a, da, None, fx, fy, q) for a, da, fx, fy, q in flow.forcing_terms]
                                  + (list(re_terms(Re)) if re_terms is not None else [])):
        fxh = sp.project(fx(X, Y)) if fx is not None else None
        fyh = sp.project(fy(X, Y)) if fy is not None else None
        qh = sp.project(q(X, Y)) if q is not None else None
        for c in (fxh, fyh, qh):
            if c is not None:
                c[0, 0] = 0.0                                            # zero-mean forcing (periodic box)
        terms.append(ForcingTerm(a, da, fxh, fyh, qh, d2a))
    s = BQ2D(sp, Re, flow.Pr, flow.Ri, flow.N2, terms)
    ic = flow.ic(X, Y)
    uh, vh = sp.project(ic["u"]), sp.project(ic["v"])
    wh = 1j * sp.KX * vh - 1j * sp.KY * uh
    th = sp.project(ic["th"])
    th[0, 0] = 0.0
    return sp, s, wh, th


def default_dt_max(flow):
    om = [np.sqrt(flow.N2) if flow.N2 > 0 else 0.0, 1.0]
    om += [float(flow.params.get("omega", 0.0))]
    return 0.1 / max(om)


def simulate(flow, Re, n, stops, on_stop, cfl=0.5, dt_max=None, workers=4, progress=None):
    """Integrate through the sorted stop times (stops[0] = 0), calling on_stop(i, t, s, wh, th, A, info) at each stop.
    Returns the run information (sub-steps, step sizes, wall time)."""
    dt_max = default_dt_max(flow) if dt_max is None else dt_max
    sp, s, wh, th = setup(flow, Re, n, workers)
    t0w = time.time()
    A = s.nonlin(wh, th, float(stops[0]))
    on_stop(0, float(stops[0]), s, wh, th, A, dict(nsub=0, hmin=np.nan, hmax=np.nan, cfl_max=0.0))
    nsub, hmin, hmax, cmax = 0, np.inf, 0.0, 0.0
    for i in range(1, len(stops)):
        wh, th, A, info = s.advance(wh, th, float(stops[i - 1]), float(stops[i]), A, cfl, dt_max)
        nsub += info["nsub"]; hmin = min(hmin, info["hmin"]); hmax = max(hmax, info["hmax"])
        cmax = max(cmax, info["cfl_max"])
        on_stop(i, float(stops[i]), s, wh, th, A, info)
        if progress is not None and i % progress == 0:
            print(f"  t={stops[i]:.4f} steps={nsub} wall={time.time() - t0w:.0f}s", flush=True)
    return dict(n=n, Re=float(Re), steps=nsub, h_min=float(hmin), h_max=float(hmax), cfl_max=float(cmax),
                cfl_target=cfl, dt_max=dt_max, nonlin_evals=s.n_nonlin, wall_s=time.time() - t0w)


@lru_cache(maxsize=8)
def initial_pressure(key, n0=N0):
    """(Spectral grid, rfft2 coefficients) of the initial pressure of a flow on an n0 grid."""
    flow = FLOWS[key]
    sp, s, wh, th = setup(flow, flow.re_list[0], n0, workers=1)
    A = s.nonlin(wh, th, 0.0)
    return sp, s.fields(wh, th, 0.0, A)["p"]


def ic_fields(flow, x, y, n0=N0):
    """u, v, p, th of the analytic initial condition at the points (x, y)."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    d = flow.ic(x, y)
    sp, ph = initial_pressure(flow.key, n0)
    p = PointSet(sp, x.ravel(), y.ravel())([ph])[:, 0].reshape(x.shape)
    return dict(u=np.asarray(d["u"], np.float64) + 0 * x, v=np.asarray(d["v"], np.float64) + 0 * x, p=p,
                th=np.asarray(d["th"], np.float64) + 0 * x)


def p0_convergence(flow, npts=4096, seed=3):
    """Largest difference of the initial pressure between n0 = 128 and n0 = 256, relative to its RMS."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, flow.L, npts), rng.uniform(0, flow.L, npts)
    a = ic_fields(flow, x, y, 128)["p"]
    b = ic_fields(flow, x, y, 256)["p"]
    r = np.sqrt((b ** 2).mean())
    return float(np.abs(a - b).max() / r) if r > 0 else 0.0
