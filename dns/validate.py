"""Validation of the DNS solver (CFL-adaptive IF-RK4, exact landing on stops, right-hand-side time derivatives) against
two exact solutions:

1. Taylor-Green decay (Ri = 0, th = 0, Pr 0.7), n = 32, Re 100, T = 10: the advection term vanishes identically, so
   the error is round-off.
2. WANO's internal-gravity-wave flow P3 (Ri 1, N^2 4, Pr 7: three parallel internal waves, an exact nonlinear
   Boussinesq solution): (a) temporal order at Re 400, n = 64, t = 5, the step halved five times (the spacing of the
   stops sets the step; CFL 1); (b) the production settings (CFL 0.5, stops every 0.1) at Re 400 and Re 1600 to
   t = 40, error per time. The three-wave solution is itself unstable at high Re (round-off perturbations grow at a
   rate set by the physics, the same for every n and step), so the late-time error at Re 1600 measures that growth,
   not the solver.
Errors: the largest over stops and 64 random points of |q - q_exact| / RMS(q_exact) for q = u, v, p, th, and the same
for their time derivatives (closed form differentiated by 4th-order central differences, h = 1e-3). They depend in the
last digits on the number of FFT and BLAS threads (the Taylor-Green errors, at round-off, by a few per cent), so a
rerun reproduces the stored validation.json to round-off.

Usage: python dns/validate.py --out DIR/validation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simulate import simulate
from solver import PointSet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wano.cases import CASES as WCASES, NPX  # noqa: E402

TWO_PI = 2 * np.pi
FIELDS = ("u", "v", "p", "th")


def _closed(case_fields, pts, t, Re):
    d = case_fields(NPX, pts, np.full(pts[0].size, t), Re)
    return np.stack([np.broadcast_to(d[k], pts[0].shape) for k in FIELDS], -1)


def _closed_dt(case_fields, pts, t, Re, h=1e-3):
    f = {s: _closed(case_fields, pts, t + s * h, Re) for s in (-2, -1, 1, 2)}
    return (-f[2] + 8 * f[1] - 8 * f[-1] + f[-2]) / (12 * h)


def run(case, case_fields, Re, n, stops, cfl, dt_max, npts=64, seed=1):
    rng = np.random.default_rng(seed)
    pts = (rng.uniform(0, TWO_PI, npts), rng.uniform(0, TWO_PI, npts))
    got, ps = {}, {}

    def on_stop(i, t, s, wh, th, A, info):
        if "ps" not in ps:
            ps["ps"] = PointSet(s.sp, *pts)
        F = s.fields(wh, th, t, A)
        got[i] = ps["ps"]([F[k] for k in ("u", "v", "p", "th", "du", "dv", "dp", "dth")])

    info = simulate(case, Re, n, stops, on_stop, cfl=cfl, dt_max=dt_max, workers=4)
    ex = np.stack([_closed(case_fields, pts, t, Re) for t in stops])
    dex = np.stack([_closed_dt(case_fields, pts, t, Re) for t in stops])
    q = np.stack([got[i][:, :4] for i in range(len(stops))])
    dq = np.stack([got[i][:, 4:] for i in range(len(stops))])
    rms, drms = np.sqrt((ex ** 2).mean((0, 1))), np.sqrt((dex ** 2).mean((0, 1)))
    act = rms > 1e-12
    eq = np.abs(q - ex).max(1) / np.where(act, rms, 1.0)                  # [n_stops, 4]
    ed = np.abs(dq - dex).max(1) / np.where(act, drms, 1.0)
    return info, eq[:, act], ed[:, act], [f for f, a in zip(FIELDS, act) if a]


def taylor_green():
    Re = 100.0

    def fields(xp, X, t, Re):
        x, y = X
        D = np.exp(-2 * t / Re)
        return dict(u=np.sin(x) * np.cos(y) * D, v=-np.cos(x) * np.sin(y) * D,
                    p=0.25 * D * D * (np.cos(2 * x) + np.cos(2 * y)), th=0.0 * x)

    case = SimpleNamespace(L=TWO_PI, Pr=0.7, Ri=0.0, N2=0.0, forcing_terms=[], params={},
                           ic=lambda X, Y: fields(None, (X, Y), 0.0, Re))
    t0 = time.time()
    info, eq, ed, names = run(case, fields, Re, 32, np.linspace(0.0, 10.0, 101), cfl=0.5, dt_max=1.0)
    return dict(Re=Re, n=32, T=10.0, cfl=0.5, steps=info["steps"], h_min=info["h_min"], h_max=info["h_max"],
                max_rel_err_q=dict(zip(names, eq.max(0).tolist())), max_rel_err_dq=dict(zip(names, ed.max(0).tolist())),
                wall_s=time.time() - t0)


def _wave_case(Re):
    wc = WCASES["P3_internal_gravity_wave"]
    return wc, SimpleNamespace(L=TWO_PI, Pr=wc.Pr, Ri=wc.Ri, N2=wc.N2, forcing_terms=[], params={},
                               ic=lambda X, Y: {k: np.asarray(v) for k, v in
                                                wc.fields(NPX, (X, Y), np.zeros_like(X), Re).items() if k != "p"})


def wave_order():
    wc = WCASES["P3_internal_gravity_wave"]
    Re = wc.re_list[4]
    _, case = _wave_case(Re)
    rows = []
    for nst in (201, 401, 801, 1601, 3201, 6401):
        info, eq, ed, names = run(case, wc.fields, Re, 64, np.linspace(0.0, 5.0, nst), cfl=1.0, dt_max=1.0)
        rows.append(dict(h=5.0 / (nst - 1), steps=info["steps"], err_q_t5=float(eq[-1].max()),
                         err_dq_t5=float(ed[-1].max())))
    for a, b in zip(rows[:-1], rows[1:]):
        b["order_q"] = float(np.log2(a["err_q_t5"] / b["err_q_t5"]))
    return dict(Re=Re, n=64, rows=rows)


def wave_long(i_re):
    wc = WCASES["P3_internal_gravity_wave"]
    Re = wc.re_list[i_re]
    _, case = _wave_case(Re)
    stops = np.linspace(0.0, wc.T, 401)
    t0 = time.time()
    info, eq, ed, names = run(case, wc.fields, Re, 64, stops, cfl=0.5, dt_max=0.05)
    sel = {f"t<={tt:g}": int(np.searchsorted(stops, tt + 1e-9)) for tt in (5, 10, 20, 30, 40)}
    return dict(Re=Re, n=64, T=wc.T, cfl=0.5, steps=info["steps"], h_min=info["h_min"], h_max=info["h_max"],
                max_rel_err_q={k: float(eq[:j].max()) for k, j in sel.items()},
                max_rel_err_dq={k: float(ed[:j].max()) for k, j in sel.items()},
                max_rel_err_q_by_field_t20=dict(zip(names, eq[:sel["t<=20"]].max(0).tolist())),
                wall_s=time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validation of the DNS solver against two exact solutions.")
    ap.add_argument("--out", type=Path, required=True, help="output JSON (validation.json of the data root)")
    a = ap.parse_args(argv)
    out = dict(taylor_green=taylor_green())
    print("TG", json.dumps(out["taylor_green"]), flush=True)
    out["wave_order"] = wave_order()
    print("wave order", json.dumps(out["wave_order"]), flush=True)
    out["wave_long"] = [wave_long(4), wave_long(8)]
    for r in out["wave_long"]:
        print("wave long", json.dumps(r), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
