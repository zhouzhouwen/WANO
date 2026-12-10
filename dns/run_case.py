"""One DNS run (flow x Re x grid), with every output WANO needs.

Stops (all times are reached exactly by the CFL-adaptive stepper):
  grid    t_j = linspace(0, T, 4801)[j] plus T + d, T + 2d (d = T/4800); it contains, exactly or to one ulp, the
          2401 sigma1 times (every 2nd), the 241 monitor and data-weight times (every 20th), the 201 evaluation times
          (every 24th) and the 48 times of the per-flow scales (50 + 100 i)
  check   300 mid-interval times (every 16th interval), used only to measure the time-interpolation error
Outputs (folder <out>/<flow>/Re<i>/, or <out>/<flow>/<tag>/ with --tag):
  sensors.npz    float64: t [4803], X [2, 48] (the 32 training sensors, Sobol seed 4242, then 16 held-out validation
                 sensors, seed 777), q, dq, d2q [4803, 48, 4] (u, v, p, th and their first and second time derivatives:
                 quintic Hermite interpolation in time), t_check, q_check [300, 48, 4]
  snapshots.h5   float32 n x n grids of u, v, p, th, du, dv, dp, dth at 449 times (every 20th and 24th grid time and
                 the 48 scale times)
  eval64.npy     float64 [201, 16384, 4] at WANO's evaluation points and times (exact Fourier sums)
  eval_ref/Re_<i>_<sig>.npy  float32 copy in the evaluation-cache format of WANO (cache/eval_ref/<flow>/)
  stats_points.npz (training Re only) float64 at the 4096 points of the per-flow scales (Sobol seed 0):
                 t48 [48], base/dt [48, 4096, 4], grad/second [48, 4096, 4, 2] (exact spectral derivatives);
                 tE [241], qE / dqE [241, 4096, 4]
  diag.npz       energy budgets at every grid stop, resolution indicators at snapshot stops, step statistics
  run.json       parameters, timings and the in-run checks (interpolation, budget, initial condition)

Usage: python dns/run_case.py FLOW RE_INDEX N --out DIR [--cfl 0.5] [--tag NAME] [--light] [--workers 4]
  --light: sensors, evaluation set and diagnostics only (the convergence runs)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from flows import FLOWS, TRAIN_K
from simulate import ic_fields, simulate
from solver import PointSet
from wano_points import hermite, hermite5, point_sets

NT = 4800
CHECK_EVERY = 16
F8 = ("u", "v", "p", "th", "du", "dv", "dp", "dth")
F12 = F8 + ("d2u", "d2v", "d2p", "d2th")


def stop_plan(T):
    d = T / NT
    tg = np.concatenate([np.linspace(0.0, T, NT + 1), [T + d, T + 2 * d]])
    jc = np.arange(0, NT, CHECK_EVERY)
    tc = 0.5 * (tg[jc] + tg[jc + 1])
    stops = np.concatenate([tg, tc])
    kind = np.concatenate([np.zeros(tg.size, int), np.ones(tc.size, int)])      # 0 grid, 1 check
    idx = np.concatenate([np.arange(tg.size), np.arange(tc.size)])
    o = np.argsort(stops, kind="stable")
    return tg, tc, stops[o], kind[o], idx[o]


def snapshot_index():
    return np.array(sorted(set(range(0, NT + 1, 20)) | set(range(0, NT + 1, 24)) | set(range(50, NT, 100))))


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def simpson(y, x):
    """Composite Simpson on a uniform grid with an even number of intervals."""
    n = y.shape[0] - 1
    assert n % 2 == 0
    h = (x[-1] - x[0]) / n
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum(0) + 2.0 * y[2:-1:2].sum(0))


def main(argv=None):
    ap = argparse.ArgumentParser(description="One DNS run: flow x Re x grid.")
    ap.add_argument("flow", choices=sorted(FLOWS))
    ap.add_argument("re_index", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("--out", type=Path, required=True, help="data root: the run goes to <out>/<flow>/Re<i>/")
    ap.add_argument("--cfl", type=float, default=0.5)
    ap.add_argument("--tag", help="sub-folder instead of Re<i> (convergence and companion runs)")
    ap.add_argument("--light", action="store_true", help="sensors, evaluation set and diagnostics only")
    ap.add_argument("--workers", type=int, default=4, help="FFT threads")
    args = ap.parse_args(argv)
    key, i_re, n, cfl, workers, light = args.flow, args.re_index, args.n, args.cfl, args.workers, args.light
    case = FLOWS[key]
    out = args.out / key / (args.tag or f"Re{i_re}")
    out.mkdir(parents=True, exist_ok=True)
    Re, T = case.re_list[i_re], case.T
    is_train = i_re in TRAIN_K
    P = point_sets(case)
    Xs = [np.concatenate([a, b]) for a, b in zip(P["sensors"], P["val_sensors"])]          # 48 sensors
    tg, tc, stops, kind, idx = stop_plan(T)
    snap_j = snapshot_index()
    snap_pos = {int(j): k for k, j in enumerate(snap_j)}
    eval_pos = {int(j): k for k, j in enumerate(range(0, NT + 1, 24))}
    s48_pos = {int(j): k for k, j in enumerate(range(50, NT, 100))}
    sE_pos = {int(j): k for k, j in enumerate(range(0, NT + 1, 20))}
    # WANO's own time values at those indices (identical or within an ulp of tg)
    tdev = dict(sigma=float(np.abs(P["sigma_t"] - tg[0:NT + 1:2]).max()),
                eval=float(np.abs(P["eval_t"] - tg[0:NT + 1:24]).max()),
                E=float(np.abs(P["E_t"] - tg[0:NT + 1:20]).max()),
                stats48=float(np.abs(P["stats_t48"] - tg[50:NT:100]).max()))

    ng = tg.size
    sq = np.zeros((ng, 48, 12)); cq = np.zeros((tc.size, 48, 12))
    ev = np.zeros((201, P["eval_X"][0].size, 4))
    st48 = np.zeros((48, 4096, 24)) if (is_train and not light) else None
    stE = np.zeros((241, 4096, 8)) if (is_train and not light) else None
    bud = {}
    tails = []
    steps = np.zeros((stops.size, 4))
    ps = {}
    h5 = None
    t_wall0 = time.time()
    tmp_h5 = out / "snapshots.h5.part"
    if not light:
        import h5py
        h5 = h5py.File(tmp_h5, "w")
        for k in F8:
            h5.create_dataset(k, shape=(snap_j.size, n, n), dtype="f4", chunks=(1, n, n))
        h5.create_dataset("t", data=tg[snap_j])
        h5.create_dataset("grid_index", data=snap_j)
        h5.attrs.update(dict(case=key, Re=Re, n=n, T=T, L=case.L, layout="[time, x, y] on x_i = i L / n (indexing ij)",
                             fields=("u v p th and their time derivatives du dv dp dth (RHS of the semi-discrete "
                                     "system)")))
    t_ic = {}

    def on_stop(i, t, s, wh, th, A, info):
        if not ps:
            ps["s"] = PointSet(s.sp, *Xs)
            ps["e"] = PointSet(s.sp, *P["eval_X"])
            if st48 is not None:
                ps["st"] = PointSet(s.sp, *P["stats_X"])
        steps[i] = (info["nsub"], info["hmin"], info["hmax"], info["cfl_max"])
        F = s.fields(wh, th, t, A, second=True)
        coeffs = [F[k] for k in F8]
        vals = ps["s"]([F[k] for k in F12])
        if kind[i] == 1:
            cq[idx[i]] = vals
            return
        j = int(idx[i])
        sq[j] = vals
        b = s.budget(F, t)
        for kk, vv in b.items():
            bud.setdefault(kk, []).append(vv)
        bud.setdefault("umax", []).append(float(np.abs(A[2]).max()))
        bud.setdefault("vmax", []).append(float(np.abs(A[3]).max()))
        if j > NT:
            return
        if j == NT:                                  # exactness of the point evaluation: grid nodes vs inverse FFT
            ig = np.random.default_rng(5).integers(0, n, (2, 256))
            pg = PointSet(s.sp, s.sp.x[ig[0]], s.sp.x[ig[1]])(coeffs[:4])
            gv = np.stack([s.sp.ifft(c)[ig[0], ig[1]] for c in coeffs[:4]], -1)
            t_ic["pointeval"] = (np.abs(pg - gv).max(0) / np.sqrt((gv ** 2).mean(0))).tolist()
        if j in eval_pos:
            ev[eval_pos[j]] = ps["e"](coeffs[:4])
            if j == 0:
                t_ic["eval0"] = ev[0].copy()
        if j in snap_pos:
            tails.append([t] + list(s.tail(F).values()))
            if h5 is not None:
                k = snap_pos[j]
                for name, c in zip(F8, coeffs):
                    h5[name][k] = s.sp.ifft(c).astype(np.float32)
        if st48 is not None and j in s48_pos:
            KX, KY = 1j * s.sp.KX, 1j * s.sp.KY
            base = coeffs[:4]
            cs = base + [KX * c for c in base] + [KY * c for c in base] + [KX * KX * c for c in base] \
                + [KY * KY * c for c in base] + coeffs[4:]
            st48[s48_pos[j]] = ps["st"](cs)
        if stE is not None and j in sE_pos:
            stE[sE_pos[j]] = ps["st"](coeffs)

    info = simulate(case, Re, n, stops, on_stop, cfl=cfl, workers=workers, progress=1000)
    wall = time.time() - t_wall0

    # ------------------------------------------------------------------ in-run checks
    # (a) cubic Hermite interpolation of the dense sensor series, measured at the 300 mid-interval check times
    rms = np.sqrt((sq[: NT + 1, :, :4] ** 2).mean((0, 1)))
    act = rms > 1e-14 * max(rms.max(), 1e-300)
    hq = hermite5(tg, sq[..., :4], sq[..., 4:8], sq[..., 8:], tc)
    e_interp = np.abs(hq - cq[..., :4]).max((0, 1)) / np.where(act, rms, 1.0)
    hq3 = hermite(tg, sq[..., :4], sq[..., 4:8], tc)
    e_interp3 = np.abs(hq3 - cq[..., :4]).max((0, 1)) / np.where(act, rms, 1.0)
    # quintic from every second node (the 2401 σ1 grid) at the odd nodes: error of the coarser interpolant
    hq2 = hermite5(tg[0:NT + 1:2], sq[0:NT + 1:2, :, :4], sq[0:NT + 1:2, :, 4:8], sq[0:NT + 1:2, :, 8:], tg[1:NT:2])
    e_interp2 = np.abs(hq2 - sq[1:NT:2, :, :4]).max((0, 1)) / np.where(act, rms, 1.0)
    # (b) energy budgets: instantaneous identity (Galerkin conservation) and time-integrated (Simpson on [0, T])
    B = {k: np.asarray(v) for k, v in bud.items()}
    rk = B["dEk"] - (-B["eps_k"] + B["buoy"] + B["work"])
    rt = B["dEth"] - (-B["chi"] + B["strat"] + B["src"])
    sk = np.abs(B["eps_k"]) + np.abs(B["buoy"]) + np.abs(B["work"])
    st_ = np.abs(B["chi"]) + np.abs(B["strat"]) + np.abs(B["src"])
    tt = tg[: NT + 1]
    lhs_k = B["Ek"][NT] - B["Ek"][0]
    rhs_k = simpson((-B["eps_k"] + B["buoy"] + B["work"])[: NT + 1], tt)
    lhs_t = B["Eth"][NT] - B["Eth"][0]
    rhs_t = simpson((-B["chi"] + B["strat"] + B["src"])[: NT + 1], tt)
    budget = dict(
        inst_rel_kinetic=float(np.abs(rk).max() / max(sk.max(), 1e-300)),
        inst_rel_thermal=float(np.abs(rt).max() / max(st_.max(), 1e-300)),
        int_kinetic=dict(dE=float(lhs_k), integral=float(rhs_k),
                         rel=float(abs(lhs_k - rhs_k) / max(simpson(sk[: NT + 1], tt), 1e-300))),
        int_thermal=dict(dE=float(lhs_t), integral=float(rhs_t),
                         rel=float(abs(lhs_t - rhs_t) / max(simpson(st_[: NT + 1], tt), 1e-300))))
    if case.N2 > 0:                                  # total energy Ek + (Ri/N2) Eth: buoyancy exchange cancels
        c = case.Ri / case.N2
        lhs = (B["Ek"][NT] + c * B["Eth"][NT]) - (B["Ek"][0] + c * B["Eth"][0])
        rhs = simpson((-B["eps_k"] + B["work"] - c * B["chi"] + c * B["src"])[: NT + 1], tt)
        abs_terms = (np.abs(B["eps_k"]) + np.abs(B["work"]) + c * np.abs(B["chi"]) + c * np.abs(B["src"]))[: NT + 1]
        budget["int_total"] = dict(dE=float(lhs), integral=float(rhs),
                                   rel=float(abs(lhs - rhs) / max(simpson(abs_terms, tt), 1e-300)))
    # (c) initial condition: DNS at t = 0 vs the analytic initial condition at the 16384 evaluation points
    ic = ic_fields(case, *P["eval_X"])
    ex0 = np.stack([ic[k] for k in ("u", "v", "p", "th")], -1)
    r0 = np.sqrt((ex0 ** 2).mean(0))
    r_ic = np.where(r0 > 0, r0, np.sqrt((ev ** 2).mean((0, 1))))
    e_ic = np.abs(t_ic["eval0"] - ex0).max(0) / np.maximum(r_ic, 1e-300)

    # ------------------------------------------------------------------ write
    files = {}
    np.savez(out / "sensors.npz", t=tg, X=np.stack(Xs), n_train_sensors=32, q=sq[..., :4], dq=sq[..., 4:8],
             d2q=sq[..., 8:], t_check=tc, q_check=cq[..., :4], dq_check=cq[..., 4:8], d2q_check=cq[..., 8:],
             fields=np.array(["u", "v", "p", "th"]))
    files["sensors.npz"] = None
    np.save(out / "eval64.npy", ev)
    files["eval64.npy"] = None
    sig = P["eval_sig"][i_re]
    (out / "eval_ref").mkdir(exist_ok=True)
    np.save(out / "eval_ref" / f"Re_{i_re}_{sig}.npy", ev.astype(np.float32))
    files[f"eval_ref/Re_{i_re}_{sig}.npy"] = None
    if st48 is not None:
        g = st48.reshape(48, 4096, 6, 4)
        np.savez(out / "stats_points.npz", X=np.stack(P["stats_X"]), t48=tg[50:NT:100], base=g[:, :, 0],
                 grad=np.stack([g[:, :, 1], g[:, :, 2]], -1), second=np.stack([g[:, :, 3], g[:, :, 4]], -1),
                 dt=g[:, :, 5], tE=tg[0:NT + 1:20], qE=stE[..., :4], dqE=stE[..., 4:])
        files["stats_points.npz"] = None
    np.savez(out / "diag.npz", t=tg, steps=steps, stops=stops, tails=np.asarray(tails),
             tail_cols=np.array(["t", "omega", "grad_th"]), **B)
    files["diag.npz"] = None
    if h5 is not None:
        h5.close()
        os.replace(tmp_h5, out / "snapshots.h5")
        files["snapshots.h5"] = None
    for f in files:
        files[f] = dict(sha256=sha256(out / f), bytes=(out / f).stat().st_size)
    tails = np.asarray(tails)
    run = dict(case=key, Re_index=i_re, Re=Re, split="train" if is_train else "test", n=n, T=T, cfl=cfl,
               light=light, run=info, wall_s_total=time.time() - t_wall0, wall_s_integration=wall,
               time_grid=dict(n_intervals=NT, d=T / NT, extra_stops_after_T=2, n_check=int(tc.size),
                              max_abs_dev_from_wano_times=tdev),
               steps_per_interval=dict(min=int(steps[1:, 0].min()), max=int(steps[1:, 0].max()),
                                       mean=float(steps[1:, 0].mean())),
               max_speed=float(max(B["umax"].max(), B["vmax"].max())),
               tail_max=dict(omega=float(tails[:, 1].max()), grad_th=float(tails[:, 2].max())),
               interp_rel_err_grid4801=dict(zip(("u", "v", "p", "th"), np.where(act, e_interp, np.nan).tolist())),
               interp_rel_err_grid2401=dict(zip(("u", "v", "p", "th"), np.where(act, e_interp2, np.nan).tolist())),
               interp_rel_err_grid4801_cubic=dict(zip(("u", "v", "p", "th"),
                                                      np.where(act, e_interp3, np.nan).tolist())),
               interp_note="quintic Hermite (q, dq, d2q) unless marked cubic; max over 48 sensors and the 300 "
                           "mid-interval check times (4801 grid) or the 2400 odd nodes (2401 grid), relative to the "
                           "field RMS over [0, T] at the sensors",
               pointeval_rel_err_grid_nodes=dict(zip(("u", "v", "p", "th"), t_ic["pointeval"])),
               budget=budget,
               ic_rel_err=dict(zip(("u", "v", "p", "th"), e_ic.tolist())),
               files=files)
    (out / "run.json").write_text(json.dumps(run, indent=1))
    print(json.dumps({k: run[k] for k in ("case", "Re_index", "n", "wall_s_total", "max_speed", "tail_max",
                                          "interp_rel_err_grid4801", "ic_rel_err")}), flush=True)
    print(json.dumps(budget), flush=True)


if __name__ == "__main__":
    main()
