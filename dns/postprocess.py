"""Post-processing of one DNS flow after its 9 production runs and its convergence runs: the per-flow scales with exact
derivatives, the residual check, the plan computed with WANO's functions, the initial-pressure series, a self-test of
the stored data and the manifest that wano/cases/dns.py reads.

Writes into <root>/<flow>/:
  scales.json       the per-flow scales of wano/scales.py (4096 Sobol points of seed 0; 48 mid-interval times; the 4
                    training Re) with exact spectral derivatives in place of finite differences and the exact time
                    derivative in the monitor; E_t and monitor_t are linspace(0, T, 241). This is
                    data/scales/<flow>.json
  plan.json         sigma1, N = clip(round(10 sigma1), 4, 20), the sensor monitor and WANO's cuts
  ic_p0.npz         rfft2 coefficients (n0 = 128, 2/3 band) of the initial pressure series
  selftest.json     the stored data served at WANO's points against independent routes
  manifest.json

Usage: python dns/postprocess.py FLOW --root DIR
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from flows import FLOWS, TEST_K, TRAIN_K
from run_case import sha256
from simulate import N0, ic_fields, initial_pressure, p0_convergence
from solver import PointSet, Spectral
from wano_points import SensorData, hermite5, plan_from_series, point_sets
from wano.scales import ETA, moment_scales  # noqa: E402  (wano_points puts the repository on the path)

NAMES = ("u", "v", "p", "th")


def scales_exact(flow, root):
    """The scales of wano.scales.compute_scales from the stored exact fields and derivatives at the training Re."""
    tr = [flow.re_list[k] for k in TRAIN_K]
    d, F = 2, 4
    Z = [np.load(root / f"Re{k}" / "stats_points.npz") for k in TRAIN_K]
    X = Z[0]["X"]
    ts = Z[0]["t48"]
    T = flow.T
    nT = ts.size
    E = np.zeros((4, nT, F)); Gx = np.zeros((4, nT, F, d)); Tt = np.zeros((4, nT, F))
    terms = {k: [] for k in ("div", "grad_u", "m_dt", "m_conv", "m_gradp", "m_visc", "m_buoy", "m_f",
                             "e_dt", "e_adv", "e_strat", "e_diff", "e_q")}
    resid = []
    for ir, (Re, z) in enumerate(zip(tr, Z)):
        nu, ka = 1.0 / Re, 1.0 / (Re * flow.Pr)
        for it, t in enumerate(ts):
            base, grad, second, dt = z["base"][it], z["grad"][it], z["second"][it], z["dt"][it]
            if flow.forcing_np is not None:
                s = flow.forcing_np((X[0], X[1]), np.full(X.shape[1], t), Re)
                src = np.stack([np.broadcast_to(s["fx"], X[0].shape), np.broadcast_to(s["fy"], X[0].shape),
                                np.broadcast_to(s["q"], X[0].shape)], -1)
            else:
                src = np.zeros((X.shape[1], 3))
            u = base[:, :d]; th = base[:, d + 1]
            div = np.einsum("nii->n", grad[:, :d, :])
            conv = np.einsum("nj,nij->ni", u, grad[:, :d, :])
            gradp = grad[:, d, :]
            visc = nu * second[:, :d, :].sum(-1)
            buoy = np.zeros_like(u); buoy[:, d - 1] = flow.Ri * th
            f = src[:, :d]
            adv = np.einsum("nj,nj->n", u, grad[:, d + 1, :])
            diff = ka * second[:, d + 1, :].sum(-1)
            strat = flow.N2 * u[:, d - 1]
            q = src[:, d]
            E[ir, it] = np.mean(base ** 2, 0); Gx[ir, it] = np.mean(grad ** 2, 0); Tt[ir, it] = np.mean(dt ** 2, 0)
            terms["div"].append(np.mean(div ** 2)); terms["grad_u"].append(np.mean(grad[:, :d, :] ** 2))
            for k, v in dict(dt=dt[:, :d], conv=conv, gradp=gradp, visc=visc, buoy=buoy, f=f).items():
                terms["m_" + k].append(np.mean(v ** 2))
            for k, v in dict(dt=dt[:, d + 1], adv=adv, strat=strat, diff=diff, q=q).items():
                terms["e_" + k].append(np.mean(v ** 2))
            r_m = dt[:, :d] + conv + gradp - visc - buoy - f
            r_e = dt[:, d + 1] + adv + strat - diff - q
            resid.append((ir, it, float(np.sqrt(np.mean(div ** 2))), float(np.sqrt(np.mean(r_m ** 2))),
                          float(np.sqrt(np.mean(r_e ** 2)))))
    rms = {k: float(np.sqrt(np.mean(v))) for k, v in terms.items()}
    moments = moment_scales(E, Gx, Tt, rms, flow.domain, T)                       # as for a closed-form flow
    cont, mom, energy = (moments["res_norm"][k] for k in ("cont", "mom", "energy"))
    t241 = np.linspace(0.0, T, 241)                          # the stored times t[0:4801:20], equal within an ulp
    E_train = np.stack([np.mean(z["qE"] ** 2, 1) for z in Z])                       # [4, 241, F]
    scales = dict(case=flow.key, fields=list(NAMES), **moments, E_t=t241.tolist(), E_train=E_train.tolist())
    Ebar = E.mean((0, 1))
    act = Ebar > 1e-18 * max(Ebar.max(), 1e-300)
    M2 = np.zeros((4, t241.size))
    for ir, z in enumerate(Z):
        dt2 = np.mean(z["dqE"] ** 2, 1)                                             # [241, F]
        b2 = np.mean(z["qE"] ** 2, 1)
        dd = np.maximum(np.maximum(b2, ETA ** 2 * Ebar), 1e-300)
        M2[ir] = np.mean((dt2 / dd)[:, act], -1)
    scales["monitor_t"], scales["monitor"] = t241.tolist(), np.sqrt(M2.mean(0)).tolist()
    R = np.asarray(resid)
    check = dict(
        n_points=int(X.shape[1]), n_times=int(nT), train_Re=tr,
        div_rms_over_cont_norm_max=float(R[:, 2].max() / cont),
        momentum_residual_rms_over_mom_norm=dict(max=float(R[:, 3].max() / mom), mean=float(R[:, 3].mean() / mom)),
        energy_residual_rms_over_energy_norm=dict(max=float(R[:, 4].max() / energy),
                                                  mean=float(R[:, 4].mean() / energy)),
        per_train_Re_max=dict(momentum=[float(R[R[:, 0] == i, 3].max() / mom) for i in range(4)],
                              energy=[float(R[R[:, 0] == i, 4].max() / energy) for i in range(4)]))
    return scales, check


def plan_dns(flow, root):
    """WANO's plan from the stored sensor series of the 4 training Re."""
    P = point_sets(flow)
    data = SensorData(P["sensors"])
    for k in TRAIN_K:
        z = np.load(root / f"Re{k}" / "sensors.npz")
        Xs = z["X"][:, :32]
        assert np.array_equal(Xs[0], P["sensors"][0]) and np.array_equal(Xs[1], P["sensors"][1])
        data.add(flow.re_list[k], z["t"], z["q"][:, :32], z["dq"][:, :32], z["d2q"][:, :32])
    return plan_from_series(flow, data)


class StoredReference:
    """The stored solution of one flow served at points through independent routes: t = 0 (analytic initial
    condition), the sensors (quintic Hermite), the evaluation points at the evaluation times (eval64.npy) and any point
    at a snapshot time (exact Fourier sum of the stored float32 grid)."""

    def __init__(self, flow, root):
        self.flow, self.root = flow, Path(root)
        self.P = point_sets(flow)

    def sensors(self, i):
        z = np.load(self.root / f"Re{i}" / "sensors.npz")
        X = z["X"]
        order = np.argsort(X[0])
        return dict(t=z["t"], X=X, q=z["q"], dq=z["dq"], d2q=z["d2q"], order=order, xs=X[0][order])

    def eval64(self, i):
        return np.load(self.root / f"Re{i}" / "eval64.npy", mmap_mode="r")

    def snapshot_times(self, i):
        import h5py
        with h5py.File(self.root / f"Re{i}" / "snapshots.h5", "r") as f:
            return f["t"][:]

    def snapshot_fields(self, i, k, x, y):
        """Exact Fourier sum of snapshot k (float32 grids, 2/3 band) at the points."""
        import h5py
        with h5py.File(self.root / f"Re{i}" / "snapshots.h5", "r") as f:
            n = f[NAMES[0]].shape[-1]
            sp = Spectral(n, self.flow.L, workers=4)
            co = [sp.project(f[nm][k].astype(np.float64)) for nm in NAMES]
        return PointSet(sp, x, y)(co)

    def sensor_values(self, i, x, y, t):
        S = self.sensors(i)
        k = np.clip(np.searchsorted(S["xs"], x), 0, S["xs"].size - 1)
        j = S["order"][k]
        assert np.all((S["X"][0][j] == x) & (S["X"][1][j] == y)), "not a stored sensor"
        out = np.empty((x.size, 4))
        for jj in np.unique(j):
            m = j == jj
            out[m] = hermite5(S["t"], S["q"][:, jj], S["dq"][:, jj], S["d2q"][:, jj], t[m])
        return out


def self_test(flow, root):
    """(1) WANO's evaluation spot check (3 times x 256 points) served from the float32 snapshot grids against eval64,
    which was written in-run from float64 coefficients; (2) t = 0: the analytic initial condition against eval64[0];
    (3) the sensor series served at stored times reproduce the stored values exactly."""
    R = StoredReference(flow, root)
    Xe, te = R.P["eval_X"], R.P["eval_t"]
    ix = np.arange(0, Xe[0].size, max(1, Xe[0].size // 64))
    res = {}
    for i in range(9):
        E = np.asarray(R.eval64(i))
        rms = np.sqrt((E ** 2).mean((0, 1)))
        errs = []
        ts = R.snapshot_times(i)
        for k in np.linspace(0, te.size - 1, 4).astype(int)[1:]:
            v = R.snapshot_fields(i, int(np.argmin(np.abs(ts - te[k]))), Xe[0][ix], Xe[1][ix])
            errs.append(np.abs(v - E[k, ix]).max(0) / rms)
            if not np.allclose(E[k, ix].astype(np.float32), v, rtol=1e-4, atol=1e-5 * (np.abs(v).max() + 1e-30)):
                errs.append(np.full(4, np.inf))
        d = ic_fields(flow, Xe[0][ix], Xe[1][ix])
        ic = np.stack([d[k] for k in NAMES], -1)
        S = R.sensors(i)
        js = np.arange(1, S["t"].size, 97)
        sv = R.sensor_values(i, np.repeat(S["X"][0][:32], js.size), np.repeat(S["X"][1][:32], js.size),
                             np.tile(S["t"][js], 32)).reshape(32, js.size, 4)
        res[str(i)] = dict(snapshot_vs_eval64_max_rel=np.max(errs, 0).tolist(),
                           ic_vs_eval64_max_rel=(np.abs(ic - E[0, ix]).max(0) / np.where(rms > 0, rms, 1)).tolist(),
                           sensor_nodes_exact=bool(np.array_equal(sv, np.transpose(S["q"][js][:, :32], (1, 0, 2)))))
        print(flow.key, i, json.dumps(res[str(i)]), flush=True)
    return res


def file_entry(path):
    return dict(sha256=sha256(path), bytes=path.stat().st_size)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Post-processing of one DNS flow.")
    ap.add_argument("flow", choices=sorted(FLOWS))
    ap.add_argument("--root", type=Path, required=True, help="data root holding <flow>/Re<k>/ and validation.json")
    a = ap.parse_args(argv)
    t0 = time.time()
    flow = FLOWS[a.flow]
    root = a.root / flow.key
    P = point_sets(flow)
    scales, resid = scales_exact(flow, root)
    (root / "scales.json").write_text(json.dumps(scales))
    plan = plan_dns(flow, root)
    (root / "plan.json").write_text(json.dumps(plan, indent=1))
    _, p0h = initial_pressure(flow.key, N0)
    np.savez(root / "ic_p0.npz", n0=N0, L=flow.L, p0_hat=p0h, layout="rfft2 of p(t=0) on x_i = i L / n0 (ij)")
    runs, files = {}, {}
    for k in range(9):
        rj = json.loads((root / f"Re{k}" / "run.json").read_text())
        runs[str(k)] = {kk: rj[kk] for kk in ("Re", "split", "n", "cfl", "run", "wall_s_total", "time_grid",
                                              "steps_per_interval", "max_speed", "tail_max", "interp_rel_err_grid4801",
                                              "interp_rel_err_grid2401", "interp_rel_err_grid4801_cubic",
                                              "pointeval_rel_err_grid_nodes", "budget", "ic_rel_err")}
        for f, v in rj["files"].items():
            files[f"Re{k}/{f}"] = v
        runs[str(k)]["Re_integrated"] = rj["Re"]
        runs[str(k)]["Re"] = flow.re_list[k]
    for f in ("scales.json", "plan.json", "ic_p0.npz"):
        files[f] = file_entry(root / f)
    conv = json.loads((root / "convergence" / "convergence.json").read_text())
    comp_p = root / "companion" / "companion.json"
    companion = json.loads(comp_p.read_text()) if comp_p.exists() else {}
    selftest = self_test(flow, root)
    (root / "selftest.json").write_text(json.dumps(selftest, indent=1))
    companion_file = ["companion/companion.json"] if comp_p.exists() else []
    for f in ["selftest.json", "convergence/convergence.json"] + companion_file:
        files[f] = file_entry(root / f)
    for sub in sorted((root / "convergence").glob("n*_cfl*")) + sorted((root / "companion").glob("Re*_n*")):
        for f in sorted(sub.rglob("*")):
            if f.is_file():
                files[str(f.relative_to(root))] = file_entry(f)
    val = json.loads((a.root / "validation.json").read_text())
    worst = lambda name: max(max(v for v in r[name].values() if v == v) for r in runs.values())  # noqa: E731
    manifest = dict(
        case_key=flow.key, label=flow.label, title=flow.title, engineering_analogue=flow.analogue,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        equations=("div u = 0; u_t + (u.grad)u = -grad p + (1/Re) lap u + Ri th e_y + f; "
                   "th_t + u.grad th + N2 v = (1/(Re Pr)) lap th + q (WANO's system, e_up = e_y)"),
        domain=dict(box=flow.domain, periodic=["x", "y"]),
        parameters=dict(Ri=flow.Ri, N2=flow.N2, Pr=flow.Pr, re_list=flow.re_list,
                        re_list_note=("WANO's re_grid(100, sqrt 2) floats; runs record Re_integrated, equal to them "
                                      "within 4.4e-16 relative"), train_re_index=list(TRAIN_K),
                        test_re_index=list(TEST_K), T=flow.T, T_rule=flow.T_rule,
                        T_rule_values=flow.params.get("T_rule_values"),
                        case_params={k: v for k, v in flow.params.items() if k != "T_rule_values"}),
        initial_condition=dict(
            analytic=flow.ic_text,
            p0_series=dict(file="ic_p0.npz", n0=N0, rel_diff_n0_128_vs_256=p0_convergence(flow)),
            dns_vs_analytic_at_t0_max_rel=dict(
                (f, max(r["ic_rel_err"][f] for r in runs.values())) for f in NAMES)),
        forcing=flow.forcing_text,
        numerics=dict(
            method="Fourier pseudo-spectral, vorticity-streamfunction, 2/3-rule truncation of state, IC, forcing and "
                   "every quadratic product; pressure from the Poisson equation (zero mean)",
            time_integration="Lawson integrating-factor RK4 (exact viscous/diffusive factors), CFL-adaptive, landing "
                             "exactly on every stop; dt_cfl = cfl / (max|u|/dx + max|v|/dy), dt <= dt_max",
            precision="float64 state and point series; float32 snapshot grids",
            resolution=dict(n_per_Re={k: r["n"] for k, r in runs.items()},
                            tail_max_per_Re={k: r["tail_max"] for k, r in runs.items()}, decision=conv.get("decision")),
            cfl=runs["8"]["cfl"],
            time_derivatives="from the right-hand side of the semi-discrete system at every stop (u, v, p, th)",
            point_values="exact Fourier sums over the retained modes (no spatial interpolation error)",
            time_interpolation="quintic Hermite from (q, dq/dt, d2q/dt2) on the 4801-time grid (sensors)"),
        convergence=dict(top_Re_ladder=conv, per_Re_companions=companion),
        validation=val,
        checks=dict(
            interp_rel_err_grid4801_max=worst("interp_rel_err_grid4801"),
            interp_rel_err_grid2401_max=worst("interp_rel_err_grid2401"),
            pointeval_rel_err_grid_nodes_max=worst("pointeval_rel_err_grid_nodes"),
            selftest=dict(
                snapshot_vs_eval64_max_rel=max(max(v["snapshot_vs_eval64_max_rel"]) for v in selftest.values()),
                ic_vs_eval64_max_rel=max(max(v["ic_vs_eval64_max_rel"]) for v in selftest.values()),
                sensor_nodes_exact=all(v["sensor_nodes_exact"] for v in selftest.values())),
            budget_inst_rel_max=max(max(r["budget"]["inst_rel_kinetic"], r["budget"]["inst_rel_thermal"])
                                    for r in runs.values()),
            budget_integrated_rel_max=max(max(r["budget"]["int_kinetic"]["rel"], r["budget"]["int_thermal"]["rel"])
                                          for r in runs.values()),
            residual_at_scale_points=resid),
        plan=dict(file="plan.json", sigma1=plan["sigma1"], N=plan["N"], edges=plan["edges"]),
        wano_points=dict(
            sensors=("32 Sobol (seed 4242) = sensors.npz X[:, :32]; 16 held-out validation sensors (seed 777) = "
                     "X[:, 32:]"),
            sigma_times="linspace(0, T, 2401) = sensors.npz t[0:4801:2]",
            evaluation="16384 Sobol (seed 12345) x linspace(0, T, 201) = t[0:4801:24] x 9 Re -> Re<k>/eval64.npy and "
                       "Re<k>/eval_ref/Re_<k>_<signature>.npy (WANO's evaluation-cache format, float32)",
            eval_signatures={str(k): v for k, v in P["eval_sig"].items()}),
        runs=runs,
        files=files,
        timing=dict(total_run_wall_s=sum(r["wall_s_total"] for r in runs.values()), postprocess_wall_s=None))
    manifest["timing"]["postprocess_wall_s"] = time.time() - t0
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(dict(flow=flow.key, sigma1=plan["sigma1"], N=plan["N"], residual=resid,
                          interp=manifest["checks"]["interp_rel_err_grid4801_max"]), indent=1))


if __name__ == "__main__":
    main()
