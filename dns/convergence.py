"""Grid and time-step convergence of one DNS flow at the highest Re (index 8, Re 1600), from its light runs in
<root>/<flow>/convergence/n<n>_cfl<c>/, and per-Re resolution checks below it, from the companion runs in
<root>/<flow>/companion/Re<k>_n<n>/ (same flow and Re, a coarser grid) against the production runs <root>/<flow>/Re<k>/.

Norms (the coarser run against the finer one): the evaluation metric at the 32 training sensors (time mean over the
4801 grid times of the energy-floored relative L2, eta = 0.1, per field and for the velocity group); WANO's evaluation
metric (wano.evaluate.metrics) on the 16384 evaluation points x 201 times; the largest pointwise difference at the
sensors relative to the field RMS. Writes convergence/convergence.json and companion/companion.json.

Usage: python dns/convergence.py FLOW --root DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wano.evaluate import metrics  # noqa: E402

ETA = 0.1
NAMES = ("u", "v", "p", "th")


def sensor_metric(a, b):
    """a, b: [n_t, P, 4] -> time-mean energy-floored relative L2 per field and for the velocity (b: the reference)."""
    out = {}
    for name, idx in list(zip(NAMES, ([0], [1], [2], [3]))) + [("velocity", [0, 1])]:
        num = np.sqrt(((a[..., idx] - b[..., idx]) ** 2).sum(-1).mean(1))
        den = np.sqrt((b[..., idx] ** 2).sum(-1).mean(1))
        tot = np.sqrt((den ** 2).mean())
        out[name] = float((num / np.maximum(den, ETA * tot)).mean()) if tot > 1e-12 else None
    return out


def load(d):
    z = np.load(d / "sensors.npz")
    nt = int(json.loads((d / "run.json").read_text())["time_grid"]["n_intervals"]) + 1
    return dict(q=z["q"][:nt, :32], ev=np.load(d / "eval64.npy"), run=json.loads((d / "run.json").read_text()))


def compare(A, B):
    s = sensor_metric(A["q"], B["q"])
    m = metrics(A["ev"], B["ev"], 2)
    ev = {k: (None if v is None else dict(mean_rel=v["mean_rel"], max_rel=v["max_rel"])) for k, v in m.items()}
    rms = np.sqrt((B["q"] ** 2).mean((0, 1)))
    mx = np.abs(A["q"] - B["q"]).max((0, 1)) / np.maximum(rms, 1e-300)
    return dict(sensor_metric=s, eval_metric=ev, sensor_max_pointwise=dict(zip(NAMES, mx.tolist())),
                worst_sensor_metric=max(v for v in s.values() if v is not None),
                worst_eval_metric=max(v["mean_rel"] for v in ev.values() if v is not None))


def _summary(r, where):
    return dict(dir=where, steps=r["run"]["run"]["steps"], wall_s=r["run"]["wall_s_total"],
                max_speed=r["run"]["max_speed"], tail_max=r["run"]["tail_max"],
                interp_rel_err_grid4801=r["run"]["interp_rel_err_grid4801"], budget=r["run"]["budget"])


def ladder(key, root):
    """Convergence at Re index 8: the light runs and the production run of Re 8, compared in pairs; the decision
    record names the production grid and the difference of the next-coarser grid to it (criterion about 1e-4)."""
    d = root / key / "convergence"
    runs, where = {}, {}
    for sub in sorted(d.glob("n*_cfl*")):
        if (sub / "run.json").exists():
            n, c = sub.name[1:].split("_cfl")
            runs[(int(n), float(c))] = load(sub); where[(int(n), float(c))] = str(sub.relative_to(d.parent))
    prod = d.parent / "Re8"
    dup = None
    if (prod / "run.json").exists():                      # the production run of the highest Re joins the ladder
        r = load(prod)
        kk = (int(r["run"]["n"]), float(r["run"]["cfl"]))
        if kk in runs:                                    # a light run with the production's n and cfl
            dup = (kk, runs[kk], where[kk])
        runs[kk] = r; where[kk] = "Re8"
    res = dict(case=key, Re_index=8, pairs={},
               runs={f"n{n}_cfl{c}": dict(n=n, cfl=c, **_summary(r, where[(n, c)]))
                     for (n, c), r in sorted(runs.items())})
    if dup is not None:                                   # the same computation twice: reproducibility of the ladder
        (n, c), rl, wl = dup
        res["runs"][f"n{n}_cfl{c}_light"] = dict(n=n, cfl=c, **_summary(rl, wl))
        pr = compare(rl, runs[(n, c)])
        pr["sensor_series_bitwise_equal"] = bool(np.array_equal(rl["q"], runs[(n, c)]["q"]))
        res["pairs"][f"n{n}_cfl{c}_light_vs_Re8"] = pr
    ns = sorted({n for n, c in runs if c == 0.5})
    for a, b in zip(ns[:-1], ns[1:]):
        res["pairs"][f"n{a}_vs_n{b}"] = compare(runs[(a, 0.5)], runs[(b, 0.5)])
    if len(ns) >= 3:
        res["pairs"][f"n{ns[0]}_vs_n{ns[-1]}"] = compare(runs[(ns[0], 0.5)], runs[(ns[-1], 0.5)])
    for n in ns:
        if (n, 0.25) in runs:
            res["pairs"][f"n{n}_cfl0.5_vs_cfl0.25"] = compare(runs[(n, 0.5)], runs[(n, 0.25)])
    prod = [(n, c) for (n, c) in runs if where[(n, c)] == "Re8"]
    if prod:
        pn, pc = prod[0]
        dec = dict(n_production_Re8=pn, cfl=pc, criterion="~1e-4 in the metric-like norm at the sensors")
        lower = [n for n in ns if n < pn]
        for m in lower:
            pr = res["pairs"].get(f"n{m}_vs_n{pn}") or compare(runs[(m, 0.5)], runs[(pn, pc)])
            res["pairs"].setdefault(f"n{m}_vs_n{pn}", pr)
            dec[f"n{m}_vs_n{pn}"] = dict(sensor_metric_worst=pr["worst_sensor_metric"],
                                         eval_metric_worst=pr["worst_eval_metric"])
        tp = res["pairs"].get(f"n{ns[0]}_cfl0.5_vs_cfl0.25")
        if tp:
            e = tp["worst_sensor_metric"] * 16.0 / 15.0                      # 4th order: error(cfl 0.5) = 16/15 diff
            dec["time_step"] = dict(n=ns[0], cfl05_error_sensor_metric=e, scaled_to_production=e * (ns[0] / pn) ** 4,
                                    note="same CFL number at n_8 means a step smaller by n_0/n_8; 4th order")
        if lower:                                  # the next-coarser run within ~1e-4 of production -> production
            m = max(lower)                          # (finer, spectrally convergent) meets the criterion
            dec["meets_1e-4_criterion"] = bool(dec[f"n{m}_vs_n{pn}"]["sensor_metric_worst"] <= 1e-4)
            dec["basis"] = f"n{m} vs n{pn} (production) at Re_8, sensor metric-like norm, worst field"
        res["decision"] = dec
    (d / "convergence.json").write_text(json.dumps(res, indent=1))
    for k, v in res["pairs"].items():
        print(f"{key} {k}: sensor metric worst {v['worst_sensor_metric']:.2e} | eval metric worst "
              f"{v['worst_eval_metric']:.2e}", flush=True)
    return res


def first_exceed(A, B, thr):
    """Earliest grid time (fraction of T) at which the sensor RMS difference / whole-horizon field RMS exceeds thr."""
    t = np.linspace(0.0, 1.0, A["q"].shape[0])
    tot = np.sqrt((B["q"] ** 2).mean((0, 1)))
    d = np.sqrt(((A["q"] - B["q"]) ** 2).mean(1)) / np.maximum(tot, 1e-300)
    hit = np.nonzero((d > thr).any(1))[0]
    return None if hit.size == 0 else float(t[hit[0]])


def companions(key, root):
    """Each companion run against the production run of its Re, with the times at which their sensor difference
    first exceeds 1e-4 and 1e-2 of the field RMS."""
    root = root / key
    res = {}
    for sub in sorted((root / "companion").glob("Re*_n*")):
        if not (sub / "run.json").exists():
            continue
        k = int(sub.name[2:].split("_n")[0])
        prod = root / f"Re{k}"
        if not (prod / "run.json").exists():
            continue
        A, B = load(sub), load(prod)
        c = compare(A, B)
        T = B["run"]["T"]
        f4, f2 = first_exceed(A, B, 1e-4), first_exceed(A, B, 1e-2)
        c.update({"Re_index": k, "n_companion": A["run"]["n"], "n_production": B["run"]["n"],
                  "tail_companion": A["run"]["tail_max"], "tail_production": B["run"]["tail_max"],
                  "first_time_diff_gt_1e-4": None if f4 is None else f4 * T,
                  "first_time_diff_gt_1e-2": None if f2 is None else f2 * T})
        res[str(k)] = c
        print(f"{key} Re{k}: n{c['n_companion']} vs n{c['n_production']}: sensor metric worst "
              f"{c['worst_sensor_metric']:.2e}, eval worst {c['worst_eval_metric']:.2e}", flush=True)
    (root / "companion").mkdir(exist_ok=True)
    (root / "companion" / "companion.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grid and time-step convergence of one DNS flow.")
    ap.add_argument("flow")
    ap.add_argument("--root", type=Path, required=True, help="data root holding <flow>/")
    a = ap.parse_args(argv)
    ladder(a.flow, a.root)
    companions(a.flow, a.root)


if __name__ == "__main__":
    main()
