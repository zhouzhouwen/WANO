"""Supplementary Table 6 (Supplementary Note 7): the plan of the 29 benchmark flows recomputed from perturbed records
of the training sensors, with the code of the plan unchanged and no network retrained.

    python scripts/paper/sensor_robustness.py --procs 4          # every draw from the closed forms (about 10 min)
    python scripts/paper/sensor_robustness.py --draws data/sensor_robustness_draws.csv.gz    # the table (seconds)

Records. Per flow, the record the plan reads (wano.planner.make_plan): the series q of every field at the training
sensors (wano.sensors.sensor_series, the 4 training Re, 2,401 times) for sigma1, and the fields B and their central
differences D (step case.fd_ht) at the 241 times of the monitor M(t) (wano.scales.monitor_curve), cached in
<cache>/sensor_records/<flow>.npz. From a full record the plan is that of data/paper_plans.json (checked).

Tests (draws, seeds numpy.random.SeedSequence([20261207, code, flow index in wano.keys.FLOWS, draw])):
  sg0          the noise-free record with the time derivative of M(t) from a Savitzky-Golay filter (order 2, 21
               samples of the 2,401, scipy.signal.savgol_filter) instead of the central differences
  noise01/05/10  Gaussian noise of 1, 5 or 10 % of the root-mean-square value of each field over the sensors and times
               at each training Re, added to q; M(t) from the Savitzky-Golay derivative (100 draws each)
  count16/8    16 or 8 of the 32 (2D) or 64 (3D) sensors at random (200 draws each)
  count32of64  32 of the 64 sensors of the nine 3D flows (200 draws)
  clust16/8    the 16 or 8 sensors nearest a random point of the domain (periodic axes wrap; 200 draws each)
  wall16/8     the 16 or 8 sensors nearest a solid wall, in the eight flows bounded by walls (P1, P2, P4, I1, I2, I3,
               O4, O5) and, as a variant, also in S1 and S6 with their impermeable planes y = +-1 (one draw)
Each draw gives sigma1, N and the cuts (wano.sigma.sigma1, window_count, wano.partition.planned_edges).

Table 6, per test: the flows it perturbs and the draws; rho, the Spearman correlation of sigma1 with the three-seed log r
(split chain / single network at equal GPU time, data/paper_errors.csv) over the 29 flows, the unperturbed flows keeping
their sigma1, as the median over the draws with the central 95% (numpy percentiles); over the draws of the perturbed
flows the shares that keep the plan's decision (sigma1 < 0.8 or not), band (sigma1 < 0.8, 0.8 <= sigma1 < 1.2,
sigma1 >= 1.2), N, and N within one window; the shift of each interior cut from the plan's cut in units of T/N, over
the draws that keep N, as median / 95th percentile; and the (up to four) flows whose band changed most often with
their share of the draws.

The closed forms are evaluated with one thread (WANO_EXACT_THREADS=1) and numpy with one BLAS thread, as for the shipped
draws (data/sensor_robustness_draws.csv.gz), which the script then reproduces bit for bit. --draws prints the table
from a draws file; --write-draws FILE writes the draws it computes; --flows, --tests and --max-draws (the first draws
of each test) restrict the computation.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["WANO_EXACT_THREADS"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from wano.keys import FLOWS, short  # noqa: E402
from wano.partition import planned_edges  # noqa: E402
from wano.sigma import ETA, sigma1, window_count  # noqa: E402

BASE_SEED = 20261207
N_MONITOR = 241
TESTS = {
    "sg0": dict(kind="sg0", draws=1),
    "noise01": dict(kind="noise", level=0.01, draws=100, code=1),
    "noise05": dict(kind="noise", level=0.05, draws=100, code=5),
    "noise10": dict(kind="noise", level=0.10, draws=100, code=10),
    "count16": dict(kind="count", k=16, draws=200, code=16),
    "count8": dict(kind="count", k=8, draws=200, code=8),
    "count32of64": dict(kind="count", k=32, draws=200, code=32, dims=(3,)),
    "clust16": dict(kind="clust", k=16, draws=200, code=116),
    "clust8": dict(kind="clust", k=8, draws=200, code=108),
    "wall16": dict(kind="wall", k=16, draws=1),
    "wall8": dict(kind="wall", k=8, draws=1),
}
# solid walls of the flows bounded by walls: (axis, coordinate) of a plane, ("r", 1.0) for a pipe wall
WALLS = {
    "P1_womersley_heat": [(1, -1.0), (1, 1.0)],
    "I3_surge_channel_heat_2d": [(1, -1.0), (1, 1.0)],
    "P2_womersley_pipe_heat_3d": [("r", 1.0)],
    "I1_surge_pipe_heat_3d": [("r", 1.0)],
    "P4_stokes_beats": [(1, 0.0)],
    "I2_couette_startstop_heat_2d": [(1, 0.0), (1, 1.5)],
    "O4_couette_startup_gust": [(1, 0.0), (1, 1.0)],
    "O5_mms_rb_onset": [(1, 0.0), (1, 1.0)],
}
WALLS_VARIANT = {"S1_shear_echo_2d": [(1, -1.0), (1, 1.0)], "S6_couette_filaments": [(1, -1.0), (1, 1.0)]}
SG = dict(window_length=21, polyorder=2, deriv=1, mode="interp")
# the rows of Supplementary Table 6: (row, label, test, flows the row perturbs: None = every flow the test ran)
ROWS = (("plan", "None (the plan)", None, None),
        ("sg0", "Savitzky-Golay derivative, no noise", "sg0", None),
        ("noise01", "Noise 1%", "noise01", None), ("noise05", "Noise 5%", "noise05", None),
        ("noise10", "Noise 10%", "noise10", None),
        ("count16", "16 random sensors", "count16", None), ("count8", "8 random sensors", "count8", None),
        ("count32of64", "32 of 64 sensors", "count32of64", None),
        ("clust16", "16 clustered sensors", "clust16", None), ("clust8", "8 clustered sensors", "clust8", None),
        ("wall16", "16 sensors nearest a wall", "wall16", tuple(WALLS)),
        ("wall8", "8 sensors nearest a wall", "wall8", tuple(WALLS)),
        ("wall16v", "16 sensors nearest a wall, with S1 and S6", "wall16", tuple(WALLS) + tuple(WALLS_VARIANT)),
        ("wall8v", "8 sensors nearest a wall, with S1 and S6", "wall8", tuple(WALLS) + tuple(WALLS_VARIANT)))


# ------------------------------------------------ records and plans ------------------------------------------------
def make_record(key: str, cache: Path) -> Path:
    """The sensor record of a flow (module docstring), cached as <cache>/sensor_records/<key>.npz."""
    path = cache / "sensor_records" / f"{key}.npz"
    if path.exists():
        return path
    from wano.cases import lookup
    from wano.exact import fields_np
    from wano.sampling import train_re
    from wano.sensors import sensor_points, sensor_series
    case = lookup(key)
    X = sensor_points(case)
    q = sensor_series(case, X)
    tr = train_re(case)
    ts = np.linspace(0.0, case.T, N_MONITOR)
    ht = float(case.fd_ht)
    n = X[0].size
    B = np.zeros((len(tr), ts.size, n, q.shape[3])); D = np.zeros_like(B)
    for ir, Re in enumerate(tr):
        for it, t in enumerate(ts):
            tt = np.full(n, t)
            fp, fm = fields_np(case, X, tt + ht, Re), fields_np(case, X, tt - ht, Re)
            B[ir, it] = fields_np(case, X, tt, Re)
            D[ir, it] = (fp - fm) / (2 * ht)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{key}.{os.getpid()}.tmp.npz")
    np.savez(tmp, T=float(case.T), dim=case.dim, domain=np.asarray(case.domain, float), has_mask=case.mask is not None,
             periodic=np.asarray(case.extra.get("periodic", ()), int), X=np.stack(X), q=q, B=B, D=D)
    os.replace(tmp, path)
    return path


def load_record(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def monitor(B, D):
    """M(t) of wano.scales.monitor_curve from the fields B and their time derivatives D at the sensors, both
    [n_re, n_t, n_sensors, F] at the monitor times; the energy floor uses the mean over Re and monitor times of the
    sensor-mean energy, as wano.sensors.sensor_scales does on the same grid."""
    E = np.mean(B ** 2, 2)
    Ebar = E.mean((0, 1))
    active = Ebar > 1e-18 * max(Ebar.max(), 1e-300)
    den = np.maximum(np.maximum(E, ETA ** 2 * Ebar), 1e-300)
    M2 = np.mean((np.mean(D ** 2, 2) / den)[..., active], -1)
    return np.sqrt(M2.mean(0))


def plan_from(q, B, D, T):
    s1 = sigma1(q, T)
    N = window_count(s1)
    return s1, N, np.asarray(planned_edges(np.linspace(0.0, T, N_MONITOR), monitor(B, D), N), float)


def sg_plan(qn, T):
    """sigma1 and the cuts with the Savitzky-Golay derivative of the 2,401-time series, sampled at the monitor
    times."""
    from scipy.signal import savgol_filter
    s1 = sigma1(qn, T)
    N = window_count(s1)
    D = savgol_filter(qn, delta=T / 2400.0, axis=1, **SG)[:, ::10]
    return s1, N, np.asarray(planned_edges(np.linspace(0.0, T, N_MONITOR), monitor(qn[:, ::10], D), N), float)


def rng_of(code, i_flow, draw):
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, code, i_flow, draw]))


def wall_distance(rec, key):
    X = rec["X"]
    d = np.full(X.shape[1], np.inf)
    for ax, c in WALLS.get(key) or WALLS_VARIANT[key]:
        d = np.minimum(d, 1.0 - np.sqrt(X[0] ** 2 + X[1] ** 2) if ax == "r" else np.abs(X[ax] - c))
    return d


def random_point(rng, rec):
    while True:
        P = np.array([rng.uniform(lo, hi) for lo, hi in rec["domain"]])
        if not bool(rec["has_mask"]) or P[0] ** 2 + P[1] ** 2 <= 1.0:
            return P


def nearest(rec, P, k):
    X = rec["X"]
    dx = np.abs(X - P[:, None])
    for a in rec["periodic"]:
        L = rec["domain"][a][1] - rec["domain"][a][0]
        dx[a] = np.minimum(dx[a], L - dx[a])
    return np.sort(np.argsort(np.sqrt(np.sum(dx ** 2, 0)), kind="stable")[:k])


def encode_cuts(edges, T):
    """The window edges as indices on the 241 monitor times, 'c' for a first window capped at T/8 off that grid."""
    t = np.linspace(0.0, T, N_MONITOR)
    out = []
    for e in edges:
        i = int(np.clip(np.searchsorted(t, e), 0, N_MONITOR - 1))
        i = i if t[i] == e else (i - 1 if i and t[i - 1] == e else None)
        if i is None:
            assert e == T / 8, (e, T)
            out.append("c")
        else:
            out.append(str(i))
    return ";".join(out)


def decode_cuts(text, T):
    t = np.linspace(0.0, T, N_MONITOR)
    return np.array([T / 8 if s == "c" else t[int(s)] for s in text.split(";")])


def job(args):
    """Every draw of one test of one flow: rows (test, flow, draw, sigma1, N, cuts)."""
    test, key, path, max_draws = args
    spec = TESTS[test]
    rec = load_record(path)
    q, B0, D0, T = rec["q"], rec["B"], rec["D"], float(rec["T"])
    i_flow = FLOWS.index(key)
    nd = spec["draws"] if max_draws is None else min(spec["draws"], max_draws)
    rms = np.sqrt(np.mean(q ** 2, axis=(1, 2))) if spec["kind"] == "noise" else None
    rows = []
    for d in range(nd):
        if spec["kind"] == "sg0":
            s1, N, e = sg_plan(q, T)
        elif spec["kind"] == "noise":
            z = rng_of(spec["code"], i_flow, d).standard_normal(q.shape)
            s1, N, e = sg_plan(q + spec["level"] * rms[:, None, None, :] * z, T)
        else:
            if spec["kind"] == "count":
                idx = np.sort(rng_of(spec["code"], i_flow, d).choice(q.shape[2], spec["k"], replace=False))
            elif spec["kind"] == "clust":
                idx = nearest(rec, random_point(rng_of(spec["code"], i_flow, d), rec), spec["k"])
            else:
                idx = np.sort(np.argsort(wall_distance(rec, key), kind="stable")[:spec["k"]])
            s1, N, e = plan_from(q[:, :, idx, :], B0[:, :, idx, :], D0[:, :, idx, :], T)
        rows.append((test, short(key), d, repr(float(s1)), int(N), encode_cuts(e, T)))
    return rows


def jobs_for(tests, flows):
    out = []
    for test in tests:
        for key in flows:
            spec = TESTS[test]
            if (3 if key.endswith("_3d") else 2) not in spec.get("dims", (2, 3)):
                continue
            if spec["kind"] == "wall" and key not in WALLS and key not in WALLS_VARIANT:
                continue
            out.append((test, key))
    return out


def compute(tests, flows, cache: Path, procs: int, max_draws=None):
    """Records of the flows, a check of their plans against data/paper_plans.json, then every draw."""
    plans = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, procs)) as ex:
        paths = dict(zip(flows, ex.map(make_record, flows, [cache] * len(flows))))
        print(f"records of {len(flows)} flows in {cache / 'sensor_records'} ({time.time() - t0:.0f} s)", flush=True)
        for key in flows:
            rec = load_record(paths[key])
            s1, N, e = plan_from(rec["q"], rec["B"], rec["D"], float(rec["T"]))
            p = plans[key]
            assert s1 == p["sigma1"] and N == p["N"] and np.array_equal(e, np.asarray(p["edges"])), key
        print(f"plans from the records equal data/paper_plans.json in all {len(flows)} flows", flush=True)
        todo = jobs_for(tests, flows)
        rows = []
        for r in ex.map(job, [(t, k, paths[k], max_draws) for t, k in todo]):
            rows += r
    print(f"{len(todo)} jobs, {len(rows)} draws ({time.time() - t0:.0f} s)", flush=True)
    order = {t: i for i, t in enumerate(TESTS)}
    rows.sort(key=lambda r: (order[r[0]], FLOWS.index(next(k for k in FLOWS if short(k) == r[1])), r[2]))
    return rows


HEAD = ("test", "flow", "draw", "sigma1", "N", "cuts")


def write_draws(rows, path: Path):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEAD)
    w.writerows(rows)
    data = buf.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
            g.write(data)
    else:
        path.write_bytes(data)


def read_draws(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as f:
        r = csv.reader(f)
        assert tuple(next(r)) == HEAD
        return [(t, fl, int(d), s, int(n), c) for t, fl, d, s, n, c in r]


# ------------------------------------------------ Supplementary Table 6 ------------------------------------------------
def three_seed_log_r():
    """The three-seed log r of the 29 flows (scripts/analyze.py, section 5), in the order of wano.keys.FLOWS."""
    import importlib.util
    from wano.runs import read_error_table
    spec = importlib.util.spec_from_file_location("wano_analyze", REPO / "scripts" / "analyze.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    runs = an.Runs(read_error_table(REPO / "data" / "paper_errors.csv"))
    names, logr, _, _ = an.seed_matrix(runs, FLOWS, an.SPLIT, an.SINGLE12)
    assert names == list(FLOWS)
    return logr.mean(1)


def band(s1):
    s1 = np.asarray(s1, float)
    return np.where(s1 < 0.8, 0, np.where(s1 < 1.2, 1, 2))


def table9(rows, log_r=None):
    """The rows of Supplementary Table 6 from the draws (dict per row and its printed cells)."""
    from scipy.stats import spearmanr
    plans = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]
    log_r = three_seed_log_r() if log_r is None else log_r
    ids = [short(k) for k in FLOWS]
    s0 = np.array([plans[k]["sigma1"] for k in FLOWS]); N0 = np.array([plans[k]["N"] for k in FLOWS])
    E0 = [np.asarray(plans[k]["edges"]) for k in FLOWS]; T = [float(plans[k]["edges"][-1]) for k in FLOWS]
    by = {}
    for t, fl, d, s, n, c in rows:
        by.setdefault(t, {}).setdefault(fl, {})[d] = (float(s), n, c)
    out = []
    for rid, label, test, touched in ROWS:
        if test is None:
            rho = spearmanr(s0, log_r).statistic
            out.append(dict(row=rid, label=label, flows=None, draws=1, rho=[rho], cells=[label, "", "1", f"{rho:.3f}"]
                            + [""] * 6))
            continue
        got = by.get(test, {})
        tested = [j for j, i in enumerate(ids) if i in got and (touched is None or FLOWS[j] in touched)]
        if not tested:
            continue
        nd = min(len(got[ids[j]]) for j in tested)
        S = np.tile(s0, (nd, 1)); N = np.tile(N0, (nd, 1)); shifts = []
        for j in tested:
            for d in range(nd):
                s, n, c = got[ids[j]][d]
                S[d, j], N[d, j] = s, n
                if n == N0[j]:
                    e = decode_cuts(c, T[j])
                    shifts.extend((np.abs(e[1:-1] - E0[j][1:-1]) / (T[j] / N0[j])).tolist())
        rho = np.array([spearmanr(S[d], log_r).statistic for d in range(nd)])
        sub = np.array(tested)
        keep_dec = ((S < 0.8) == (s0 < 0.8)[None, :])[:, sub].mean()
        keep_band = (band(S) == band(s0)[None, :])[:, sub].mean()
        keep_N = (N == N0[None, :])[:, sub].mean()
        within1 = (np.abs(N - N0[None, :]) <= 1)[:, sub].mean()
        sh = np.array(shifts)
        chg = 1 - (band(S) == band(s0)[None, :]).mean(0)
        order = [j for j in np.argsort(-chg, kind="stable") if chg[j] > 0]
        changes = ", ".join(f"{ids[j]} {round(float(chg[j]), 3):.2f}" for j in order[:4]) or "None"
        med, lo, hi = float(np.median(rho)), float(np.percentile(rho, 2.5)), float(np.percentile(rho, 97.5))
        cells = [label, str(len(tested)), str(nd), f"{med:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if nd > 1 else ""),
                 f"{100 * keep_dec:.1f}", f"{100 * keep_band:.1f}", f"{100 * keep_N:.1f}", f"{100 * within1:.1f}",
                 f"{np.percentile(sh, 50):.2f} / {np.percentile(sh, 95):.2f}" if sh.size else "", changes]
        out.append(dict(row=rid, label=label, flows=len(tested), draws=nd, rho=rho.tolist(), cells=cells))
    return out


def print_table(table):
    head = ["Test", "Flows", "Draws", "rho", "Decision kept (%)", "Band kept (%)", "N kept (%)",
            "N within one (%)", "Cut shift (T/N)", "Band changes (share of draws)"]
    rows = [head] + [r["cells"] for r in table]
    width = [max(len(r[i]) for r in rows) for i in range(len(head))]
    print("\nSupplementary Table 6 | The plan under sensor noise, fewer sensors, and other sensor placements")
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draws", type=Path, help="print the table from this draws file instead of computing the draws")
    ap.add_argument("--write-draws", type=Path, metavar="FILE", help="write the computed draws (.csv or .csv.gz)")
    ap.add_argument("--flows", nargs="+", help="flow keys or names (default: the 29 benchmark flows)")
    ap.add_argument("--tests", nargs="+", choices=list(TESTS), help="the tests (default: all)")
    ap.add_argument("--max-draws", type=int, help="only the first draws of each test")
    ap.add_argument("--procs", type=int, default=4, help="processes (default 4)")
    ap.add_argument("--cache", type=Path, default=REPO / "cache", help="folder of the sensor records")
    a = ap.parse_args(argv)
    if a.draws:
        rows = read_draws(a.draws)
    else:
        names = {short(k): k for k in FLOWS}
        flows = [names.get(f, f) for f in a.flows] if a.flows else list(FLOWS)
        rows = compute(a.tests or list(TESTS), flows, a.cache, a.procs, a.max_draws)
        if a.write_draws:
            write_draws(rows, a.write_draws)
            print(f"wrote {a.write_draws}")
    table = table9(rows)        # the rows of Supplementary Table 6
    print_table(table)
    return rows, table


if __name__ == "__main__":
    main()
