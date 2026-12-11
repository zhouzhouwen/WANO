"""Supplementary Tables 3a, 3b and 3c: test errors over the three training seeds, from data/paper_errors.csv.

    python scripts/paper/supp_table3.py              # a few seconds

- Supplementary Table 3a: WANO as deployed against the single network at equal GPU time by sigma1 band, by field and
  by kind of test Re. Per row, the geometric-mean test errors of the two over the test pairs of the row and the three
  seeds, and the pooled three-seed ratio (wano.statistics.pooled_seeds: a flow's log ratio is the mean over the seeds
  of its pair-mean log ratio, pair-weighted over the flows, two-level bootstrap interval over flows and seeds with the
  bootstrap seed of the band in scripts/analyze.py, BAND_BOOT_SEED), W/T/L of the three-seed flow ratios at +-2 % and
  the two-sided Wilcoxon P. A row leaves out the flows without the field.
- Supplementary Table 3b: per benchmark flow and DNS flow and per field, the test error of the single network at equal
  GPU time and of the split chain, each the geometric mean over the five test Re and the three seeds, and the same
  for the benchmark flows and the DNS flows of each sigma1 band and for all 29 benchmark and all 15 DNS flows
  (geometric means over the flows that have the field, which equal those over their test pairs and seeds).
- Supplementary Table 3c: WANO as deployed where sigma1 < 0.8 (the single network at the same steps, at its seed-0
  learning rate) over the three seeds and at seed 0, in the 8 benchmark flows and the 6 DNS flows with sigma1 < 0.8,
  and over these flows and over all 29 benchmark and all 15 DNS flows (the split chain elsewhere).

Every network runs at its seed-0 learning rate (Supplementary Table 2) at the seeds 0, 1000003 and 2000003. Errors in
percent; ratios two decimals, intervals two decimals, P as the paper prints it (scripts/paper/supp_tables.py, fmt_p);
the errors of Tables 3b and 3c with three significant figures (Python's format 'g', then plain notation).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from wano import statistics as st  # noqa: E402
from wano.keys import DNS_FLOWS, FLOWS, by_family, short  # noqa: E402

_spec = importlib.util.spec_from_file_location("wano_supp_tables", HERE / "supp_tables.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

FIELDS = (("velocity", "Velocity"), ("p", "Pressure"), ("th", "Temperature"))
KINDS = (("interp", "Interpolation Re"), ("extrap", "Extrapolation Re"))
BAND_NAMES = ("sigma1 < 0.8", "0.8 <= sigma1 < 1.2", "sigma1 >= 1.2", "all")


def fmt_sig(x, sig: int = 3) -> str:
    """x with ``sig`` significant figures in plain notation (blank for a missing value)."""
    if x is None or not math.isfinite(x):
        return ""
    xr = float(f"{x:.{sig}g}")
    return f"{xr:.{max(0, sig - 1 - int(math.floor(math.log10(abs(xr)))))}f}" if xr else "0"


def gm(values) -> float:
    v = list(values)
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


def subset(errors, field=None, split=None):
    return [e for k, e in errors.items() if (field is None or k[1] == field) and (split is None or k[2] == split)]


def runs_at(an, runs, flow, label):
    """The runs of ``label`` in ``flow`` at the three seeds, at the seed-0 pick (None where one is missing)."""
    lr = runs.pick(flow, label)
    got = [runs.at(flow, label, s, lr) for s in an.SEEDS]
    return got if all(got) else None


def table3a(an, runs):
    """Supplementary Table 3a: WANO as deployed / single network at equal GPU time, three seeds."""
    dep = an.deployed_labels(runs)
    rows, res = [], {}
    for band, (_, lo, hi) in zip(BAND_NAMES, an.BANDS):
        fl = an.band_flows(runs, FLOWS, lo, hi)
        for field, split, text in [(None, None, "All")] + [(f, None, t) for f, t in FIELDS] + \
                                  [(None, k, t) for k, t in KINDS]:
            logr, logs, cnt, em, eb = [], [], [], [], []
            for c in fl:
                a, b = runs_at(an, runs, c, dep[c]), runs_at(an, runs, c, an.SINGLE12)
                if a is None or b is None:
                    raise SystemExit(f"Supplementary Table 3a: runs at three seeds missing in {short(c)}")
                per = [st.flow_log_ratio(x["errors"], y["errors"], split=split, field=field) for x, y in zip(a, b)]
                if not all(per):                     # the flow has no such field
                    continue
                logr.append([p["log"] for p in per]); logs.append([p["sum"] for p in per])
                cnt.append([p["n"] for p in per])
                em += [e for x in a for e in subset(x["errors"], field, split)]
                eb += [e for y in b for e in subset(y["errors"], field, split)]
            r = st.pooled_seeds(np.array(logr), np.array(logs), np.array(cnt, float), seed=an.BAND_BOOT_SEED[band])
            res[(band, text)] = dict(r, error_wano=gm(em), error_single=gm(eb), n_pairs=int(np.array(cnt)[:, 0].sum()))
            w, t, lo_ = r["wtl"]
            rows.append([band if text == "All" else "", text, r["n"], res[(band, text)]["n_pairs"],
                         f"{100 * gm(em):.2f}", f"{100 * gm(eb):.2f}", T.fmt_ci(r["ratio"], r["ci"]), f"{w}/{t}/{lo_}",
                         T.fmt_p(r["wilcoxon_p"])])
    T.show("Supplementary Table 3a | Test errors by field and by Reynolds number, WANO as deployed against the single "
           "network at equal GPU time (three seeds; errors in %)",
           ["Band", "Field or test Re", "Flows", "Test pairs", "WANO", "Single network", "Ratio", "W/T/L", "P"], rows,
           right=(2, 3, 4, 5))
    return res


def table3b(an, runs):
    """Supplementary Table 3b: three-seed errors per flow and field of the single network at equal GPU time and the
    split chain: the benchmark flows by family with their band rows and the row of all 29 flows, then the DNS flows by
    sigma1 with their band rows and the row of all DNS flows."""
    rows, per, groups = [], {}, {}
    for kind, flows, order in (("Benchmark", FLOWS, by_family()),
                               ("DNS", DNS_FLOWS, sorted(DNS_FLOWS, key=runs.sigma1.get))):
        for c in order:
            a, b = runs_at(an, runs, c, an.SINGLE12), runs_at(an, runs, c, an.SPLIT)
            if a is None or b is None:
                raise SystemExit(f"Supplementary Table 3b: runs at three seeds missing in {short(c)}")
            per[c] = {(m, f): [e for x in rr for e in subset(x["errors"], f)] for m, rr in (("single", a), ("split", b))
                      for f, _ in FIELDS}
            rows.append([short(c), f"{runs.sigma1[c]:.2f}"] + [fmt_sig(100 * gm(per[c][(m, f)])) if per[c][(m, f)]
                                                                else "" for m in ("single", "split") for f, _ in FIELDS])
        for band, (_, lo, hi) in zip(BAND_NAMES, an.BANDS):
            fl = an.band_flows(runs, flows, lo, hi)
            vals = [gm(e for c in fl for e in per[c][(m, f)]) for m in ("single", "split") for f, _ in FIELDS]
            groups[(kind, band)] = vals
            name = (f"All {kind.lower() if kind == 'Benchmark' else kind} flows ({len(fl)})" if band == "all"
                    else f"{kind}, {band} ({len(fl)})")
            rows.append([name, ""] + [fmt_sig(100 * v) for v in vals])
    T.show("Supplementary Table 3b | Test errors per flow of the single network at equal GPU time and the split chain "
           "(three seeds; errors in %)", ["Flow", "sigma1"] + [f"{m}, {t}" for m in ("Single network", "Split chain")
                                                              for _, t in FIELDS], rows, right=tuple(range(1, 8)))
    return per, groups


def table3c(an, runs):
    """Supplementary Table 3c: WANO as deployed in the 8 benchmark flows and the 6 DNS flows with sigma1 < 0.8 (the
    single network at the same steps), over three seeds and at seed 0, and over these flows and over all benchmark and
    all DNS flows."""
    rows, per = [], {}
    for kind, flows in (("Benchmark", FLOWS), ("DNS", DNS_FLOWS)):
        dep = an.deployed_labels(runs, flows)
        low = sorted(an.band_flows(runs, flows, 0.0, 0.8), key=runs.sigma1.get)
        for c in flows:
            rr = runs_at(an, runs, c, dep[c])
            if rr is None:
                raise SystemExit(f"Supplementary Table 3c: runs at three seeds missing in {short(c)}")
            per[c] = {(k, f): [e for x in (rr if k == "three" else rr[:1]) for e in subset(x["errors"], f)]
                      for k in ("three", "seed0") for f, _ in FIELDS}
        for c in low:
            rows.append([short(c), f"{runs.sigma1[c]:.2f}", f"{1e3 * runs.pick(c, an.SINGLE):g}"]
                        + [fmt_sig(100 * gm(per[c][(k, f)])) if per[c][(k, f)] else ""
                           for k in ("three", "seed0") for f, _ in FIELDS])
        everything = f"All benchmark flows ({len(flows)})" if kind == "Benchmark" else f"All DNS flows ({len(flows)})"
        for name, fl in ((f"{kind}, sigma1 < 0.8 ({len(low)})", low), (everything, list(flows))):
            rows.append([name, "", ""] + [fmt_sig(100 * gm(e for c in fl for e in per[c][(k, f)]))
                                          for k in ("three", "seed0") for f, _ in FIELDS])
    T.show("Supplementary Table 3c | Test errors of WANO as deployed in the flows with sigma1 < 0.8 (errors in %; "
           "learning rate in units of 1e-3)", ["Flow", "sigma1", "lr"] + [f"{k}, {t}" for k in ("Three seeds", "Seed 0")
                                                                        for _, t in FIELDS],
           rows, right=tuple(range(1, 9)))
    return per


def main():
    an, runs, _ = T.analysis()
    res = table3a(an, runs)
    table3b(an, runs)
    table3c(an, runs)
    r = res[("all", "All")]
    print(f"\nSupplementary Note 3 | over the {r['n_pairs']} test pairs of the {r['n']} flows and the three seeds the "
          f"error fell from {100 * r['error_single']:.2f}% to {100 * r['error_wano']:.2f}%, pooled ratio "
          f"{T.fmt_res(r)}")


if __name__ == "__main__":
    main()
