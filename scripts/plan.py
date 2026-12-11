"""Print the plan of each flow, made before any training from the training sensors: sigma1, the window count N,
whether WANO trains a single network (sigma1 < 0.8), and WANO's cuts.

    python scripts/plan.py                                  # the 29 benchmark flows (and the 15 DNS flows if present)
    python scripts/plan.py --flow I5_pulsed_lattice_switching_2d --equal
    python scripts/plan.py --list                           # the benchmark flows by family, and exit
    python scripts/plan.py --check                          # compare with the paper's plans (data/paper_plans.json)
    python scripts/plan.py --json plans.json                # write every plan (with the flow's family and timing)

The planning arithmetic (sigma1 and the dynamic programme) takes milliseconds; the time column 'data' is reading the
sensor series, i.e. evaluating the closed form (or interpolating the DNS) at the sensors, which takes up to about a
minute for the Fourier-series flows I1 and I2.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def plan_one(key):
    """One flow's plan with its timing (runs in a worker process)."""
    sys.path.insert(0, str(REPO))
    import torch
    torch.set_num_threads(1)
    from wano.cases import lookup
    from wano.planner import make_plan
    case = lookup(key)
    p = make_plan(case)
    return dict(p.summary(), family=case.family, timing=p.timing)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--flow", nargs="+", help="flow keys (default: all; the DNS flows only if their data exist)")
    ap.add_argument("--list", action="store_true", help="print the benchmark flows by family and exit")
    ap.add_argument("--equal", action="store_true", help="also print the equal-window cuts")
    ap.add_argument("--check", action="store_true", help="compare with data/paper_plans.json")
    ap.add_argument("--json", type=Path, help="write the plans to this file")
    ap.add_argument("--workers", type=int, default=4, help="processes (the flows are planned in parallel)")
    ap.add_argument("--data-dir", type=Path, help="data folder holding dns/ (default: $WANO_DATA_DIR or ./data)")
    a = ap.parse_args(argv)
    if a.data_dir is not None:
        os.environ["WANO_DATA_DIR"] = str(a.data_dir.resolve())
    from wano.cases import DNS_FLOWS, FAMILIES, FLOWS, flow_table, short
    from wano.cases.dns import data_dir
    if a.list:
        for letter, name in FAMILIES.items():
            print(f"{letter}: {name}")
            for r in flow_table():
                if r["letter"] == letter:
                    print(f"   {r['name']:3s} {r['dim']}D  {r['key']:33s} {r['title']}")
        return
    keys = a.flow or list(FLOWS) + [k for k in DNS_FLOWS if (data_dir() / "dns" / k / "manifest.json").exists()]
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(keys))),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        plans = dict(zip(keys, pool.map(plan_one, keys)))
    paper = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"] if a.check else {}
    print(f"{'flow':8s} {'sigma1':>7s} {'N':>3s}  {'decision':14s} {'data s':>7s} {'plan ms':>8s}  "
          "cuts of the split chain")
    bad = []
    for k, p in plans.items():
        decision = "single network" if p["one_network"] else f"{p['N']} windows"
        ms = 1000 * (p["timing"]["sigma1_s"] + p["timing"]["cuts_s"])
        cuts = " ".join(f"{e:.3g}" for e in p["edges"])
        print(f"{short(k):8s} {p['sigma1']:7.3f} {p['N']:3d}  {decision:14s} {p['timing']['sensor_data_s']:7.2f} "
              f"{ms:8.1f}  {cuts}")
        if a.equal:
            print(f"{'':44s}equal: " + " ".join(f"{e:.3g}" for e in p["equal_edges"]))
        if a.check and k in paper:
            ref = paper[k]
            same = (p["N"] == ref["N"] and abs(p["sigma1"] - ref["sigma1"]) <= 1e-9 * ref["sigma1"]
                    and len(p["edges"]) == len(ref["edges"])
                    and max(abs(x - y) for x, y in zip(p["edges"], ref["edges"])) <= 1e-9 * p["T"])
            if not same:
                bad.append(k)
    if a.check:
        n = sum(k in paper for k in plans)
        print(f"check against data/paper_plans.json: {n - len(bad)} of {n} plans equal"
              + (f"; different: {', '.join(bad)}" if bad else ""))
    if a.json:
        a.json.write_text(json.dumps(plans, indent=1))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
