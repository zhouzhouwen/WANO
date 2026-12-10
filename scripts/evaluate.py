"""Evaluate a trained run from its weights (a run trained with --no-eval, or elsewhere) and write its run file.

    python scripts/evaluate.py runs/T5_tg_chirp_sweep/wano_lr2e-3_seed0

The chain is rebuilt from meta.json and window_k.pt exactly as it was trained: each window with its weights, its
increment scales and its interval, the frozen hand-off from the previous window and the free pressure after a
hand-off. Writes <results>/<flow>/<name>.json with the run's meta and its errors at the 9 Re.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", type=Path, help="run folders (<runs>/<flow>/<name>)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--cache", type=Path, default=REPO / "cache", help="evaluation references")
    ap.add_argument("--data-dir", type=Path, help="data folder holding dns/ (default: $WANO_DATA_DIR or ./data)")
    a = ap.parse_args(argv)
    if a.data_dir is not None:
        os.environ["WANO_DATA_DIR"] = str(a.data_dir.resolve())

    import torch
    from wano.cases import lookup
    from wano.chain import load_run
    from wano.evaluate import evaluate_run

    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    for d in a.run_dirs:
        meta = json.loads((d / "meta.json").read_text())
        case = lookup(meta["flow"])
        run = load_run(case, d, device)
        out = dict(meta=run.meta, eval=evaluate_run(case, run.windows, a.cache))
        path = a.results / meta["flow"] / f"{meta['name']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(out)); tmp.replace(path)
        rel = os.path.relpath(path)
        print(f"[{meta['flow']} | {meta['name']}] wrote {path if rel.startswith('..') else rel}", flush=True)


if __name__ == "__main__":
    main()
