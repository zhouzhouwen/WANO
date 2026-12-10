"""Train one method on one flow, evaluate it at the 9 Re and write the run file.

    python scripts/train.py --flow T5_tg_chirp_sweep --method wano --lr 2e-3
    python scripts/train.py --flow T5_tg_chirp_sweep --method wano --no-guard          # always the split chain
    python scripts/train.py --flow T5_tg_chirp_sweep --method single --steps-factor 1.2  # equal GPU time
    python scripts/train.py --flow T1_lamb_oseen_shuttle --method single --no-time-cap  # no time-bandwidth cap
    python scripts/train.py --flow T5_tg_chirp_sweep --method equal                    # equal windows

Writes <results>/<flow>/<name>.json (plan, run meta and the evaluation; name = <label>_lr<lr>_seed<seed>, e.g.
wano_noguard_lr2e-3_seed0, or single_x1.2_nocap_lr1e-3_seed0 with --steps-factor 1.2 --no-time-cap) and keeps the
weights and training logs in <runs>/<flow>/<name>/. Settings other than the paper's (--window-steps, --config) are
appended to the name (_ws<steps>, _cfg<hash>). A finished window is reused when the command is repeated. Exit code 2 if
a window diverged (the run then uses its last finite snapshot).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def parse_config(pairs, cfg_cls):
    """--config KEY=VALUE pairs as TrainConfig overrides, typed like the field defaults."""
    types = {f.name: type(f.default) for f in dataclasses.fields(cfg_cls)}
    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        if k not in types:
            raise SystemExit(f"--config: unknown TrainConfig field {k!r}")
        out[k] = (v.lower() in ("1", "true", "yes")) if types[k] is bool else types[k](v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--flow", required=True, help="one of the 29 benchmark flows or the 15 DNS flows")
    ap.add_argument("--method", required=True, choices=["wano", "single", "equal"])
    ap.add_argument("--no-guard", action="store_true", help="wano: split even when sigma1 < 0.8")
    ap.add_argument("--steps-factor", type=float, default=1.0, help="single: steps = round(factor x N x window steps)")
    ap.add_argument("--no-time-cap", action="store_true",
                    help="single: time bandwidth max(1, 1.5 kappa_t_hat) instead of clip(1.5 kappa_t_hat, 1, 48)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0, help="training seed: weights, Fourier features, pools and batches")
    ap.add_argument("--window-steps", type=int, default=3000, help="optimizer steps per window (3000 in the paper)")
    ap.add_argument("--config", action="append", default=[], metavar="KEY=VALUE", help="override a TrainConfig field")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads of torch")
    ap.add_argument("--results", type=Path, default=REPO / "results", help="run files")
    ap.add_argument("--runs", type=Path, default=REPO / "runs", help="weights and training logs")
    ap.add_argument("--cache", type=Path, default=REPO / "cache",
                    help="evaluation references, scales of flows without data/scales")
    ap.add_argument("--data-dir", type=Path, help="data folder holding dns/ (default: $WANO_DATA_DIR or ./data)")
    ap.add_argument("--no-resume", action="store_true", help="retrain windows that already have a checkpoint")
    ap.add_argument("--no-eval", action="store_true", help="train only")
    a = ap.parse_args(argv)
    if a.no_guard and a.method != "wano":
        ap.error("--no-guard applies to --method wano only")
    if a.steps_factor != 1.0 and a.method != "single":
        ap.error("--steps-factor applies to --method single only")
    if a.no_time_cap and a.method != "single":
        ap.error("--no-time-cap applies to --method single only")
    if a.data_dir is not None:
        os.environ["WANO_DATA_DIR"] = str(a.data_dir.resolve())

    import torch
    from wano.cases import lookup
    from wano.chain import run_method
    from wano.evaluate import evaluate_run
    from wano.trainer import TrainConfig

    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    case = lookup(a.flow)
    device = torch.device(a.device)
    cfg = TrainConfig(lr=a.lr, seed=a.seed, **parse_config(a.config, TrainConfig))
    t0 = time.time()
    run = run_method(case, a.method, cfg, a.runs, device, guard=not a.no_guard, steps_factor=a.steps_factor,
                     window_steps=a.window_steps, resume=not a.no_resume, cache_dir=a.cache, time_cap=not a.no_time_cap)
    m = run.meta
    print(f"[{a.flow} | {m['name']}] sigma1 {m['plan']['sigma1']:.3f}, N {m['plan']['N']}: {m['trained']}, "
          f"{m['steps_total']} steps in {m['wall_train_s'] / 60:.1f} min", flush=True)
    out = dict(meta=m)
    if not a.no_eval:
        out["eval"] = evaluate_run(case, run.windows, a.cache)
        for r in out["eval"]["per_re"].values():
            if r["split"] != "train":
                e = {k: (f"{v['mean_rel']:.3f}" if v else "  -  ") for k, v in r["metrics"].items()}
                print(f"  Re {r['Re']:8.1f} [{r['split']}]  velocity {e['velocity']}  p {e['p']}  th {e['th']}",
                      flush=True)
    path = a.results / a.flow / f"{m['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(out)); tmp.replace(path)
    rel = os.path.relpath(path)
    print(f"[{a.flow} | {m['name']}] wrote {path if rel.startswith('..') else rel} ({(time.time() - t0) / 60:.1f} min)",
          flush=True)
    if m["diverged_models"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
