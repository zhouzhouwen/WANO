"""Generate the DNS data of the paper: the solver validation, the 135 production runs (15 flows x 9 Re), the
convergence and companion runs, then the convergence analysis and the post-processing of each flow.

    python dns/generate.py --root data/dns --procs 16                 # everything
    python dns/generate.py --root data/dns --flows DNS1_osc_heat      # one flow
    python dns/generate.py --root data/dns --dry                      # print the job list

Runs are processes with one FFT thread each, started longest first, --procs at a time; a run whose run.json exists
is skipped, so the command can be repeated after an interruption. CPU only. Run times of the paper's data (wall time
of each run, summed; DNS4-DNS15 ran with many runs sharing the machine): DNS1 14.12 h of production runs + 0.70 h of
convergence and companion runs, DNS2 23.78 h + 5.04 h, DNS3 6.96 h + 5.95 h, DNS4-DNS15 1.3 to 5.6 h + 0.5 to 1.7 h
each (37.70 h + 14.11 h together), 108.36 h in all; the longest run (DNS2 at Re 1600, 768^2) takes 6.2 h, so with 16
processes the whole set takes about 7 to 8 hours. Disk: about 16, 32 and 33 GB for DNS1-DNS3 and 10.5 GB for each of
DNS4-DNS15 (mostly the snapshot files); WANO itself reads 1.04 GB per flow (manifest.json, ic_p0.npz,
Re<k>/eval64.npy, Re<k>/sensors.npz).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLOWS = ("DNS1_osc_heat", "DNS2_hot_spot", "DNS3_vortices_passive", "DNS4_vortex_heat_pulse", "DNS5_pulsing_shear_mode",
         "DNS6_pulsing_shear_spots", "DNS7_pulsing_offset_mode", "DNS8_systolic_shear_spots",
         "DNS9_pulsing_offset_spots", "DNS10_travelling_heat", "DNS11_jet_front", "DNS12_patch_collapse",
         "DNS13_heat_pulse_train", "DNS14_thermal_pair", "DNS15_counterflow_heat")
# grid size n (n x n) per Re index 0..8: n_k >= n_8 (Re_k / Re_8)^(1/2) and n_k >= 256 (dissipation wavenumber of 2D
# flow ~ Re^(1/2)); n_8 from the convergence ladder at Re 1600. DNS4-DNS15 need 256^2 at every Re.
GRIDS = {"DNS1_osc_heat": (256, 256, 256, 256, 256, 320, 384, 432, 512),
         "DNS2_hot_spot": (256, 256, 288, 360, 384, 480, 576, 720, 768),
         "DNS3_vortices_passive": (256, 256, 288, 360, 384, 480, 576, 720, 768),
         **{f: (256,) * 9 for f in FLOWS[3:]}}
# convergence ladder at Re index 8: (n, cfl), light runs (the production run of Re index 8 joins it)
LADDER = {"DNS1_osc_heat": ((256, 0.25), (256, 0.5)),
          "DNS2_hot_spot": ((256, 0.25), (256, 0.5), (512, 0.5)),
          "DNS3_vortices_passive": ((256, 0.25), (256, 0.5), (512, 0.25), (512, 0.5), (768, 0.5)),
          **{f: ((192, 0.25), (192, 0.5), (256, 0.25), (288, 0.5)) for f in FLOWS[3:]}}
# companion runs below the highest Re: (Re index, n), light runs at cfl 0.5
COMPANIONS = {"DNS1_osc_heat": (), "DNS2_hot_spot": ((7, 512),),
              "DNS3_vortices_passive": ((2, 256), (3, 256), (4, 256), (5, 320), (6, 384), (7, 432)),
              **{f: () for f in FLOWS[3:]}}


def jobs(flows):
    """(flow, args of run_case.py, output folder, cost estimate) for every run."""
    out = []
    for f in flows:
        for k, n in enumerate(GRIDS[f]):
            out.append((f, [f, str(k), str(n), "--cfl", "0.5"], f"Re{k}", n ** 3))
        for n, c in LADDER[f]:
            tag = f"convergence/n{n}_cfl{c}"
            out.append((f, [f, "8", str(n), "--cfl", str(c), "--light", "--tag", tag], tag, n ** 3 / c))
        for k, n in COMPANIONS[f]:
            tag = f"companion/Re{k}_n{n}"
            out.append((f, [f, str(k), str(n), "--cfl", "0.5", "--light", "--tag", tag], tag, n ** 3))
    return out


def run_all(cmds, procs, log_dir, env):
    """Run the commands, at most procs at a time; returns the failed ones."""
    log_dir.mkdir(parents=True, exist_ok=True)
    running, failed, t0 = [], [], time.time()
    while cmds or running:
        while cmds and len(running) < procs:
            name, cmd = cmds.pop(0)
            f = open(log_dir / f"{name.replace('/', '_')}.log", "w")
            running.append((subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), name, f))
        time.sleep(5)
        for item in list(running):
            p, name, f = item
            if p.poll() is not None:
                f.close(); running.remove(item)
                if p.returncode:
                    failed.append(name)
                print(f"[{(time.time() - t0) / 3600:6.2f} h] {name}: {'ok' if p.returncode == 0 else 'FAILED'}; "
                      f"{len(cmds)} queued, {len(running)} running", flush=True)
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="data root of the DNS (WANO reads <WANO_DATA_DIR>/dns)")
    ap.add_argument("--flows", nargs="+", default=list(FLOWS), choices=FLOWS)
    ap.add_argument("--procs", type=int, default=8, help="runs at a time (one CPU thread each)")
    ap.add_argument("--dry", action="store_true", help="print the job list only")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    py = [sys.executable, "-B"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    todo = [j for j in jobs(a.flows) if not (root / j[0] / j[2] / "run.json").exists()]
    todo.sort(key=lambda j: -j[3])
    cmds = [(f"{j[0]}/{j[2]}", py + [str(HERE / "run_case.py"), *j[1], "--out", str(root), "--workers", "1"])
            for j in todo]
    if not (root / "validation.json").exists():
        cmds.insert(0, ("validation", py + [str(HERE / "validate.py"), "--out", str(root / "validation.json")]))
    if a.dry:
        for _, c in cmds:
            print(" ".join(c))
        return
    failed = run_all(cmds, a.procs, root / "logs", env)
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))
    for f in a.flows:
        for script in ("convergence.py", "postprocess.py"):
            subprocess.run(py + [str(HERE / script), f, "--root", str(root)], check=True, env=env, cwd=str(HERE))
    print("done: " + ", ".join(a.flows))


if __name__ == "__main__":
    main()
