"""Draw every figure of the paper from the source data in scripts/paper/source_data (CPU only).

    python scripts/paper/make_figures.py                     # Fig1-Fig9 and si/SuppFig1-si/SuppFig9 into ./figures
    python scripts/paper/make_figures.py --out DIR --only fig2 suppfig1
    python scripts/paper/make_figures.py --jobs 4            # four scripts at a time

The main figures are written as <figure folder>/Fig<n> and the Supplementary Figures as <figure folder>/si/SuppFig<n>.
The figure folder is --out, else $WANO_FIGURE_DIR, else <repository>/figures, as in wano_style.py. The formats are
those of $WANO_FIGURE_FORMATS, a comma-separated choice of pdf, png (800 dpi), svg (text kept as text) and tiff
(1200 dpi, LZW compression), default pdf,png (for example WANO_FIGURE_FORMATS=pdf,png,tiff).

Each figure script reads only its own source-data tables and flows.csv and runs on its own as well
(python scripts/paper/fig4.py). The scripts need only numpy, scipy, pandas and matplotlib. On an Intel Core i9-13900K
the 18 figures take about 5 minutes one at a time and about 2.5 minutes with --jobs 4, most of it for the
three-dimensional renders of Fig. 2, Supplementary Fig. 1 and Fig. 3.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = tuple(f"fig{i}" for i in range(1, 10))
SUPPLEMENTARY = tuple(f"suppfig{i}" for i in range(1, 10))
SCRIPTS = MAIN + SUPPLEMENTARY


def target(script: str) -> str:
    """The figure a script writes, relative to the figure folder: fig3 -> Fig3, suppfig6 -> si/SuppFig6."""
    return f"si/SuppFig{script[7:]}" if script in SUPPLEMENTARY else f"Fig{script[3:]}"


def draw(script: str, out: Path):
    """Run one figure script with the figure folder ``out``. Returns the files of its figure, the seconds it took and,
    after a failure, the end of its output. A Supplementary Figure that its script wrote beside the main figures is
    moved into si."""
    t0 = time.time()
    env = dict(os.environ, WANO_FIGURE_DIR=str(out), CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([sys.executable, "-B", str(HERE / f"{script}.py")], env=env, capture_output=True, text=True)
    if res.returncode:
        return [], time.time() - t0, res.stdout[-2000:] + res.stderr[-2000:]
    place = out / target(script)
    if script in SUPPLEMENTARY:
        place.parent.mkdir(parents=True, exist_ok=True)
        for p in out.glob(f"{place.name}.*"):
            p.replace(place.parent / p.name)
    files = sorted(p for p in place.parent.glob(f"{place.name}.*") if p.stat().st_mtime >= t0 - 1)
    return files, time.time() - t0, "" if files else f"{script}.py wrote no file {place}.*"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="figure folder (default: $WANO_FIGURE_DIR, else <repository>/figures)")
    ap.add_argument("--only", nargs="+", choices=SCRIPTS, metavar="SCRIPT", help="draw only these figures, for "
                    "example fig2 suppfig1")
    ap.add_argument("--jobs", type=int, default=1, help="figure scripts run at a time (default 1)")
    a = ap.parse_args(argv)
    out = (a.out or Path(os.environ.get("WANO_FIGURE_DIR") or HERE.parents[1] / "figures")).resolve()
    names = a.only or SCRIPTS
    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        for name, (files, seconds, error) in zip(names, pool.map(lambda s: draw(s, out), names)):
            if error:
                failed.append(name)
                print(f"{name}: failed\n{error}", flush=True)
            else:
                print(f"{name}: {target(name)} ({', '.join(p.suffix[1:] for p in files)}) in {seconds:.1f} s",
                      flush=True)
    print(f"figures in {out} ({time.time() - t0:.0f} s)")
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
