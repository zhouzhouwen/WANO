# Data

| Path | Content |
|---|---|
| `scales/<flow>.json` | Per-flow scales of the 29 benchmark flows and the 15 DNS flows: field RMS, residual normalizers, Fourier bandwidths, and the field energy and rate-of-change monitor at the training Re on 241 times. `wano/scales.py` computes them for a closed-form flow, `dns/postprocess.py` for a DNS flow. |
| `paper_plans.json` | σ₁, N, the single-network decision, WANO's window edges and the equal-window edges of the 29 benchmark flows and the 15 DNS flows, as stored by the paper's training runs. `scripts/plan.py --check` and `tests/test_planner.py` compare the planner with it. |
| `paper_errors.csv` | The errors of the paper's 1039 training runs (`scripts/paper_runs.csv`), one row per run and Reynolds number. |
| `sensor_robustness_draws.csv.gz` | Every draw of the sensor-robustness study of Supplementary Note 7 (29 benchmark flows; noise, fewer sensors, clustered and near-wall sensors): per test, flow and draw, sigma1, N and the cuts. `scripts/paper/sensor_robustness.py` recomputes it from the closed forms and prints Supplementary Table 6 from it. |
| `dns/` | The DNS data, archived at https://doi.org/10.5281/zenodo.25051233 and not kept in git (see below). |

`paper_errors.csv` has the columns flow, label (`wano_noguard` for the split chain, `single`, `single_x1.2`, `equal`,
and `single_nocap`, `single_x1.2_nocap` for the single networks without the cap of their time bandwidth; for the
fixed 30,000-step check `wano_noguard_ws<steps>`, the split chain at <steps> steps per window, and `single_x<factor>`,
the single network with that steps factor), lr, seed,
sigma1, re_index, Re, split (train, interp or extrap) and the error mean_rel of the field groups velocity, p and th
(empty where a flow has no pressure). Floats are written exactly, so `scripts/analyze.py` gives the same numbers from
this table as from the run files, and `scripts/analyze.py --results DIR --export-errors FILE` writes the same table
for new runs.

## DNS data

The paper's DNS data are archived at https://doi.org/10.5281/zenodo.25051233 as 15 tars, one per flow (15.6 GB), with their
SHA256SUMS. Extract the tars into `data/` (each unpacks to `dns/<flow>/`), or extract them elsewhere and point
`WANO_DATA_DIR` (or `--data-dir`) to the folder that holds `dns/`.

WANO reads a manifest and 14 files per flow, 1.04 GB:

```
dns/<flow>/manifest.json          parameters (T, Pr, Ri, N2, Re list, flow parameters) and the sha256 of every file
dns/<flow>/ic_p0.npz              Fourier coefficients of the initial pressure
dns/<flow>/Re<k>/sensors.npz      k = 1, 3, 5, 7 (training Re): the sensor series with their time derivatives
dns/<flow>/Re<k>/eval64.npy       k = 0 ... 8: the evaluation set, 201 times x 16384 points x (u, v, p, th)
```

Each file is checked against its sha256 in the manifest when it is first opened. `dns/generate.py` regenerates the
data together with the full output of every run (snapshots, diagnostics and convergence runs, about 16, 32 and 33 GB
for DNS1-DNS3 and 10.5 GB for each of DNS4-DNS15), and `python dns/deposit.py --root <generated data> --out <folder>`
packs the files above (`--tar` adds one tar per flow and SHA256SUMS, the form of the archive).

Every run file records whether it used the paper's DNS data (`meta.grid.paper_data`), recognized by the sha256 of the
14 files of each flow (`PAPER_DATA_DIGEST` in `wano/cases/dns.py`). Data regenerated on another machine may differ in the last bits,
and WANO accepts them with a warning.
