# The 15 DNS flows

An in-house Fourier pseudo-spectral solver generates the reference data of the 15 DNS flows. It solves the same
non-dimensional Boussinesq system as the benchmark flows, on the periodic box [0, 2 pi)^2, with Pr 1:

| Flow | Key | Ri, N^2 | T | Description |
|---|---|---|---|---|
| DNS1 | `DNS1_osc_heat` | 1, 1 | 83.78 | an oscillating heat source in a stably stratified fluid at rest; T = 8 forcing periods |
| DNS2 | `DNS2_hot_spot` | 1, 0 | 20.14 | a buoyant hot spot released from rest; T = two box transits at the buoyancy velocity |
| DNS3 | `DNS3_vortices_passive` | 0, 0 | 19.18 | decaying vortices mixing a passive temperature; T = 40 initial turnover times |
| DNS4 | `DNS4_vortex_heat_pulse` | 0, 0 | 49.6 | a torque-and-heat pulse (length 4, centred) in a forced shear (Kolmogorov) flow, passive temperature; T = 2 R + tau, R = 22.8 the recovery time |
| DNS5 | `DNS5_pulsing_shear_mode` | 1, 0.04 | 47.12 | a pulsating shear flow from rest whose fluid displacement oscillates about the start, smooth heat release in phase with the flow, strongest on the lines of maximum shear; T = 4.5 forcing periods |
| DNS6 | `DNS6_pulsing_shear_spots` | 1, 0.04 | 47.12 | the flow of DNS5, heat released in four spots on the lines of maximum shear |
| DNS7 | `DNS7_pulsing_offset_mode` | 1, 0.04 | 47.12 | the flow of DNS5, smooth heat release strongest midway between the lines of maximum shear and of maximum velocity |
| DNS8 | `DNS8_systolic_shear_spots` | 1, 0.04 | 41.89 | a shear flow driven from rest by a systolic waveform, heat released in four spots on the lines of maximum shear; T = 4 forcing periods |
| DNS9 | `DNS9_pulsing_offset_spots` | 1, 0.04 | 47.12 | the flow of DNS5, heat released in eight spots midway between the lines of maximum shear and of maximum velocity |
| DNS10 | `DNS10_travelling_heat` | 1, 0.25 | 41.89 | a heating-cooling pattern travelling at speed 0.3 through a stably stratified fluid at rest; T = two passages of the pattern |
| DNS11 | `DNS11_jet_front` | 1, 0 | 41.89 | a temperature front carried around the box by the jet u = 0.3 sin y; T = two transits of the jet core |
| DNS12 | `DNS12_patch_collapse` | 1, 0.25 | 37.70 | a warm patch collapsing in a stably stratified fluid; T = three buoyancy periods |
| DNS13 | `DNS13_heat_pulse_train` | 1, 0 | 48.6 | four heat pulses (length 8, centred at T/8, 3T/8, 5T/8, 7T/8) on the shear lines of a forced shear (Kolmogorov) flow |
| DNS14 | `DNS14_thermal_pair` | 1, 0 | 40 | a warm and a cold pocket released side by side, a rising and a sinking thermal; T = five buoyancy times |
| DNS15 | `DNS15_counterflow_heat` | 0, 0 | 37.70 | counterflowing streams of a forced shear flow, one heated and one cooled from t = 0, passive temperature; T = six stream transits |

`flows.py` gives each flow's parameters, the rule of its horizon, its analytic initial condition and its forcing in
closed form. The only Re-dependent term is the body force (U0 Re^-1 sin y, 0) that holds the Kolmogorov flow
u = U0 sin y steady (DNS4, DNS11, DNS13, DNS15). Every flow has Re = 100 x 2^(k/2) for k = 0 ... 8 (100 to 1600), with
training Re k = 1, 3, 5, 7 and test Re k = 0, 2, 4, 6, 8. Grids n^2 at the Re indices 0 ... 8: DNS1 256 (five times),
320, 384, 432, 512; DNS2 and DNS3 256, 256, 288, 360, 384, 480, 576, 720, 768; DNS4-DNS15 256 at every Re.

The solver works in vorticity-streamfunction form with a float64 state. The 2/3 rule truncates the state, the initial
condition, the forcing and every quadratic product, so every field is an exact trigonometric polynomial that can be
evaluated at any point by an exact Fourier sum. Time stepping is Lawson integrating-factor RK4 with a CFL-adaptive step
(CFL 0.5) that lands exactly on every output time. The pressure comes from the Poisson equation and the time
derivatives from the right-hand side of the semi-discrete system, including the time derivatives of the forcing. The
sensor series store the first and second time derivatives too, so WANO reads them at any time by quintic Hermite
interpolation.

| File | Content |
|---|---|
| `solver.py` | the solver (`Spectral`, `PointSet`, `BQ2D`) |
| `flows.py` | the 15 flows: parameters, horizons, analytic initial conditions, forcing |
| `simulate.py` | set-up and integration loop of one run, and the analytic initial condition with its pressure series |
| `wano_points.py` | WANO's point sets and times, and WANO's plan computed on the stored sensor series |
| `run_case.py` | one run (flow x Re x grid) with every output WANO needs and the in-run checks |
| `convergence.py` | grid and time-step convergence at Re 1600 and the per-Re companion checks |
| `postprocess.py` | per-flow scales, the plan, the initial pressure, a self-test of the stored data, the manifest |
| `validate.py` | validation against Taylor-Green decay and WANO's exact internal-gravity-wave flow |
| `generate.py` | all of the above for the 15 flows, in parallel processes |
| `deposit.py` | packs the files WANO reads into a folder of their own, and with `--tar` into one tar per flow (`data/README.md`) |

The paper's DNS data can be downloaded (`data/README.md`). To regenerate them on a CPU (about 108 CPU-hours in all,
or 7 to 8 hours with 16 processes, and about 16, 32 and 33 GB of output for DNS1-DNS3 and 10.5 GB for each of
DNS4-DNS15):

```bash
python dns/generate.py --root data/dns --procs 16
```

`data/dns/<flow>/` then holds `manifest.json`, `ic_p0.npz`, a folder `Re<k>/` for each of the 9 production runs
(`sensors.npz`, `eval64.npy`, `snapshots.h5`, `stats_points.npz` at the training Re, `diag.npz`, `run.json`),
`convergence/` and `companion/` with the lighter runs, and `scales.json` (equal to `data/scales/<flow>.json`),
`plan.json` and `selftest.json`. Every WANO run file notes whether it used the paper's data (`data/README.md`).

Convergence at Re 1600, as the evaluation metric at the sensors for the worst field, the grid used against the next
coarser grid: DNS1 256^2 against 512^2 4.0e-5, DNS2 512^2 against 768^2 5.9e-5, DNS3 512^2 against 768^2 1.4e-6,
DNS4-DNS15 192^2 against 256^2 at most 8.8e-7 (DNS13; a 288^2 grid differs from 256^2 by at most 3.1e-10).
Time-step errors are below 2e-8.

On the machine that produced them, the solver reproduces the stored data bit for bit: a run of DNS4-DNS15 at Re index 7
(`run_case.py FLOW 7 256 --light`) gives the stored sensor series, with their time derivatives, and the stored
evaluation set exactly (`tests/test_dns_flows.py`; with `WANO_SLOW_TESTS=1` and the data, the whole horizon, a few
minutes per flow on one core).

`validate.py` writes `validation.json`. Its round-off-level errors change in the last digits with the number of FFT and
BLAS threads (the Taylor-Green errors by a few percent).
