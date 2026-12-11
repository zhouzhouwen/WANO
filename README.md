<p align="center">
  <img src="docs/assets/wano_banner.png" width="100%" alt="WANO, the window-adaptive neural operator. Left: the sensor index σ₁ against the error ratio r of the split chain to the single network at equal GPU time for the 29 benchmark flows and the 15 DNS flows, with the bands σ₁ < 0.8 and σ₁ ≥ 1.2. Right: the sensed rate of change M(t) of flow I6 with its 12 equal-load windows and its six switches.">
</p>

<h3 align="center">Sparse sensors reveal before training whether time windows help or hurt physics-informed neural operators</h3>

<p align="center">
  <a href="#citation"><img alt="Paper: submitted" src="https://img.shields.io/badge/paper-submitted-7851A9"></a>
  <a href="https://doi.org/10.5281/zenodo.25051242"><img alt="Code DOI 10.5281/zenodo.25051242" src="https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25051242-1682D4"></a>
  <a href="https://doi.org/10.5281/zenodo.25051233"><img alt="DNS data DOI 10.5281/zenodo.25051233" src="https://img.shields.io/badge/DNS%20data%20DOI-10.5281%2Fzenodo.25051233-1682D4"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2EA44F"></a>
  <a href="requirements.txt"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white"></a>
  <a href="requirements.txt"><img alt="PyTorch 2.12" src="https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://zhouzhouwen.github.io/WANO/"><img alt="Interactive walkthrough" src="https://img.shields.io/badge/interactive-walkthrough-B794F4"></a>
</p>

<p align="center">
  <a href="https://zhouzhouwen.github.io/WANO/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="https://zhouzhouwen.github.io/WANO/WANO_interactive_walkthrough.html"><b>Interactive walkthrough</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#key-results"><b>Key results</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper"><b>Reproduce the paper</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Cite</b></a>
</p>

**WANO** (window-adaptive neural operator) reads the sparse sensor records that train a physics-informed neural
operator and decides, in milliseconds and before training, whether to split the time horizon, into how many windows,
and where to cut.

## Why WANO

Long-horizon simulation of partial differential equations underpins forecasting, design, and digital twins.
A single physics-informed network degrades over long horizons, above all where the fields change sharply. Splitting
the horizon into time windows can help, but an error made in one window propagates to all later ones, so splitting can
also raise the error. Only costly training reveals which of the two happens.

WANO plans the windows before training, from the sensor records that already serve as training data. Its sensor index,
σ₁, decides whether to split and into how many windows, and a normalized rate of change, M(t), read from the same
records, places equal-load cuts. The plan needs no pilot run and no reference solution.

- **It predicts the gain.** Across 29 benchmark flows in two and three dimensions, σ₁ ordered the gain from splitting
  (Spearman ρ = −0.90).
- **It pays where it splits.** Where σ₁ ≥ 1.2, WANO outperformed the single network at equal GPU time in all 13
  flows, with 55% lower error overall.
- **It knows when not to split.** Where σ₁ < 0.8, splitting raised the error 1.6-fold, so WANO trains a single network
  there.
- **It transfers.** The plan transferred unchanged to 15 direct numerical simulations (DNS): splitting lost wherever
  σ₁ < 0.8 and won wherever σ₁ ≥ 1.2.

These results provide a step forward in scientific machine learning for long-horizon simulation and may help
digital twins track transients.

This repository holds the planner, the window chain and its comparators, the 29 benchmark flows (closed-form
solutions, 20 in 2D and 9 in 3D), the 15 DNS flows with the solver that produced them, the interactive walkthrough
of the paper, and the scripts that rebuild the paper's statistics, tables and figures.

## How it works

A window that starts from the state handed over to it learns only the change since its start. Splitting pays when
this learning target grows with the window length, because short windows then have small targets. σ₁ compares the
target over the whole horizon with the targets over its two halves:

```math
\sigma_1 = \frac{I(0,T)}{\tfrac{1}{2}\left[I(0,T/2) + I(T/2,T)\right]}, \qquad N = \mathrm{clip}\big(\mathrm{round}(10\,\sigma_1),\ 4,\ 20\big)
```

where I(a, b) is the RMS over [a, b] of the energy-normalized increment q(t) − q(a) at the training sensors. σ₁ is 2
for a steady drift on a large mean, about √2 for a random walk on a large mean, 1 for a periodic signal and below 1
for a burst in mid-horizon that dies out. The plan:

| Decision | Rule |
|---|---|
| **Whether to split** | a single network over [0, T] when σ₁ < 0.8 |
| **How many windows** | otherwise N = clip(round(10 σ₁), 4, 20) |
| **Where to cut** | the cuts divide the cumulative load C(t) = ∫₀ᵗ [1 + M(s)/⟨M⟩] ds, with M the rate of change at the sensors, into N shares as equal as possible. Dynamic programming finds them, with a penalty on cuts inside bursts and the first window at most T/8 long. |

```mermaid
flowchart LR
    S["Sparse sensor records<br/>(4 training Re)"] --> X{"Sensor index σ₁"}
    X -- "σ₁ #lt; 0.8" --> O["Single network over [0, T]"]
    X -- "σ₁ ≥ 0.8" --> N["N = clip(round(10 σ₁), 4, 20)<br/>windows"]
    N --> C["Equal-load cuts of M(t)<br/>(dynamic program)"]
    O --> T1(["Train"])
    C --> T2(["Train the window chain"])
    classDef plan fill:#7851A9,stroke:#5B3A87,color:#ffffff
    classDef train fill:#EBE5F2,stroke:#7851A9,color:#222222
    class X,N,C plan
    class T1,T2 train
```

<p align="center">
  <img src="docs/assets/wano_cuts.gif" width="100%" alt="Animation: in flows I5, O5 and T6, the cuts move from equal windows to WANO's equal-load cuts, and the bars of the window loads even out.">
</p>
<p align="center"><sub>Equal windows against WANO's equal-load cuts in three benchmark flows of contrasting σ₁: I5
(irregular forcing pulses, σ₁ = 1.03, N = 10), O5 (onset of convection, σ₁ = 2.22, N = 20) and T6 (3D sweep at a
chirped frequency, σ₁ = 4.61, N = 20). Curves: M(t)/⟨M⟩ at the training sensors. Bars: the load of each window over
the mean load. Drawn from the paper's source data by <code>docs/assets/make_assets.py</code>.</sub></p>

The windows are trained in sequence. Each imposes the state handed over by its predecessor (the initial condition,
for the first) as a hard constraint, trains on its interval plus 20% of its length beyond it (the last window ends
at T), leaves the pressure free after the hand-off and starts from its predecessor's weights. Every window and every
comparator is the same physics-informed DeepONet, with a branch on log Re and a trunk of multi-scale random Fourier
features and PirateNet-style gated blocks. It learns from sensor data at 4 Reynolds numbers and from the PDE residual
at 26, and is tested at 5 others.

## Key results

All numbers are from the paper. The error ratio r divides the test error of the split chain by that of the single
network at equal GPU time, a network of the same architecture and recipe, so r < 1 favors splitting. WANO as deployed
is the split chain where σ₁ ≥ 0.8 and WANO's single network where σ₁ < 0.8.

| Test | Result |
|---|---|
| σ₁ orders the gain from splitting | Spearman ρ = −0.90 [−0.94, −0.76], P = 1.5 × 10⁻¹⁰, over the 29 benchmark flows (Fig. 4a) |
| Sign of the gain, out of sample | right in 25 of 29 held-out flows (86%) for a threshold on σ₁ learned on the other 28 |
| WANO, all 29 benchmark flows | test error **5.49% → 3.87%**, 30% lower than the single network at equal GPU time (Fig. 5a) |
| WANO, σ₁ ≥ 1.2 (13 flows) | **7.34% → 3.28%**, 55% lower, lower in all 13 flows and up to 82% lower |
| By field, σ₁ ≥ 1.2 (seed 0) | velocity 54%, pressure 61% and temperature 54% lower (Fig. 5b) |
| Outside the training range of Re, σ₁ ≥ 1.2 | 0.45 times the error of the single network at equal GPU time at the two extrapolation Re, 0.43 times at the three interpolation Re (Fig. 5c) |
| Stronger single networks, σ₁ ≥ 1.2 | WANO's error was 0.52 to 0.63 times that of four single networks given more capacity or more collocation points, three of which used 3 to 31 times its GPU time (Fig. 5d) |
| Splitting where σ₁ < 0.8 (8 flows) | raised the error in all 8 flows, 1.62-fold pooled (Fig. 4b), so WANO trains a single network there |
| Equal-load cuts against equal windows | in the pulse-driven flows I5 and I6, equal windows had 8.09 to 69.4 times WANO's error at every seed (Fig. 7c). 72.8% of WANO's windows lie within ±10% of the mean load, against 22.5% of equal windows (Fig. 7d) |
| 15 DNS flows, every constant unchanged | splitting lost in all 6 flows with σ₁ < 0.8 (r = 1.08 to 1.68) and won in all 4 with σ₁ ≥ 1.2 (r = 0.66 to 0.91, pooled error 21% lower, Fig. 8) |
| Benchmark and DNS flows together | splitting lost in all 14 of the 44 flows with σ₁ < 0.8 and won in all 17 with σ₁ ≥ 1.2 (Supplementary Table 10) |
| Cost of the plan | medians of 5.8 ms for σ₁ and 15.8 ms for the cuts per flow, on one CPU process |

## Quick start

Linux with Python 3.11:

```bash
git clone https://github.com/zhouzhouwen/WANO.git
cd WANO
pip install -r requirements.txt      # a few minutes, mostly the torch wheel
python scripts/plan.py --check --flow T5_tg_chirp_sweep T4_tg_uniform_sweep I5_pulsed_lattice_switching_2d \
    P1_womersley_heat
```

The planner reads the training sensors of each flow and prints σ₁, N and the cuts:

```
flow      sigma1   N  decision        data s  plan ms  cuts of the split chain
T5         4.063  20  20 windows        0.16     36.6  0 2.38 4.88 7 9.12 11 12.8 14.4 16 17.4 18.6 20 21.1 22.2 23.5 24.6 25.8 26.9 27.9 29 30
T4         3.984  20  20 windows        0.17     34.9  0 1.5 3 4.62 6.12 7.62 9.25 10.8 12.4 13.9 15.4 17 18.5 20 21.5 22.8 24.2 25.6 27 28.8 30
I5         1.030  10  10 windows        0.85     19.7  0 5.25 7 13.5 22.8 26.2 35.5 40.2 45.2 54.2 60
P1         0.461   5  single network    0.51     18.5  0 5 13.8 22.7 31.3 40
check against data/paper_plans.json: 4 of 4 plans equal
```

`data s` is the time spent evaluating the flow at the sensors and `plan ms` the planning itself. Both depend on the
machine. For P1, WANO trains a single network, and the cuts are those the window chain would use. `--check` compares
each plan with the one stored by the paper's runs. `python scripts/plan.py --list` prints the 29 benchmark flows by
family.

The same plan from Python, run from the repository root:

```python
from wano.cases import lookup
from wano.planner import make_plan

plan = make_plan(lookup("I6_abc_switching_3d"))
print(f"sigma1 = {plan.sigma1:.2f}, N = {plan.N}, single network: {plan.one_network}")
print("cuts:", " ".join(f"{e:.3g}" for e in plan.edges))
```

```
sigma1 = 1.22, N = 12, single network: False
cuts: 0 3.67 4.83 6.17 11.5 16.8 19 24.2 29.5 30.3 31.2 35.5 40
```

**Your own data and flows.** From the repository root, the planner also runs on plain arrays:

```python
from wano.sigma import sigma1, window_count
from wano.partition import planned_edges

s1 = sigma1(q, T)          # q[Re, time, sensor, field] on linspace(0, T, n_t): velocity components, p, theta
if s1 < 0.8:
    edges = [0.0, T]       # a single network
else:
    # M: the sensed rate of change on the time grid t (defined in wano/scales.py, monitor_curve)
    edges = planned_edges(t, M, window_count(s1))
```

A field that is zero throughout, such as a missing temperature, is ignored. To train on your own flow, define it as a
`Case` (closed forms of u, v, [w], p and θ for numpy and torch, domain, horizon, 9 Reynolds numbers, Prandtl number,
forcing) and pass it to `register` in a module that `wano/cases/__init__.py` imports, as `closed_form.py` does.
`--flow KEY` then plans and trains it.

## Installation

Linux (tested on Ubuntu 22.04) with Python 3.11:

```bash
git clone https://github.com/zhouzhouwen/WANO.git
cd WANO
pip install -r requirements.txt      # a few minutes, mostly the torch wheel
python -m pytest tests               # about 10 minutes on an Intel Core i9-13900K
```

The versions in `requirements.txt` are pinned (torch 2.12.0, numpy 2.3.5, scipy 1.16.3) because the random
generators of these libraries place the collocation points, the sensors and the evaluation points and draw the
initial weights. If the default torch wheel does not match your CUDA driver, pick one from https://pytorch.org. There
is nothing to build: the scripts put the repository on the Python path themselves.

Training uses one NVIDIA GPU with about 4 GB of memory per run. The paper's runs used an RTX 6000 Ada with the CUDA
13.0 build of torch. Planning, the tests, the quick start, the statistics, the figures and the DNS solver run on a
CPU.

## Train and evaluate

A short CPU run of WANO on the internal-gravity-wave flow, with 50 steps per window (3,000 in the paper) and smaller
collocation pools:

```bash
python scripts/train.py --flow P3_internal_gravity_wave --method wano --device cpu --threads 8 --window-steps 50 \
    --config pool_data=8192 --config pool_pde=8192 --config pool_bc=4096
```

```
[P3_internal_gravity_wave | wano_lr1e-3_seed0_ws50_cfga3ab2c77] sigma1 1.038, N 10: window chain, 500 steps in 1.6 min
  Re    100.0 [extrap]  velocity 0.620  p 0.491  th 0.723
  Re    200.0 [interp]  velocity 0.579  p 0.492  th 0.644
  Re    400.0 [interp]  velocity 0.587  p 0.496  th 0.637
  Re    800.0 [interp]  velocity 0.608  p 0.498  th 0.659
  Re   1600.0 [extrap]  velocity 0.631  p 0.501  th 0.691
[P3_internal_gravity_wave | wano_lr1e-3_seed0_ws50_cfga3ab2c77] wrote results/P3_internal_gravity_wave/wano_lr1e-3_seed0_ws50_cfga3ab2c77.json (3.5 min)
```

The run plans the flow (σ₁ = 1.04, so 10 windows), trains the split chain and evaluates it on 16,384 points × 201 times
at all 9 Reynolds numbers. The lines give the time-averaged relative error of each field group at the 5 test Reynolds
numbers. On an Intel Core i9-13900K it takes about 3.5 minutes, more than half of them for the evaluation. With so few
steps the errors are large, and they differ slightly between CPUs. Weights and training logs go to
`runs/<flow>/<name>/`, the run file with the plan, the training record and the errors to `results/<flow>/<name>.json`,
and the reference fields on these points and times to `cache/eval_ref/<flow>/`. The cache, 0.47 GB for a 2D flow and
0.30 GB for a 3D flow, serves later runs and evaluations of the flow, and `--cache` puts it in another folder. A run
trained with `--no-eval`, or on another machine, is evaluated from its weights:

```bash
python scripts/evaluate.py runs/P3_internal_gravity_wave/wano_lr1e-3_seed0_ws50_cfga3ab2c77 --device cpu --threads 8
```

**Methods.** `python scripts/train.py --flow FLOW --method METHOD` trains WANO or a comparator. All of them use the same
network, training recipe and sensors.

| Command | Trains |
|---|---|
| `--method wano` | WANO: a single network when σ₁ < 0.8, the window chain otherwise |
| `--method wano --no-guard` | the window chain in every flow (the split chain) |
| `--method single` | the single network over [0, T] with WANO's total steps |
| `--method single --steps-factor 1.2` | the single network at equal GPU time |
| `--method single --no-time-cap` | the single network without the cap of 48 on its time bandwidth |
| `--method equal` | N equal windows with WANO's N, steps and hand-off |

`--lr` sets the learning rate and `--seed` the training seed (initial weights, Fourier features, collocation points and
batches). The sensors and the evaluation points stay fixed. The time-axis Fourier bandwidth of every network is
clip(1.5 κ/N, 1, 48), with κ the flow's RMS frequency in normalized time and N the window count of the chain (1 for a
single network). `--no-time-cap` gives a single network max(1, 1.5 κ) instead, which differs in the 11 benchmark
flows and in DNS1 and DNS5–DNS9, where 1.5 κ > 48.

A run is named `<method>[_noguard|_x<factor>][_nocap]_lr<lr>_seed<seed>`. Settings other than the paper's
(`--window-steps`, `--config`) add `_ws<steps>` and `_cfg<hash>`. `scripts/analyze.py` leaves a run with `_cfg` out
and reads a run that differs only in its steps per window under the label `<label>_ws<steps>` (as the split chains
of the fixed-budget check). Repeating a command reuses the windows already trained. FLOW is a key in `wano/keys.py`,
one of the 29 benchmark flows or of the 15 DNS flows (`DNS1_osc_heat` to `DNS15_counterflow_heat`, listed under
[Flows](#flows)). A DNS flow needs the DNS data (see [DNS data](#dns-data)).

## Flows

The 29 benchmark flows are closed-form solutions of the incompressible Navier-Stokes equations with a temperature
equation, 20 in 2D and 9 in 3D, in five families of time dependence. A flow is named by the letter of its family and
its rank by σ₁ within the family, so a larger number means a larger σ₁. Its key in the code adds a short
description (`I6_abc_switching_3d` is flow I6). WANO trains a single network in the 8 flows with σ₁ < 0.8 and splits
the other 21: 8 flows have 0.8 ≤ σ₁ < 1.2 and 13 have σ₁ ≥ 1.2. `python scripts/plan.py --list` prints the table.

<details>
<summary><b>The 29 benchmark flows</b>: key, dimension, σ₁, plan and description</summary>

| Flow | Key | Dim. | σ₁ | Plan | Description |
|---|---|---|---|---|---|
| **P** | **Periodic or pulsating forcing** | | | | |
| P1 | `P1_womersley_heat` | 2D | 0.461 | single network | Pulsatile channel flow (Womersley, sharp systolic pulse) with a constant axial temperature gradient |
| P2 | `P2_womersley_pipe_heat_3d` | 3D | 0.523 | single network | 3D pulsatile pipe flow (Womersley, Bessel closed form) with heat transfer |
| P3 | `P3_internal_gravity_wave` | 2D | 1.038 | 10 windows | Internal gravity waves in a stratified fluid (exact nonlinear Boussinesq solution) |
| P4 | `P4_stokes_beats` | 2D | 1.121 | 11 windows | Stokes layers under a beat-frequency oscillating wall, with thermal Stokes layers |
| P5 | `P5_burgers_breathing_3d` | 3D | 1.829 | 18 windows | Breathing Burgers vortex with a heat core under oscillating axial strain |
| **I** | **Impulsive events** | | | | |
| I1 | `I1_surge_pipe_heat_3d` | 3D | 0.315 | single network | Aperiodic pressure surges in a circular pipe (Bessel) + heat transfer |
| I2 | `I2_couette_startstop_heat_2d` | 2D | 0.554 | single network | Couette cell with impulsive wall starts/stops + wall-heating impulses |
| I3 | `I3_surge_channel_heat_2d` | 2D | 0.788 | single network | Aperiodic pressure surges in a channel (Womersley) + heat transfer |
| I4 | `I4_pulsed_lattice_even_control_2d` | 2D | 0.926 | 9 windows | Pulse-forced eigen-lattice with the 8 pulses of I5 evenly spaced in time |
| I5 | `I5_pulsed_lattice_switching_2d` | 2D | 1.030 | 10 windows | Pulse-forced eigen-lattice: irregular vortex-pattern switching |
| I6 | `I6_abc_switching_3d` | 3D | 1.217 | 12 windows | ABC (Beltrami) flow with impulsive irregular amplitude switching (manufactured temperature) |
| I7 | `I7_burgers_stretch_episodes_3d` | 3D | 1.596 | 16 windows | Burgers vortex under impulsive axial stretching/compression episodes |
| **T** | **Bulk translation** | | | | |
| T1 | `T1_lamb_oseen_shuttle` | 2D | 1.721 | 17 windows | Lamb-Oseen vortex with a heat core shuttled back and forth across the box |
| T2 | `T2_eigen_lattice_jerks` | 2D | 3.425 | 20 windows | Disordered eigen-lattice (\|k\|^2 = 25) displaced by irregular jerks, temperature carried along streamlines |
| T3 | `T3_ethier_steinman_jerks_3d` | 3D | 3.695 | 20 windows | 3D Ethier-Steinman flow displaced by irregular jerks (manufactured temperature) |
| T4 | `T4_tg_uniform_sweep` | 2D | 3.984 | 20 windows | Taylor-Green array swept back and forth at a constant frequency (T5 without the chirp) |
| T5 | `T5_tg_chirp_sweep` | 2D | 4.063 | 20 windows | Taylor-Green array swept back and forth at a chirped frequency, temperature carried along streamlines |
| T6 | `T6_abc_chirp_sweep_3d` | 3D | 4.614 | 20 windows | 3D ABC (Beltrami) flow swept at a chirped frequency (manufactured temperature) |
| **S** | **Shear transients** | | | | |
| S1 | `S1_shear_echo_2d` | 2D | 0.113 | single network | Shear echo: hot spots stretched into filaments and refocused by reversing shear jerks |
| S2 | `S2_kelvin_liftup_3d` | 3D | 0.194 | single network | 3D Kelvin wave: Orr burst, lift-up streaks and thermal streaks |
| S3 | `S3_kelvin_orr_burst` | 2D | 0.554 | single network | Kelvin wave (Craik-Criminale) in plane Couette flow: Orr burst and thermal burst |
| S4 | `S4_kelvin_liftup_jerks_3d` | 3D | 0.963 | 10 windows | 3D Kelvin wave in impulsive shear: Orr bursts and reversible lift-up streaks |
| S5 | `S5_kelvin_multi_orr_2d` | 2D | 1.154 | 12 windows | Kelvin wave in an impulsively jerked plane-Couette shear: repeated Orr bursts |
| S6 | `S6_couette_filaments` | 2D | 1.914 | 19 windows | Hot spots stretched into filaments by plane Couette shear (exact covariance solution) |
| **O** | **Onset or merger** | | | | |
| O1 | `O1_mms_kh_rollup` | 2D | 1.162 | 12 windows | Kelvin-Helmholtz roll-up of a shear layer with a thermal mixing layer (manufactured, Landau saturation) |
| O2 | `O2_mms_vortex_merger` | 2D | 1.177 | 12 windows | Merger of a co-rotating vortex pair with heat cores (manufactured, merger time shifts with Re) |
| O3 | `O3_rotating_hills_spinup` | 2D | 1.387 | 14 windows | Solid-body spin-up carrying three sharp hot spots that rotate and diffuse (high Peclet number) |
| O4 | `O4_couette_startup_gust` | 2D | 1.796 | 18 windows | Impulsively started Couette flow with an exponentially growing late wall gust, with heat transfer |
| O5 | `O5_mms_rb_onset` | 2D | 2.220 | 20 windows | Onset of Rayleigh-Benard convection (manufactured, two-way Boussinesq coupling, exact linear growth rate) |

</details>

The 15 DNS flows are two-dimensional and periodic, with the same Boussinesq system, 32 sensors and nine Reynolds
numbers from 100 to 1,600 (`dns/README.md`). WANO trains a single network in the 6 flows with σ₁ < 0.8 and splits the
other 9: 5 flows have 0.8 ≤ σ₁ < 1.2 and 4 have σ₁ ≥ 1.2.

<details>
<summary><b>The 15 DNS flows</b>: key, σ₁, plan and description</summary>

| Flow | Key | σ₁ | Plan | Description |
|---|---|---|---|---|
| DNS1 | `DNS1_osc_heat` | 0.921 | 9 windows | An oscillating heat source in a stably stratified fluid |
| DNS2 | `DNS2_hot_spot` | 1.469 | 15 windows | A buoyant hot spot released from rest |
| DNS3 | `DNS3_vortices_passive` | 1.720 | 17 windows | Decaying vortices that mix a passive temperature |
| DNS4 | `DNS4_vortex_heat_pulse` | 0.172 | single network | A torque-and-heat pulse in a forced shear flow, passive temperature |
| DNS5 | `DNS5_pulsing_shear_mode` | 0.507 | single network | Pulsating stratified shear flow, smooth heating strongest on the shear lines |
| DNS6 | `DNS6_pulsing_shear_spots` | 0.560 | single network | Pulsating stratified shear flow, heat released in four shear-line spots |
| DNS7 | `DNS7_pulsing_offset_mode` | 0.564 | single network | Pulsating stratified shear flow, smooth heating between shear and velocity maxima |
| DNS8 | `DNS8_systolic_shear_spots` | 0.617 | single network | Systolic pulsating stratified shear flow, heat released in four shear-line spots |
| DNS9 | `DNS9_pulsing_offset_spots` | 0.619 | single network | Pulsating stratified shear flow, heat released in eight off-shear-line spots |
| DNS10 | `DNS10_travelling_heat` | 0.905 | 9 windows | A heating pattern travelling through a stably stratified fluid |
| DNS11 | `DNS11_jet_front` | 0.951 | 10 windows | A temperature front carried around the box by a jet |
| DNS12 | `DNS12_patch_collapse` | 0.987 | 10 windows | A warm patch collapsing in a stably stratified fluid |
| DNS13 | `DNS13_heat_pulse_train` | 1.013 | 10 windows | Four heat pulses on the shear lines of a forced shear flow |
| DNS14 | `DNS14_thermal_pair` | 1.501 | 15 windows | A rising and a sinking thermal released side by side |
| DNS15 | `DNS15_counterflow_heat` | 1.518 | 15 windows | Counterflowing streams, one heated and one cooled, passive temperature |

</details>

## Reproducing the paper

| Step | Command | Time |
|---|---|---|
| Main statistics and Table 1 | `python scripts/analyze.py` | about a minute |
| Every permutation P | `python scripts/paper/spearman_p.py` | about 10 minutes with 4 processes |
| Figs. 1–9 and Supplementary Figs. 1–9 | `python scripts/paper/make_figures.py` | about 5 minutes |
| Supplementary Tables 1 to 5 and 9 to 11 | `python scripts/paper/supp_tables.py` and `supp_table3.py` | under a minute |
| Supplementary Table 6 | `python scripts/paper/sensor_robustness.py --draws data/sensor_robustness_draws.csv.gz` | seconds |
| Plans of all flows | `python scripts/plan.py --check` | about 2 minutes |
| All 1039 training runs | `python scripts/run_paper.py --jobs 10` | about 55 GPU-hours |

Each step is described below. `scripts/paper/README.md` lists the script and the source data of every panel and the
sources of every table.

<details>
<summary><b>Statistics</b>: <code>scripts/analyze.py</code> and its nine sections</summary>

<br>

**Statistics** (about a minute and 2 GB of memory, most of both for the exact P of section 9). `python
scripts/analyze.py` rebuilds the paper's main statistics from `data/paper_errors.csv`, the errors of its 1039 training
runs at the 9 Reynolds numbers, prints them and writes them to `results/paper_numbers.json`:

1. The learning-rate picks, checked against `scripts/paper_runs.csv`.
2. Table 1: equal windows against the width-192 single network and the split chain against both, by σ₁ band
   (learning rate 10⁻³, the same total steps), at seed 0 and over the three training seeds (the paper's Table 1, with
   its Holm adjustment).
3. The split chain against the single network at equal GPU time.
4. The single-network rule and WANO as deployed, at seed 0 and over the three seeds: against the single network at
   equal GPU time (5.49% → 3.87%, 0.70 over all flows) and at the same steps, and the split chain against WANO's
   single network where σ₁ < 0.8 (1.45, the gray diamond of Fig. 4b).
5. The three training seeds, and how σ₁ orders the gain: the Spearman ρ with its exact two-sided permutation P
   (1.5 × 10⁻¹⁰) and, for comparison, its t approximation, ρ with each flow left out in turn, the AUC, the
   leave-one-out accuracy with its exact permutation P over all arrangements of the win and loss labels
   (9,360 / 51,895,935 = 1.8 × 10⁻⁴) and its thresholds (σ₁ = 1.14 to 1.17), and the logistic crossing.
6. The DNS flows:
   - at seed 0, and over the three seeds per flow, per field and by σ₁ band
   - WANO as deployed
   - the split chain against WANO's single network where σ₁ < 0.8 and against equal windows
   - the three σ₁ bands of the benchmark flows, the DNS flows and all 44 flows (Supplementary Tables 9 and 10).
7. Single networks without the cap of their time bandwidth.
8. Equal windows at WANO's learning rate in I5 and I6.
9. The fixed training budget: the split chain and the single network both at 30,000 total steps (seed 0, learning
   rate 10⁻³), with ρ = −0.83 and its exact P (6.7 × 10⁻⁸), and 0.49 (13/0/0) where σ₁ ≥ 1.2 (Methods, training
   budget).

A ratio is a geometric mean over test pairs (one test Reynolds number and one field group), intervals come from
bootstraps over flows (and seeds), and P values from two-sided Wilcoxon signed-rank tests, with a Holm adjustment over
the three σ₁ bands (`wano/statistics.py`). The P of a Spearman ρ is exact: a dynamic program over the rank positions
counts the pairings of the ranks in its tail (`wano.statistics.spearman_p`). After retraining, `--results results`
reads your run files instead (runs with other steps per window under the label suffix `_ws<steps>`). `--export-errors
FILE` writes their error table and `--table1-csv FILE` Table 1 over the three seeds as its source-data table
(`scripts/paper/source_data/Table1.csv`, which it reproduces).

</details>

<details>
<summary><b>P values</b>: <code>scripts/paper/spearman_p.py</code></summary>

<br>

**P values** (`python scripts/paper/spearman_p.py`, about 10 minutes with 4 processes, or 10 seconds with `--quick`,
which leaves out the slowest). Every permutation P of the paper's rank statistics, computed as the paper computes it:
exact for the correlations of σ₁ with the three-seed log r (1.5 × 10⁻¹⁰), of Fig. 6c (7.9 × 10⁻⁸ and 9.5 × 10⁻¹⁰)
and of the fixed-budget check (6.7 × 10⁻⁸), from all permutations within the families for the within-family ρ
(1.3 × 10⁻⁵) and from all label arrangements for the leave-one-out sign test (1.8 × 10⁻⁴). The three correlations of
Fig. 6d, whose tails are out of reach of the exact count, take theirs from 10⁹ random pairings with the paper's seeds
(6.5 × 10⁻⁴, 0.27 and 2.6 × 10⁻⁴, `wano.statistics.spearman_mc_p`).

</details>

<details>
<summary><b>Figures and tables</b>: <code>scripts/paper/make_figures.py</code>, <code>supp_tables.py</code>, <code>supp_table3.py</code>, <code>sensor_robustness.py</code></summary>

<br>

**Figures and tables** (about 5 minutes). `python scripts/paper/make_figures.py` draws Figs. 1–9 and Supplementary
Figs. 1–9 from the tables in `scripts/paper/source_data/`. The main figures go into `figures/` and the Supplementary
Figures into `figures/si/`, or into the folder given by `--out`. With `--jobs 4`, four figure scripts run at a time
and the 18 figures take about 2.5 minutes on an Intel Core i9-13900K.

| Figure | Title |
|---|---|
| Fig. 1 | Sparse sensor records plan the time windows before training |
| Fig. 2 | The plan at work on one flow |
| Fig. 3 | Twenty-nine benchmark flows span five mechanisms of time dependence |
| Fig. 4 | The sensor index predicts the gain from splitting |
| Fig. 5 | The gain holds across fields, Reynolds numbers, and networks |
| Fig. 6 | Splitting pays when it shrinks the learning target |
| Fig. 7 | Equal-load cuts prevent hand-off failures |
| Fig. 8 | The plan carries over to direct numerical simulations |
| Fig. 9 | Network, window, and planning algorithm |
| Supplementary Fig. 1 | Flow I6 through time |
| Supplementary Fig. 2 | The plans of the 29 benchmark flows |
| Supplementary Fig. 3 | Test errors of the 29 benchmark flows by field |
| Supplementary Fig. 4 | Other count coefficients do not lower the error, and the sensor index σ₁ orders the gain better than nine other indicators |
| Supplementary Fig. 5 | Robustness of the sensor index σ₁ to the sensors and to its constants |
| Supplementary Fig. 6 | Error ratio through the horizon and error growth, by band of the sensor index σ₁ |
| Supplementary Fig. 7 | Temperature fields of the 15 direct numerical simulation (DNS) flows |
| Supplementary Fig. 8 | Time-averaged error maps of the temperature in the 15 direct numerical simulation (DNS) flows |
| Supplementary Fig. 9 | Grids and convergence of the 15 direct numerical simulation (DNS) flows |

`python scripts/paper/supp_tables.py` prints Supplementary Tables 1 to 5 and 9 to 11 (Tables 3a to 3c through
`supp_table3.py`) and the statistics of Supplementary Notes 1, 4 and 6 (Note 6 with the threshold learned on four
families and applied to the fifth and with σ₁ from the sensor records of one field alone), with the rows and values of
the Supplementary Information (about 40 seconds):

| Table | Title | Rebuilt by |
|---|---|---|
| Table 1 | Gain from splitting and from equal-load cuts by σ₁ band | `scripts/analyze.py`, section 2 (three seeds) |
| Supplementary Table 1 | The 29 benchmark flows by family and σ₁ | `scripts/paper/supp_tables.py` |
| Supplementary Table 2 | Learning-rate picks per flow | `scripts/paper/supp_tables.py` |
| Supplementary Table 3a | Test errors by field and by Reynolds number (three seeds) | `scripts/paper/supp_table3.py` |
| Supplementary Table 3b | Test errors per flow of the single network at equal GPU time and the split chain (three seeds) | `scripts/paper/supp_table3.py` |
| Supplementary Table 3c | Test errors of WANO as deployed in the flows with σ₁ < 0.8 | `scripts/paper/supp_table3.py` |
| Supplementary Table 4 | WANO against single networks in the 13 flows with σ₁ ≥ 1.2 (seed 0) | `scripts/paper/supp_tables.py` |
| Supplementary Table 5 | Count coefficient per flow | `scripts/paper/supp_tables.py` |
| Supplementary Table 6 | The plan under sensor noise, fewer sensors, and other sensor placements | `scripts/paper/sensor_robustness.py` |
| Supplementary Table 7 | Six alternative window rules against WANO | |
| Supplementary Table 8a | Parameters and training settings of the 15 DNS flows | `dns/flows.py` and the DNS manifests (`data/README.md`), `data/paper_plans.json` (σ₁ and N, which fix the steps) and the learning-rate picks of `scripts/analyze.py`, section 1 |
| Supplementary Table 8b | Numerics and checks of the 15 DNS flows | the DNS data and their convergence runs (`dns/README.md`) |
| Supplementary Table 9 | Results of the 15 DNS flows by σ₁ band (three seeds) | `scripts/paper/supp_tables.py` |
| Supplementary Table 10 | Error ratio of the split chain to the single network at equal GPU time by σ₁ band in the benchmark flows, the DNS flows, and all 44 flows (three seeds) | `scripts/paper/supp_tables.py` |
| Supplementary Table 11a | Single network over [0, T] with and without the cap on its time bandwidth (seed 0) | `scripts/paper/supp_tables.py` |
| Supplementary Table 11b | Pooled ratios to the capped and to the better-of single network by σ₁ band (seed 0) | `scripts/paper/supp_tables.py` |

`python scripts/paper/supp_table3.py` prints Supplementary Tables 3a to 3c, with the rows of the DNS flows in 3b and
3c, and the three-seed errors of Supplementary Note 3 from `data/paper_errors.csv` (a few seconds). `supp_tables.py`
prints Tables 3a to 3c too and, after them, the seed-0 values of Table 3a, which Fig. 5b–d shows.
`python scripts/paper/sensor_robustness.py --draws data/sensor_robustness_draws.csv.gz` prints Supplementary Table 6
(Supplementary Note 7) from the shipped draws in seconds. Without `--draws` it recomputes every draw from the closed
forms of the 29 benchmark flows (noise of 1, 5 and 10%, 16 or 8 random sensors, 32 of the 64 sensors in 3D, clustered
and near-wall sensor sets, all seeded, with no network retrained), about 10 minutes with `--procs 4`, and reproduces
the shipped draws bit for bit.

`scripts/paper/README.md` lists the script and the source data of every panel and the sources of every table.

</details>

<details>
<summary><b>Plans</b>: <code>scripts/plan.py --check</code></summary>

<br>

**Plans.** `python scripts/plan.py --check` recomputes σ₁, N and the cuts of the 29 benchmark flows, and of the 15
DNS flows when their data are present, and compares them with `data/paper_plans.json`. It takes about 2 minutes with 4
processes, most of it for the Fourier-series flows I1 and I2.

</details>

<details>
<summary><b>Training runs</b>: <code>scripts/run_paper.py</code> and the 1039 runs of <code>scripts/paper_runs.csv</code></summary>

<br>

**Training runs.** `scripts/paper_runs.csv` lists the 1039 runs behind the statistics, one call of `scripts/train.py`
per row:

- At seed 0, in the 29 benchmark flows and the 15 DNS flows: the split chain and the single network at equal GPU
  time at several learning rates, the single network at the same steps at several learning rates (benchmark flows and
  DNS4–DNS15), and equal windows at 10⁻³.
- At seeds 1000003 and 2000003, at the seed-0 learning rates: the split chain, the single network at equal GPU time and
  equal windows. In the benchmark flows and DNS4–DNS15 also the single network at the same steps at its seed-0
  learning rate (WANO as deployed where σ₁ < 0.8). In the benchmark flows also the split chain and the single network
  at 10⁻³ (Table 1).
- Two controls: single networks without the time-bandwidth cap where the cap binds (77 runs), and equal windows
  at 2 × 10⁻³, WANO's learning rate in I5 and I6, at the three seeds (6 runs).
- The fixed-budget check (seed 0, 10⁻³): in every benchmark flow the split chain and the single network at 30,000
  total steps, the split chain with the plan's N and cuts at round(30,000 / N) steps per window (column `window_steps`,
  `train.py --window-steps`) and the single network with the steps factor 30,000 / (3,000 N). Where N = 10 (S4, I5,
  P3) these are the runs at 10⁻³ above, so the check adds 52 runs.

Learning rates follow a ladder of factors of 2: 10⁻³ and 2 × 10⁻³ first, then further toward the better one until the
best rate has a tried rate on each side. The column `pick` marks the rate with the lowest error at the 4 training
Reynolds numbers, and the runs at fixed rates.

```bash
python scripts/run_paper.py --jobs 10                  # all 1039 runs
python scripts/run_paper.py --picks-only --jobs 10     # the 688 runs at the picked or fixed learning rates
```

The 1039 runs take 36.95 million optimizer steps (24.30 million for the 688 runs marked pick). On one RTX 6000 Ada
shared by ten runs at a time, a million steps take about 1.5 GPU-hours, so all runs take about 55 GPU-hours. The
Fourier-series flows I1, I2 and I3 spend much of their time building collocation pools on the CPU. The paper's other
comparisons (stronger single networks, other count coefficients, alternative window rules and planning variants) used
further runs. The results of the stronger single networks and of the other count coefficients enter through the
source data of Fig. 5d and Supplementary Fig. 4a.

</details>

### DNS data

The paper's DNS data, the files WANO reads (15 tars, one per flow, 15.6 GB, with their SHA256SUMS), are archived at
https://doi.org/10.5281/zenodo.25051233. Extract the tars into `data/`, or set `WANO_DATA_DIR` to the folder that
holds the extracted `dns/` (`data/README.md`). `python dns/generate.py --root data/dns --procs 16` regenerates them
from scratch: solver validation, 135 production runs, convergence runs and post-processing, about 108 CPU-hours in
all, or 7 to 8 hours with 16 processes (`dns/README.md`). On the machine that produced them, the solver reproduces the
stored sensor records and evaluation sets bit for bit (`tests/test_dns_flows.py`).

### Reproducibility

On a GPU, two runs of one configuration differ in the last bits and then drift apart: the causal weights sum residuals
with `index_add_`, and the compiled loss graph may reduce with atomics. On a CPU with a fixed number of threads, runs
repeat exactly. The series solution of the breathing Burgers vortex (P5) is summed per chunk of times, so the thread
counts of the closed-form evaluations (`WANO_EXACT_THREADS`, 6 in all runs of the paper) and of numpy's BLAS change
its values at the 1e-16 level. σ₁ can move in its last bits, while N and the cuts stay the same.
`scripts/run_paper.py` fixes the BLAS threads.

## Interactive walkthrough (Supplementary Software 1)

`docs/WANO_interactive_walkthrough.html` is Supplementary Software 1 of the paper. The page computes σ₁, N and the
cuts of the 29 benchmark flows and the 15 DNS flows step by step and reports the results of the paper. Every flow has
a worked example that follows its data from the training sensors to the test errors. The top bar links the 11
sections and holds a flow picker, which lists the benchmark flows by family and then DNS1 to DNS15. The page opens
with I6, and the charts and tables of sections 2 to 6 follow the chosen flow:

1. Overview: the three decisions of the plan, the steps from the sensors to the errors and the card of the chosen flow.
2. Training data: sensors and Reynolds numbers.
3. σ₁ and the window count N, with three signals to try.
4. Where to cut: load density and dynamic program, with a calculation card for every flow.
5. Window chain and hand-off.
6. Testing and error metric.
7. Comparators.
8. Equal windows.
9. Results of the paper.
10. Frequently asked questions.
11. Map from page to code in this repository.

The page is one self-contained HTML file that carries its data, scripts and styles inline. It opens offline in any
current web browser, straight from a clone or a download of the repository (double-click the file).
`docs/index.html`, the project page, is self-contained in the same way (inline styles, the banner embedded, no
external resources).

To publish both with GitHub Pages, open the repository on GitHub and go to Settings, then Pages. Under Build and
deployment, choose Deploy from a branch as the source, select the branch `main` and the folder `/docs`, and save.
Once GitHub has deployed the site, the project page is online at https://zhouzhouwen.github.io/WANO/ and the
walkthrough at https://zhouzhouwen.github.io/WANO/WANO_interactive_walkthrough.html. `docs/.nojekyll` makes GitHub
Pages serve the files as they are.

## Repository layout

```
wano/                          the method (numpy, scipy and torch)
  cases/                       the 29 benchmark flows (closed_form.py, closed_form_events.py) and the DNS flows (dns.py)
  keys.py                      flow keys, in the analysis order, and the five families
  exact.py                     closed forms at points, their derivatives, the manufactured sources
  sampling.py                  collocation points and input scaling
  sensors.py                   sensor positions, series and scales
  scales.py                    per-flow scales and the rate-of-change monitor M(t)
  sigma.py                     sigma1 and N
  partition.py                 the equal-load cuts by dynamic programming
  planner.py                   the plan of a flow: sigma1, N, single network or not, the cuts
  model.py                     the PI-DeepONet with Taylor-mode derivatives
  physics.py                   the PDE residual
  fields.py                    hard initial condition and hand-off
  trainer.py                   training of one window or of a single network
  chain.py                     the methods wano, single and equal
  evaluate.py                  errors at the 9 Reynolds numbers
  statistics.py                the statistics, with the exact permutation P (numpy and scipy only)
  runs.py                      run names and run files
scripts/                       plan.py, train.py, evaluate.py, run_paper.py with paper_runs.csv, analyze.py
  paper/                       figure scripts, make_figures.py, supp_tables.py, supp_table3.py, spearman_p.py,
                               sensor_robustness.py and source_data/
dns/                           the pseudo-spectral DNS solver and the pipeline that generates the DNS data
data/                          per-flow scales, the paper's plans and run errors, the draws of the sensor-robustness
                               study, and dns/ for the DNS data (not in git)
docs/                          the project page (index.html) and Supplementary Software 1, the interactive
                               walkthrough (WANO_interactive_walkthrough.html), served by GitHub Pages
  assets/                      the banner and the animation of this README, and make_assets.py, which draws them
                               from scripts/paper/source_data and data/paper_plans.json
tests/                         pytest suite: planner, model, assembly, short runs, statistics, figures, DNS flows and
                               data
```

## Citation

If you use WANO, please cite the paper:

> Zhou, W., Miwa, S., Xu, R., Wang, X., Wang, H., Wang, K., Huang, Y., Kumar, R., Nishimura, Y., Yokoyama, R.,
> Suzuki, S. & Okamoto, K. *Sparse sensors reveal before training whether time windows help or hurt
> physics-informed neural operators.* Submitted.

and the software:

> Zhou, W., Miwa, S., Xu, R., Wang, X., Wang, H., Wang, K., Huang, Y., Kumar, R., Nishimura, Y., Yokoyama, R.,
> Suzuki, S. & Okamoto, K. *WANO: window-adaptive neural operator* (version 1.0.0). Zenodo
> https://doi.org/10.5281/zenodo.25051242 (2026).

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@unpublished{zhou_wano_article,
  author = {Zhou, Wen and Miwa, Shuichiro and Xu, Ruicong and Wang, Xiaowen and Wang, Hanyu and Wang, Kai and
            Huang, Yangkai and Kumar, Ravinder and Nishimura, Yosuke and Yokoyama, Ryo and Suzuki, Shunichi and
            Okamoto, Koji},
  title  = {Sparse sensors reveal before training whether time windows help or hurt physics-informed neural operators},
  note   = {Submitted}
}

@software{zhou_wano_software,
  author    = {Zhou, Wen and Miwa, Shuichiro and Xu, Ruicong and Wang, Xiaowen and Wang, Hanyu and Wang, Kai and
               Huang, Yangkai and Kumar, Ravinder and Nishimura, Yosuke and Yokoyama, Ryo and Suzuki, Shunichi and
               Okamoto, Koji},
  title     = {{WANO}: window-adaptive neural operator},
  version   = {1.0.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25051242},
  url       = {https://doi.org/10.5281/zenodo.25051242}
}
```

</details>

`CITATION.cff` holds both references for GitHub's citation button, with the article as the preferred citation. The
DNS data are archived at https://doi.org/10.5281/zenodo.25051233.

## License

MIT (see `LICENSE`).

## Contact

Wen Zhou (zhouwen@g.ecc.u-tokyo.ac.jp) and Shuichiro Miwa (miwa@n.t.u-tokyo.ac.jp), School of Engineering, The
University of Tokyo.
