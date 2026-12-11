# Figures, tables and source data of the paper

```bash
python scripts/paper/make_figures.py      # all 18 figures into ./figures (PDF and 800 dpi PNG)
python scripts/paper/make_figures.py --jobs 4                            # four figure scripts at a time
python scripts/paper/make_figures.py --out DIR --only fig4 suppfig1      # some figures into another folder
python scripts/paper/fig4.py              # one figure
python scripts/paper/supp_tables.py       # Supplementary Tables 1 to 5 and 9 to 11, statistics of Supplementary Notes 1, 4 and 6
python scripts/analyze.py                 # Table 1 and the other main statistics, from the run errors
python scripts/paper/supp_table3.py      # Supplementary Tables 3a to 3c (three seeds, with the DNS rows of 3b and 3c)
python scripts/paper/spearman_p.py       # the permutation P of every rank statistic (--quick: the fast ones)
python scripts/paper/sensor_robustness.py --draws data/sensor_robustness_draws.csv.gz   # Supplementary Table 6
```

`make_figures.py` writes the main figures as `Fig1` to `Fig9` and the Supplementary Figures as `si/SuppFig1` to
`si/SuppFig9`. The figure folder is `--out`, else `$WANO_FIGURE_DIR`, else `figures/` in the repository, and a figure
script run on its own uses the same folder. `WANO_FIGURE_FORMATS` chooses the formats from `pdf`, `png` (800 dpi),
`svg` (text kept as text) and `tiff` (1200 dpi, LZW compression), comma-separated. The default is `pdf,png`, and the
paper's figures use `pdf,png,tiff`. The PDF keeps its text and lines as vectors and holds the 3D renders as 1200 dpi
images.

On an Intel Core i9-13900K, the 18 figures take about 5 minutes one script at a time and about 2.5 minutes with
`--jobs 4`. Fig. 2 (about 2 minutes), Supplementary Fig. 1 and Fig. 3 (about 1 minute each) take most of it, and most
of the other scripts finish within a few seconds each. `supp_tables.py` takes about 40 seconds and 6 GB of memory
(the exact P and the sensor records of Supplementary Note 6, rebuilt in 8 processes), `supp_table3.py` a few seconds.

`source_data/` holds the numbers behind every panel, one table per panel (`Fig2_c.csv` is panel c of Fig. 2), and
`Table1.csv`, the per-flow ratios and pooled values of Table 1 over three seeds, which
`scripts/analyze.py --table1-csv` writes. Table 1, the gray diamond of Fig. 4b and Fig. 5a are over the three seeds
0, 1000003 and 2000003, and their tables hold each seed. The
tables of the 3D renders and of the field maps are gzipped (`.csv.gz` in the list below). Each figure script reads only
its own tables and `flows.csv`, the list of the 29 benchmark flows and the 15 DNS flows with their families.
`wano_style.py` holds the shared style and `render3d.py` the 3D renders. The scripts need only numpy, scipy, pandas
and matplotlib. With matplotlib 3.10.9 and the Arial font on Linux, they reproduce the paper's figures exactly. Without
Arial, matplotlib falls back to Liberation Sans or DejaVu Sans.

A flow is named by the letter of its family (P, I, T, S, O) and its rank by sigma1 within the family, and the DNS
flows are DNS1 to DNS15. Error ratios are WANO's error over a comparator's, so values below 1 favor WANO.

## Figures

| Figure | Script | Panel | Source data | Content |
|---|---|---|---|---|
| Fig. 1, Sparse sensor records plan the time windows before training | `fig1.py` | a | `Fig1_a.csv.gz` | inputs for flow I6: the nine Re (4 training, 5 test), the 3D render at t = 0 with the 64 sensors, and the records of the ringed sensor at the 4 training Re with the six switches |
| | | b | `Fig1_b.csv` | the plan before training: target sizes and sigma1, the count rule with N = 12, the load density with the equal-load cuts |
| | | c | `Fig1_c.csv.gz` | windowed training with warm start: the 12 windows, three consecutive windows and the states handed over at their cuts |
| | | d | `Fig1_d.csv.gz` | outputs: WANO's velocity, pressure and temperature at test Re 200 and t = T, with the errors at t = T of WANO and of the single network at equal GPU time |
| Fig. 2, The plan at work on one flow | `fig2.py` | a | `Fig2_a.csv` | I6: the temperature record of one sensor at the 4 training Re and the sensed rate of change M/<M>, with the six switches |
| | | b | `Fig2_b.csv` | target sizes of the horizon and of its two halves, sigma1 and N |
| | | c | `Fig2_c.csv` | load density, WANO's 12 windows and 12 equal windows |
| | | d | `Fig2_d.csv.gz` | velocity, pressure and temperature at test Re 200 and t = T for the reference, equal windows and WANO (learning rate 1e-3, seed 0), the errors at t = T and the test errors of both chains |
| Fig. 3, Twenty-nine benchmark flows span five mechanisms of time dependence | `fig3.py` | a | `Fig3_a.csv.gz` | one flow per family (P5, I1, T6, S2, O5) and the DNS flow DNS2: fields, streamlines, M(t)/<M> and WANO's windows |
| | | b | `Fig3_b.csv` | sigma1, planned N and the single-network decision of the 29 benchmark flows and the 15 DNS flows by family |
| Fig. 4, The sensor index predicts the gain from splitting | `fig4.py` | a | `Fig4_a.csv` | r against sigma1 for the 29 benchmark flows and the 15 DNS flows (three seeds, seed range), from which the script computes the Spearman rho of the benchmark flows and its exact two-sided permutation P |
| | | b | `Fig4_b.csv` | pooled r per sigma1 band and against WANO's single network at sigma1 < 0.8 (three seeds), with W/T/L and P |
| | | c | `Fig4_c.csv` | test errors of the split chain and of the single network at equal GPU time in the 410 test pairs (seed 0) |
| Fig. 5, The gain holds across fields, Reynolds numbers, and networks | `fig5.py` | a | `Fig5_a.csv` | test errors of the single network at equal GPU time and of WANO as deployed, per flow, per sigma1 band and over all 410 test pairs (three seeds and each seed) |
| | | b | `Fig5_b.csv` | the 13 flows with sigma1 >= 1.2 by field: errors of both methods for velocity, pressure and temperature, per flow and pooled |
| | | c | `Fig5_c.csv` | the same flows by test Re: errors and ratios at the interpolation Re, at the extrapolation Re and at each of the five test Re |
| | | d | `Fig5_d.csv` | WANO against stronger single networks at sigma1 >= 1.2, per flow and pooled, with the GPU time of each network relative to WANO |
| Fig. 6, Splitting pays when it shrinks the learning target | `fig6.py` | a | `Fig6_a.csv.gz` | canonical signals with their learning targets and sigma1 |
| | | b | `Fig6_b.csv.gz` | size of the learning target along the horizon in T6, I6 and I1, with the windows and the target-shrink factor F |
| | | c | `Fig6_c.csv` | r (seed 0) against F with the least-squares fit and its crossing of r = 1 |
| | | d | `Fig6_d.csv` | splitting (equal windows) against widening (width 512) across sigma1 |
| Fig. 7, Equal-load cuts prevent hand-off failures | `fig7.py` | a | `Fig7_a.csv` | I5: M/<M> with the pulses, WANO's windows against equal windows |
| | | b | `Fig7_b.csv` | I5: final PDE loss per window |
| | | c | `Fig7_c.csv` | error of equal windows over WANO's against time in I5 and I6 at three seeds, and the errors of both chains over [0, T] |
| | | d | `Fig7_d.csv` | histogram of the window loads under WANO's cuts and under equal windows |
| Fig. 8, The plan carries over to direct numerical simulations | `fig8.py` | a | `Fig8_a.csv.gz` | temperature at test Re 400 in DNS4 (t = T/2), DNS1 and DNS3 (t = T/4), one flow per sigma1 band: DNS reference with the 32 sensors, the split chain and the single network at equal GPU time |
| | | b | `Fig8_b.csv` | M/<M> and the split chain's windows, with sigma1 and N |
| | | c | `Fig8_c.csv` | relative test error against time (seed 0) |
| | | d | `Fig8_d.csv` | r of the 15 DNS flows by sigma1 band, over all test pairs and per field group, per seed and over three seeds, and pooled per band |
| Fig. 9, Network, window, and planning algorithm | `fig9.py` | a | `Fig9_a.csv` | constants of the PI-DeepONet of one window |
| | | b | `Fig9_b.csv.gz` | one window of I6: the state handed over, the gated network output and the prediction, with the gate and the training interval |
| | | c | `Fig9_c.csv` | constants of the planning algorithm and its computing times per flow |
| Supplementary Fig. 1, Flow I6 through time | `suppfig1.py` | a | `SuppFig1_a.csv.gz` | velocity at four instants at test Re 200: streamlines of the reference and of WANO |
| | | b | `SuppFig1_b.csv.gz` | pressure at the four instants, reference and WANO |
| | | c | `SuppFig1_c.csv.gz` | temperature at the four instants, reference and WANO |
| | | d | `SuppFig1_d.csv` | relative error of WANO and of the single network at equal GPU time against time and at the four instants |
| Supplementary Fig. 2, The plans of the 29 benchmark flows | `suppfig2.py` | a | `SuppFig2_a.csv` | periodic or pulsating forcing (P1 to P5): M(t)/<M> with the planned windows or WANO's single network, sigma1 and N |
| | | b | `SuppFig2_b.csv` | impulsive events (I1 to I7) |
| | | c | `SuppFig2_c.csv` | bulk translation (T1 to T6) |
| | | d | `SuppFig2_d.csv` | shear transients (S1 to S6) |
| | | e | `SuppFig2_e.csv` | onset or merger (O1 to O5) |
| Supplementary Fig. 3, Test errors of the 29 benchmark flows by field | `suppfig3.py` | a | `SuppFig3_a.csv` | velocity: errors of the split chain and of the single network at equal GPU time per flow at the interpolation and the extrapolation Re (seed 0) |
| | | b | `SuppFig3_b.csv` | pressure |
| | | c | `SuppFig3_c.csv` | temperature |
| Supplementary Fig. 4, Other count coefficients do not lower the error, and the sensor index sigma1 orders the gain better than nine other indicators | `suppfig4.py` | a | `SuppFig4_a.csv` | the count coefficients c = 5 and 20 against WANO's c = 10, per flow and pooled |
| | | b | `SuppFig4_b.csv` | the Spearman rho of log r (seed 0) with sigma1 and with nine other indicators |
| | | c | `SuppFig4_c.csv` | rho of sigma1 under 2,000 resamples of the training sensors |
| Supplementary Fig. 5, Robustness of the sensor index sigma1 to the sensors and to its constants | `suppfig5.py` | a | `SuppFig5_a.csv` | sigma1 per flow under 2,000 resamples of the training sensors |
| | | b | `SuppFig5_b.csv` | rho under the resamples and ten Sobol sensor sets |
| | | c | `SuppFig5_c.csv` | change of rho with the constants of sigma1 |
| Supplementary Fig. 6, Error ratio through the horizon and error growth, by band of the sensor index sigma1 | `suppfig6.py` | a | `SuppFig6_a.csv` | r per tenth of the horizon, per sigma1 band and per flow (seed 0) |
| | | b | `SuppFig6_b.csv` | error growth from the first to the second half of the horizon, split chain and single network at equal GPU time |
| Supplementary Fig. 7, Temperature fields of the 15 direct numerical simulation (DNS) flows | `suppfig7.py` | a | `SuppFig7_a.csv.gz` | temperature of DNS4 to DNS9 (sigma1 < 0.8) at t = 0, T/4, T/2, 3T/4 and T at training Re 566, with the 32 sensors |
| | | b | `SuppFig7_b.csv.gz` | the same for DNS10, DNS1, DNS11, DNS12 and DNS13 (0.8 <= sigma1 < 1.2) |
| | | c | `SuppFig7_c.csv.gz` | the same for DNS2, DNS14, DNS15 and DNS3 (sigma1 >= 1.2) |
| Supplementary Fig. 8, Time-averaged error maps of the temperature in the 15 direct numerical simulation (DNS) flows | `suppfig8.py` | a | `SuppFig8_a.csv.gz` | time-averaged error maps of the temperature for the split chain and for the single network at equal GPU time, with the 32 sensors |
| | | b | `SuppFig8_b.csv` | relative error of the temperature at each test Re and over all of them, three seeds |
| Supplementary Fig. 9, Grids and convergence of the 15 direct numerical simulation (DNS) flows | `suppfig9.py` | a | `SuppFig9_a.csv` | grid points per side at the nine Re |
| | | b | `SuppFig9_b.csv` | grid (coarser and finer) and time-step convergence at Re 1,600 |

## Tables

| Table | Where its numbers come from |
|---|---|
| Table 1, Gain from splitting and from equal-load cuts by sigma1 band | `Table1.csv` (three seeds); `scripts/analyze.py`, section 2 (from `data/paper_errors.csv`), gives it at seed 0 and over three seeds, and `--table1-csv` writes the whole table |
| Supplementary Table 1, The 29 benchmark flows by family and sigma1 | `supp_tables.py`: T, Re, Pr, Ri and the kind of reference from `wano/cases/`, sigma1 and N from `data/paper_plans.json`, r at the three seeds from Fig4_a |
| Supplementary Table 2, Learning-rate picks per flow | `supp_tables.py`, with the picks of `scripts/analyze.py`, section 1 (the column `pick` of `scripts/paper_runs.csv`) |
| Supplementary Tables 3a to 3c, Test errors by field and by Reynolds number, and per flow, over three seeds | `supp_table3.py`, from `data/paper_errors.csv` (the runs at the seeds 0, 1000003 and 2000003, the DNS flows in 3b and 3c included) with the statistics of `wano/statistics.py`; `supp_tables.py` prints them and the seed-0 values of Table 3a, checked against the pooled rows of Fig5_b and Fig5_c and the seed-0 columns of Fig5_a |
| Supplementary Table 4, WANO against single networks in the 13 flows with sigma1 >= 1.2 | `supp_tables.py`, from Fig5_d and, for the single network at the same steps, from `data/paper_errors.csv` |
| Supplementary Table 5, Count coefficient per flow | `supp_tables.py`, from SuppFig4_a (N and the ratios against WANO's three seeds) and from `data/paper_errors.csv` (the ratios against WANO's seed-0 run) |
| Supplementary Table 6, The plan under sensor noise, fewer sensors, and other sensor placements | `sensor_robustness.py`, from the closed forms of the benchmark flows (every draw seeded; `data/sensor_robustness_draws.csv.gz` holds them) and the three-seed log r of `data/paper_errors.csv` |
| Supplementary Table 7, Six alternative window rules against WANO | further runs of the paper at seed 0 and learning rate 1e-3, which are not among the 1039 runs of `data/paper_errors.csv` |
| Supplementary Tables 8a and 8b, Parameters and training settings (8a) and numerics and checks (8b) of the 15 DNS flows | the DNS manifests (`data/README.md`) and `dns/flows.py`, SuppFig9_a and SuppFig9_b, `data/paper_plans.json` (sigma1 and N, which fix the steps 3,000 N and 1.2 x 3,000 N) and the learning-rate picks of `scripts/analyze.py`, section 1 |
| Supplementary Table 9, Results of the 15 DNS flows by sigma1 band | `supp_tables.py`, from `scripts/analyze.py`, section 6 (from `data/paper_errors.csv`, three seeds) |
| Supplementary Table 10, Error ratio of the split chain to the single network at equal GPU time by sigma1 band in the benchmark flows, the DNS flows, and all 44 flows | `supp_tables.py`, from `scripts/analyze.py`, section 6 |
| Supplementary Tables 11a and 11b, Single network over [0, T] with and without the cap on its time bandwidth (11a) and pooled ratios to the capped and to the better-of single network by sigma1 band (11b) | `supp_tables.py`, from `scripts/analyze.py`, section 7 |

`supp_tables.py` prints the tables with the rows and values of the Supplementary Information, and with them the
statistics of three Supplementary Notes: the test pairs and split chains of the benchmark (Note 1), the pooled ratios
of WANO to the single networks with their GPU times (Note 4), and the P of rho, its range with each flow left out,
the within-family rho and splitting against widening (Note 6, from Fig4_a and Fig6_d), the threshold learned on four
families and applied to the fifth and sigma1 from the sensor records of one field alone (Note 6, from Fig4_a and the
records rebuilt from the closed forms), and the DNS flows per seed by sigma1 band (Note 6, from
`data/paper_errors.csv`).

| Supplementary Note | Tables and figures |
|---|---|
| 1, The 29 benchmark flows | Supplementary Table 1, Supplementary Figs. 1 and 2 |
| 2, Training recipe and learning rates | Supplementary Table 2 |
| 3, Errors by field and by Reynolds number | Supplementary Tables 3a to 3c, Supplementary Fig. 3 |
| 4, Single networks at other budgets and sizes | Supplementary Table 4 |
| 5, Count coefficient | Supplementary Table 5 |
| 6, Statistics of sigma1 and three training seeds | Supplementary Figs. 4, 5 and 6 |
| 7, Sensor noise, count, and placement | Supplementary Table 6 |
| 8, Six alternative window rules | Supplementary Table 7 |
| 9, The direct numerical simulation flows | Supplementary Tables 8 to 10, Supplementary Figs. 7, 8 and 9 |
| 10, First-window cap and other planning constants | |
| 11, Time bandwidth of single networks | Supplementary Table 11 |

The source data come from the plans, the exact fields of the benchmark flows, the training runs (those of
`scripts/paper_runs.csv` and those of the paper's other comparisons), the predictions of the saved weights and the DNS
data. A run appears in them by its method, learning rate and seed, for example "WANO split chain, learning rate 2e-3,
seed 0".
