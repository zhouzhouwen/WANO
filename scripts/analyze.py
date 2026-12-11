"""Rebuild the paper's main statistics from the errors of the training runs.

    python scripts/analyze.py                                  # the 1039 runs of the paper (data/paper_errors.csv)
    python scripts/analyze.py --results results                # your run files, written by scripts/train.py
    python scripts/analyze.py --results results --export-errors errors.csv   # and their error table
    python scripts/analyze.py --table1-csv Table1.csv          # and Table 1 as its source-data table (three seeds)

Without --results the script reads data/paper_errors.csv (wano/runs.py describes the table); with --results it reads
every run file <results>/<flow>/<name>.json that scripts/train.py or scripts/evaluate.py wrote with the paper's
settings, and the runs that differ from them only in their steps per window (train.py --window-steps, label suffix
_ws<steps>, the split chains of the fixed-budget check). The configurations are 'split' (WANO's window chain in every
flow, train.py --method wano --no-guard), 'single' (a single network with the same total steps), 'single x1.2' (a
single network with 1.2 times the steps, equal GPU time) and 'equal' (equal windows). WANO as deployed is the split
chain where sigma1 >= 0.8 and WANO's single network where sigma1 < 0.8.

Each flow and configuration uses the seed-0 learning rate with the lowest error at the 4 training Re; the seeds 1000003
and 2000003 reuse it, and equal windows run at 1e-3 (in I5 and I6 also at the split chain's rate). A pick is settled
once a seed-0 run lies within a factor 2 on each side of it, or it sits at that end of the grid 6.25e-5 ... 8e-3, or
the run table (--table) marks it; section 1 lists the picks that are not ('open brackets').

Sections:
  1  learning-rate picks, checked against the pick column of the run table
  2  Table 1: lr 1e-3, same total steps, by sigma1 band, at seed 0 and over the three seeds (the paper's Table 1)
  3  split chain / single network at equal GPU time, seed 0, picked rates
  4  the single-network rule and WANO as deployed, seed 0 and three seeds (against the single network at equal GPU
     time and at the same steps; the split chain against WANO's single network where sigma1 < 0.8)
  5  three seeds: split chain / single x1.2 by band, the relation to sigma1 (Spearman rho of sigma1 and the three-seed
     log r with its exact two-sided permutation P and, for comparison, its t-approximation P, rho with each flow left
     out in turn, AUC, leave-one-out accuracy with its exact permutation P, logistic crossing), split chain / equal
     windows
  6  the DNS flows: seed 0; the three seeds per flow and pooled by sigma1 band (two-level bootstrap), the split chain
     against the single network at equal GPU time (r, also per field), WANO as deployed against it, the split chain
     against WANO's single network where sigma1 < 0.8 and against equal windows; the three bands of r and of
     WANO as deployed for the benchmark flows, the DNS flows and all flows (Supplementary Tables 9 and 10)
  7  the time bandwidth of single networks: where the cap of 48 binds, the networks without it (single_nocap,
     single_x1.2_nocap) at their own picks, the better of the capped and the uncapped network by the training-Re
     error, and the comparisons of sections 2 to 4 and 6 against both baselines
  8  I5 and I6: equal windows at the split chain's learning rate / split chain, per seed, with the diverged networks
  9  the fixed training budget: the split chain and the single network both at 30,000 steps (seed 0, lr 1e-3), the
     Spearman rho of sigma1 and log r with its exact P, and the pooled ratios by band (Methods, training budget)
The Wilcoxon P of the three sigma1 bands of one comparison come with their Holm adjustment (wano/statistics.py). A
comparison whose runs are not all there prints 'pending'. --table1-csv writes Table 1 over the three seeds as its
source-data table (scripts/paper/source_data/Table1.csv): per flow the three-seed and per-seed ratios, per band the
pooled ratios with their intervals, W/T/L, P and the Holm adjustment.
The exact P of a Spearman correlation counts all n! pairings of the ranks by dynamic programming
(wano.statistics.spearman_p), which takes about 5 s for the rho of section 5 and about a minute for that of section 9.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats as ss

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wano import statistics as st  # noqa: E402
from wano.keys import DNS_FLOWS, FLOWS, short  # noqa: E402
from wano.runs import (lr_tag, read_error_table, read_runs, run_label, time_bandwidth,  # noqa: E402
                       write_error_table)
from wano.sigma import window_count  # noqa: E402

SEEDS = (0, 1000003, 2000003)
SPLIT, SINGLE, SINGLE12, EQUAL = "wano_noguard", "single", "single_x1.2", "equal"
SINGLE_NC, SINGLE12_NC = "single_nocap", "single_x1.2_nocap"        # the single networks without the time cap
NO_CAP = {SINGLE: SINGLE_NC, SINGLE12: SINGLE12_NC}
MATCHED_FLOWS = ("I5_pulsed_lattice_switching_2d", "I6_abc_switching_3d")
SCALES_DIR = REPO / "data" / "scales"
LR_ORDER = (1e-3, 2e-3, 4e-3, 5e-4, 8e-3, 2.5e-4, 1.25e-4, 6.25e-5)   # the order in which the learning rates are run
LR_MIN, LR_MAX = min(LR_ORDER), max(LR_ORDER)                       # the ends of the grid (rates a factor 2 apart)
BANDS = (("sigma1 < 0.8", 0.0, 0.8), ("0.8 <= sigma1 < 1.2", 0.8, 1.2), ("sigma1 >= 1.2", 1.2, math.inf),
         ("all", 0.0, math.inf))
HOLM_BANDS = tuple(b for b, _, _ in BANDS[:3])       # the family of a Holm adjustment: the three sigma1 bands
# seed of the two-level bootstrap of each three-seed band (every band of at least 2 flows); these seeds give the
# paper's intervals of all five bands
BAND_BOOT_SEED = {"all": 7, "sigma1 >= 1.2": 8, "0.8 <= sigma1 < 1.2": 9, "sigma1 < 0.8": 10, "sigma1 >= 1.7": 21}
WINDOW_STEPS = 3000                  # the paper's steps per window
BUDGET = 30_000                      # the common total steps of the fixed-budget check (section 9)


def table_label(meta):
    """The label of a run in the error table and the analysis: its configuration's label for the paper's settings,
    label + '_ws<steps>' for a run that differs from them only in its steps per window (train.py --window-steps, as the
    split chains of the fixed-budget check), None for any other run (left out)."""
    if meta.get("paper_settings") is not False:
        return meta["label"]
    ws, name = meta.get("window_steps"), meta.get("name", "")
    if ws and int(ws) != WINDOW_STEPS and name.endswith(f"_ws{int(ws)}") and "_cfg" not in name:
        return f"{meta['label']}_ws{int(ws)}"
    return None


def budget_labels(sigma1):
    """The labels of the split chain and the single network at the common BUDGET steps of a flow with this sigma1:
    the split chain at round(BUDGET / N) steps per window (N = clip(round(10 sigma1), 4, 20)), the single network with
    the steps factor BUDGET / (3,000 N) (train.py --steps-factor); at N = 10 both are the paper's runs at 3,000 steps
    per window."""
    n = window_count(sigma1)
    ws = int(round(BUDGET / n))
    return (SPLIT if ws == WINDOW_STEPS else f"{SPLIT}_ws{ws}",
            run_label("single", True, BUDGET / (WINDOW_STEPS * n)), n, ws)


class Runs:
    """The runs, indexed by (flow, label, seed) -> {lr: record}; records hold the test errors and the training-Re error
    of a run. ``runs`` yields run files (or error-table runs, wano.runs.read_error_table)."""

    def __init__(self, runs):
        self.by = {}
        self.sigma1 = {}
        self.n = self.skipped = 0
        for j in runs:
            m = j["meta"]
            if "eval" not in j:
                continue
            label = table_label(m)
            if label is None:                                # other training settings
                self.skipped += 1
                continue
            rec = dict(errors=st.errors(j["eval"]), train_error=st.train_error(j["eval"]),
                       diverged=m.get("diverged_models"))              # None in the error table, which omits it
            self.by.setdefault((m["flow"], label, int(m["seed"])), {})[float(m["lr"])] = rec
            self.sigma1.setdefault(m["flow"], float(m["plan"]["sigma1"]))
            self.n += 1

    def at(self, flow, label, seed, lr):
        return (self.by.get((flow, label, seed)) or {}).get(lr)

    def pick(self, flow, label):
        """The seed-0 learning rate with the lowest training-Re error (a non-finite error never wins)."""
        runs = self.by.get((flow, label, 0)) or {}
        lrs = sorted(runs, key=lambda lr: LR_ORDER.index(lr) if lr in LR_ORDER else len(LR_ORDER))
        if not lrs:
            return None
        return min(lrs, key=lambda lr: (not math.isfinite(runs[lr]["train_error"]), runs[lr]["train_error"]))

    def bracket(self, flow, label, confirmed=None):
        """The seed-0 pick of ``label`` in ``flow`` and the rates its learning-rate bracket still lacks: the bracket
        is closed when a seed-0 run lies within a factor 2 on each side of the pick, or the pick sits at that end of
        the grid (LR_ORDER), or the pick is ``confirmed`` (the run table's pick of this flow and configuration).
        Returns (pick, missing rates); pick None without runs."""
        lrs = self.by.get((flow, label, 0)) or {}
        p = self.pick(flow, label)
        if p is None or p == confirmed:
            return p, []
        eps = 1e-9
        missing = []
        if p / 2 > LR_MIN * (1 - eps) and not any(p / 2 * (1 - eps) <= r < p for r in lrs):
            missing.append(p / 2)
        if 2 * p < LR_MAX * (1 + eps) and not any(p < r <= 2 * p * (1 + eps) for r in lrs):
            missing.append(2 * p)
        return p, missing

    def errors(self, flows, label, seed=0, lr=None):
        """flow -> test errors of the run at ``lr`` (None: the seed-0 pick of the flow)."""
        out = {}
        for c in flows:
            r = self.at(c, label, seed, lr if lr is not None else self.pick(c, label))
            if r is not None:
                out[c] = r["errors"]
        return out


def band_flows(runs, flows, lo, hi):
    return [c for c in flows if c in runs.sigma1 and lo <= runs.sigma1[c] < hi]


def fmt_p(r):
    p, holm = r.get("wilcoxon_p"), r.get("wilcoxon_p_holm")
    text = f"  Wilcoxon P {p:.3g}" if p is not None and math.isfinite(p) else ""
    return text + (f" (Holm {holm:.3g})" if holm is not None else "")


def fmt(r):
    if not r:
        return "(no runs)"
    ci = f"[{r['ci'][0]:.2f}-{r['ci'][1]:.2f}]" if r.get("ci") and r["ci"][0] is not None else "[CI n/a]"
    return (f"{r['ratio']:.3f} {ci} median {r['median']:.3f}  W/T/L {'/'.join(map(str, r['wtl']))} of {r['n']}"
            + fmt_p(r))


def add_holm(results):
    """Holm-adjust the Wilcoxon P of one comparison over the three sigma1 bands (results: band -> result or None)."""
    res = [results.get(b) for b in HOLM_BANDS]
    for r, adj in zip(res, st.holm([r.get("wilcoxon_p") if r else None for r in res])):
        if r:
            r["wilcoxon_p_holm"] = adj


def table_picks(table):
    """[(flow, label, lr)] of the seed-0 rows of the run table marked pick = 1 among the configurations whose learning
    rate is picked (the split chain, the single network at 1 or 1.2 times WANO's steps, at 3,000 steps per window;
    equal windows and the fixed-budget runs run at fixed rates); a row with no_time_cap = 1 is the single network
    without the time cap."""
    out = []
    for row in table:
        if row["seed"] != "0" or row["pick"] != "1" or row["method"] == "equal":
            continue
        if int(row.get("window_steps") or WINDOW_STEPS) != WINDOW_STEPS or float(row["steps_factor"]) not in (1.0, 1.2):
            continue
        label = SPLIT if row["method"] == "wano" else (SINGLE12 if float(row["steps_factor"]) != 1.0 else SINGLE)
        if row.get("no_time_cap") == "1":
            label = NO_CAP.get(label, label)
        out.append((row["flow"], label, float(row["lr"])))
    return out


def section_picks(runs, table):
    out = {}
    for label in (SPLIT, SINGLE, SINGLE12, SINGLE_NC, SINGLE12_NC):
        out[label] = {c: runs.pick(c, label) for c in FLOWS + DNS_FLOWS if runs.pick(c, label) is not None}
    tab = {(c, lab): lr for c, lab, lr in table_picks(table)}
    agree, disagree = Counter(), Counter()       # key: the single networks without the time cap (True) or not
    for c, label, lr in table_picks(table):
        got = out[label].get(c)
        if got is not None:
            agree[label in NO_CAP.values()] += got == lr; disagree[label in NO_CAP.values()] += got != lr
    open_ = {f"{label} {short(c)}": [lr_tag(x) for x in runs.bracket(c, label, tab.get((c, label)))[1]]
             for label, picks in out.items() for c in picks}
    open_ = {k: v for k, v in open_.items() if v}
    lines = ["1. Learning-rate picks, seed 0, by the error at the 4 training Re"]
    for label, picks in out.items():
        cnt = Counter(v for c, v in picks.items() if c in FLOWS)
        if label in NO_CAP.values() and not picks:
            continue
        lines.append(f"   {label:13s} " + ", ".join(f"{lr_tag(lr)} x{n}" for lr, n in sorted(cnt.items())) +
                     f"  ({len(FLOWS)} benchmark flows: {sum(cnt.values())})")
    lines.append(f"   agreement with scripts/paper_runs.csv: {agree[False]} picks equal, {disagree[False]} different"
                 + (f"; single networks without the time cap: {agree[True]} equal, {disagree[True]} different"
                    if agree[True] + disagree[True] else ""))
    lines.append("   open learning-rate brackets (no run within a factor 2 on one side of the pick, short of the end "
                 "of the grid, at a pick the run table does not confirm): "
                 + (", ".join(f"{k} (" + " ".join(v) + " not run)" for k, v in open_.items()) if open_ else "none"))
    return dict(picks=out, table_agree=agree[False], table_disagree=disagree[False], table_agree_nocap=agree[True],
                table_disagree_nocap=disagree[True], open_brackets=open_), lines


def section_table1(runs):
    out, lines = {}, ["2. Table 1: seed 0, lr 1e-3, same total steps (equal = equal windows, split = the split chain)"]
    e = {lab: runs.errors(FLOWS, lab, 0, 1e-3) for lab in (SPLIT, SINGLE, EQUAL)}
    cols = (("equal_over_single", "equal / single"), ("split_over_equal", "split / equal"),
            ("split_over_single", "split / single"))
    for name, lo, hi in BANDS:
        fl = band_flows(runs, FLOWS, lo, hi)
        out[name] = dict(n=len(fl), equal_over_single=st.compare(e[EQUAL], e[SINGLE], fl),
                         split_over_equal=st.compare(e[SPLIT], e[EQUAL], fl),
                         split_over_single=st.compare(e[SPLIT], e[SINGLE], fl))
    for k, _ in cols:
        add_holm({b: out[b][k] for b in HOLM_BANDS})
    for name, _, _ in BANDS:
        lines.append(f"   [{name}, n {out[name]['n']}]")
        for k, lab in cols:
            lines.append(f"      {lab:15s} {fmt(out[name][k])}")
    return out, lines


def section_table1_seeds(runs):
    """Table 1 of the paper: the three networks at lr 1e-3 and the same total steps, over the three seeds. A flow's
    ratio is the geometric mean of its three per-seed ratios; per band the pair-weighted pooled ratio with its
    two-level bootstrap interval (BAND_BOOT_SEED), W/T/L of the three-seed flow ratios, the Wilcoxon P and its Holm
    adjustment over the three bands, and the pooled ratio of each seed."""
    out, lines = {}, ["   three seeds (" + ", ".join(map(str, SEEDS)) + "), lr 1e-3 (Table 1 of the paper):"]
    cols = (("equal_over_single", EQUAL, SINGLE, "equal / single"), ("split_over_equal", SPLIT, EQUAL, "split / equal"),
            ("split_over_single", SPLIT, SINGLE, "split / single"))
    mats = {k: seed_matrix(runs, FLOWS, m, b, lr_b=1e-3, lr_m=1e-3) for k, m, b, _ in cols}
    for name, lo, hi in BANDS:
        fl = band_flows(runs, FLOWS, lo, hi)
        out[name] = dict(n=len(fl))
        for k, _, _, _ in cols:
            names, logr, logr_sum, pairs = mats[k]
            ix = [names.index(c) for c in fl if c in names]
            out[name][k] = (st.pooled_seeds(logr[ix], logr_sum[ix], pairs[ix], seed=BAND_BOOT_SEED[name])
                            if len(ix) == len(fl) and fl else None)
            if out[name][k]:
                out[name][k]["per_flow"] = {names[i]: math.exp(float(logr[i].mean())) for i in ix}
    for k, _, _, _ in cols:
        if all(out[b][k] for b in HOLM_BANDS):
            add_holm({b: out[b][k] for b in HOLM_BANDS})
    for name, _, _ in BANDS:
        lines.append(f"   [{name}, n {out[name]['n']}]")
        for k, _, _, text in cols:
            r = out[name][k]
            lines.append(f"      {text:15s} " + (fmt_seeds(r) if r else "pending (runs at the seeds 1000003 and "
                                                                      "2000003 missing)"))
    return out, lines


# the columns of Table 1's source-data table: its name, the key of section_table1_seeds, the two networks and the label
# of its pooled rows
TABLE1_COLUMNS = (("equal_over_single", "equal_over_single", EQUAL, SINGLE, "Equal windows / single network"),
                  ("split_chain_over_equal", "split_over_equal", SPLIT, EQUAL, "Split chain / equal windows"),
                  ("split_chain_over_single", "split_over_single", SPLIT, SINGLE, "Split chain / single network"))
SEED_COLUMNS = ("seed0", "second_seed", "third_seed")


def write_table1(runs, t1s, path):
    """Table 1 as its source-data table, over the three seeds (scripts/paper/source_data/Table1.csv): per flow (the
    analysis order) its sigma1, band and test pairs per seed, the three-seed ratio (the geometric mean of the per-seed
    ratios) and the per-seed ratios of the three networks at lr 1e-3 and the same total steps; per band and comparison
    the pooled three-seed ratio with its two-level bootstrap interval, W/T/L of the three-seed flow ratios (the
    first-named network better, tied within +-2 %, worse), the Wilcoxon P and its Holm adjustment over the three sigma1
    bands. t1s: the result of section_table1_seeds."""
    mats = {col: seed_matrix(runs, FLOWS, m, b, lr_b=1e-3, lr_m=1e-3) for col, _, m, b, _ in TABLE1_COLUMNS}
    head = (["row_type", "flow", "sigma1", "band", "n_pairs"] + [c for c, *_ in TABLE1_COLUMNS]
            + [f"{c}_{s}" for c, *_ in TABLE1_COLUMNS for s in SEED_COLUMNS]
            + ["comparison", "n_flows", "pooled", "ci_lo", "ci_hi", "W", "T", "L", "wilcoxon_P_two_sided",
               "wilcoxon_P_holm"])
    rows = []
    for c in FLOWS:
        if any(c not in names for names, *_ in mats.values()):
            continue
        n = {int(pairs[names.index(c), i]) for names, _, _, pairs in mats.values() for i in range(len(SEEDS))}
        assert len(n) == 1, f"{c}: the three comparisons or the seeds use different test pairs"
        band = next(b for b, lo, hi in BANDS[:3] if lo <= runs.sigma1[c] < hi)
        row = dict(row_type="flow", flow=short(c), sigma1=runs.sigma1[c], band=band, n_pairs=n.pop())
        for col, (names, logr, _, _) in mats.items():
            v = logr[names.index(c)]
            row[col] = math.exp(float(v.mean()))
            row.update({f"{col}_{s}": math.exp(float(x)) for s, x in zip(SEED_COLUMNS, v)})
        rows.append(row)
    for band, _, _ in BANDS:
        for _, k, _, _, label in TABLE1_COLUMNS:
            r = t1s[band][k]
            if r is None:
                raise SystemExit("Table 1 over three seeds is pending (runs at the seeds 1000003 and 2000003 missing)")
            rows.append(dict(row_type="band_pooled", band=band, comparison=label, n_flows=r["n"], pooled=r["ratio"],
                             ci_lo=r["ci"][0], ci_hi=r["ci"][1], W=r["wtl"][0], T=r["wtl"][1], L=r["wtl"][2],
                             wilcoxon_P_two_sided=r["wilcoxon_p"], wilcoxon_P_holm=r.get("wilcoxon_p_holm")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head, lineterminator="\n")
        w.writeheader()
        w.writerows({k: ("" if v is None else v) for k, v in row.items()} for row in rows)


def section_equal_gpu(runs):
    out, lines = {}, ["3. Split chain / single network at equal GPU time (1.2 x steps), seed 0, picked learning rates"]
    es, ec, eg = runs.errors(FLOWS, SPLIT), runs.errors(FLOWS, SINGLE12), runs.errors(FLOWS, SINGLE)
    n = {}
    for name, lo, hi in BANDS:
        fl = band_flows(runs, FLOWS, lo, hi)
        n[name] = len(fl)
        out[name] = dict(split_over_single_x12=st.compare(es, ec, fl), split_over_single=st.compare(es, eg, fl))
    for k in ("split_over_single_x12", "split_over_single"):
        add_holm({b: out[b][k] for b in HOLM_BANDS})
    for name, _, _ in BANDS:
        lines.append(f"   [{name}, n {n[name]}] split / single x1.2 {fmt(out[name]['split_over_single_x12'])}")
        lines.append(f"   [{name}, n {n[name]}] split / single      {fmt(out[name]['split_over_single'])}")
    return out, lines


def section_rule(runs):
    """The single-network rule (sigma1 < 0.8) and WANO as deployed, seed 0, picked learning rates."""
    es, eg, ec = runs.errors(FLOWS, SPLIT), runs.errors(FLOWS, SINGLE), runs.errors(FLOWS, SINGLE12)
    low = band_flows(runs, FLOWS, 0.0, 0.8)
    wano = {c: (eg if c in low else es)[c] for c in FLOWS if c in (eg if c in low else es)}
    out = dict(one_network_over_split=st.compare(eg, es, low), wano_over_single_x12=st.compare(wano, ec, list(FLOWS)),
               wano_over_single=st.compare(wano, eg, list(FLOWS)), one_network_flows=[short(c) for c in low])
    lines = ["4. The single-network rule (sigma1 < 0.8: " + " ".join(out["one_network_flows"]) + ") and WANO as "
             "deployed, seed 0, picked learning rates",
             f"   sigma1 < 0.8: WANO's single network / split chain {fmt(out['one_network_over_split'])}",
             f"   all {len(FLOWS)}: WANO / single x1.2 (equal GPU time)       {fmt(out['wano_over_single_x12'])}",
             f"   all {len(FLOWS)}: WANO / single (same steps)                {fmt(out['wano_over_single'])}"]
    return out, lines


def deployed_labels(runs, flows=FLOWS):
    """flow -> the label of WANO as deployed: the single network at the same steps where sigma1 < 0.8, the split chain
    elsewhere."""
    return {c: SINGLE if runs.sigma1[c] < 0.8 else SPLIT for c in flows if c in runs.sigma1}


def section_rule_seeds(runs):
    """WANO as deployed over the three seeds, rates frozen at the seed-0 picks: against the single network at equal
    GPU time and at the same steps by sigma1 band, and where sigma1 < 0.8 the split chain against WANO's single network
    (two-level bootstrap with BAND_BOOT_SEED, Holm over the bands). A band whose runs are not all there
    is pending."""
    out = {}
    lines = ["   three seeds (" + ", ".join(map(str, SEEDS)) + "), learning rates frozen at the seed-0 picks:"]
    dep = deployed_labels(runs)
    for key, label_b, text in (("wano_over_single_x12", SINGLE12, "WANO as deployed / single x1.2"),
                               ("wano_over_single", SINGLE, "WANO as deployed / single (same steps)")):
        names, logr, logr_sum, pairs = seed_matrix(runs, list(dep), dep, label_b)
        out[key] = {}
        for name, lo, hi in BANDS:
            fl = band_flows(runs, FLOWS, lo, hi)
            ix = [names.index(c) for c in fl if c in names]
            r = st.pooled_seeds(logr[ix], logr_sum[ix], pairs[ix], seed=BAND_BOOT_SEED[name]) \
                if fl and len(ix) == len(fl) else None
            out[key][name] = r
            lines.append(f"   [{name}, n {len(fl)}] {text}: " + (fmt_seeds(r) if r else
                                                                  f"pending ({len(fl) - len(ix)} flows without three "
                                                                  "seeds)"))
        if all(out[key][b] for b in HOLM_BANDS):
            add_holm(out[key])
    low = band_flows(runs, FLOWS, 0.0, 0.8)
    names, logr, logr_sum, pairs = seed_matrix(runs, low, SPLIT, SINGLE)
    r = st.pooled_seeds(logr, logr_sum, pairs, seed=BAND_BOOT_SEED["sigma1 < 0.8"]) if low and names == low else None
    out["split_over_one_network"] = r
    lines.append(f"   [sigma1 < 0.8, n {len(low)}] split chain / WANO's single network: "
                 + (fmt_seeds(r) if r else "pending"))
    return out, lines


def seed_matrix(runs, flows, label_m, label_b, lr_b=None, lr_m=None, field=None):
    """[flows, seeds] matrices of the flow log ratios (logr: mean over the pairs, logr_sum: sum, pairs: pair count) of
    label_m at its seed-0 pick (or at lr_m) against label_b (at its pick, or at lr_b), for the flows that have both
    runs at every seed (and, with ``field``, that field group). label_m may also be a dict flow -> label (WANO as
    deployed)."""
    rows, names = [], []
    for c in flows:
        lab_m = label_m[c] if isinstance(label_m, dict) else label_m
        lm = lr_m if lr_m is not None else runs.pick(c, lab_m)
        lb = lr_b if lr_b is not None else runs.pick(c, label_b)
        per = []
        for s in SEEDS:
            a, b = runs.at(c, lab_m, s, lm), runs.at(c, label_b, s, lb)
            per.append(st.flow_log_ratio(a["errors"], b["errors"], field=field) if a and b else None)
        if all(per):
            rows.append(per); names.append(c)
    logr = np.array([[p["log"] for p in r] for r in rows], float).reshape(len(rows), len(SEEDS))
    logr_sum = np.array([[p["sum"] for p in r] for r in rows], float).reshape(logr.shape)
    pairs = np.array([[p["n"] for p in r] for r in rows], float).reshape(logr.shape)
    return names, logr, logr_sum, pairs


def fmt_seeds(r):
    if not r or not r.get("n"):
        return "(no flows with all three seeds)"
    ci = f"[{r['ci'][0]:.2f}-{r['ci'][1]:.2f}]" if r["ci"][0] is not None else "[CI n/a]"
    return (f"{r['ratio']:.3f} {ci} median {r['median']:.3f}  W/T/L {'/'.join(map(str, r['wtl']))} of {r['n']}"
            + fmt_p(r) + "; per seed " + " ".join(f"{x:.3f}" for x in r["per_seed"]) + " (W/T/L " +
            ", ".join("/".join(map(str, w)) for w in r["wtl_per_seed"]) + ")")


def section_seeds(runs):
    out, lines = {}, ["5. Three seeds (0, 1000003, 2000003): learning rates frozen at the seed-0 picks"]
    names, logr, logr_sum, pairs = seed_matrix(runs, FLOWS, SPLIT, SINGLE12)
    s1 = np.array([runs.sigma1[c] for c in names])
    out["split_over_single_x12"] = {}
    lines.append(f"   split chain / single x1.2 (equal GPU time), {len(names)} flows with all three seeds")
    n = {}
    for name, lo, hi in BANDS + (("sigma1 >= 1.7", 1.7, math.inf),):
        ix = [i for i, c in enumerate(names) if lo <= runs.sigma1[c] < hi]
        n[name] = len(ix)
        out["split_over_single_x12"][name] = st.pooled_seeds(logr[ix], logr_sum[ix], pairs[ix],
                                                             seed=BAND_BOOT_SEED[name])
    add_holm(out["split_over_single_x12"])
    for name, r in out["split_over_single_x12"].items():
        lines.append(f"   [{name}, n {n[name]}] {fmt_seeds(r)}")
    if len(names) >= 8:
        rel = st.sigma1_relation(logr, s1, pairs)
        # rho on the seeds after the first, which the learning-rate picks did not use
        rel["rho_other_seeds"] = float(ss.spearmanr(s1, logr[:, 1:].mean(1)).statistic)
        # beside the exact permutation P (the P of the paper), the analytic two-sided P of rho (t approximation with
        # n - 2 degrees of freedom, scipy.stats.spearmanr), and rho with each flow left out in turn
        lbar = logr.mean(1)
        rel["rho_p_t"] = float(ss.spearmanr(s1, lbar).pvalue)
        loo = {short(c): float(ss.spearmanr(np.delete(s1, i), np.delete(lbar, i)).statistic)
               for i, c in enumerate(names)}
        lo, hi = min(loo, key=loo.get), max(loo, key=loo.get)
        rel["rho_leave_one_out"] = dict(min=loo[lo], min_without=lo, max=loo[hi], max_without=hi)
        out["sigma1_relation"] = rel
        cc = rel["crossing_ci"]
        lines.append(f"   sigma1 relation (n {rel['n']}): Spearman rho {rel['rho']:.3f} [{rel['rho_ci'][0]:.2f}, "
                     f"{rel['rho_ci'][1]:.2f}], two-sided permutation P {rel['rho_p_two']:.2e} "
                     f"({rel['rho_p_method']}; t approximation {rel['rho_p_t']:.1e}); per seed "
                     + " ".join(f"{x:.3f}" for x in rel["rho_per_seed"]) + "; on seeds "
                     + " and ".join(map(str, SEEDS[1:])) + f" (not used for the picks) {rel['rho_other_seeds']:.3f}")
        lines.append(f"      each flow left out in turn: rho from {loo[lo]:.2f} (without {lo}) to {loo[hi]:.2f} "
                     f"(without {hi})")
        lines.append(f"      AUC {rel['auc']:.3f}; "
                     f"leave-one-out accuracy {rel['loo_accuracy']:.3f} ({rel['loo_correct']}/{rel['loo_n']}, exact "
                     f"permutation P {rel['loo_perm_p']:.2e} = {rel['loo_p_hits']:,}/{rel['loo_p_arrangements']:,} "
                     f"arrangements of the labels; thresholds learned without each flow at sigma1 = "
                     f"{rel['loo_thresholds'][0]:.2f} to {rel['loo_thresholds'][1]:.2f}); "
                     f"logistic crossing sigma1 = {rel['logistic_crossing']:.3f} "
                     + (f"[{cc[0]:.2f}, {cc[1]:.2f}]" if cc[0] is not None else "[CI n/a]"))
    names_u, logr_u, logr_sum_u, pairs_u = seed_matrix(runs, FLOWS, SPLIT, EQUAL, lr_b=1e-3)
    r = st.pooled_seeds(logr_u, logr_sum_u, pairs_u, seed=7)
    out["split_over_equal"] = r
    lines.append(f"   split chain (picked rate) / equal windows (1e-3), all {len(names_u)} flows: {fmt_seeds(r)}")
    return out, lines


def section_dns(runs):
    out = {}
    lines = ["6. DNS flows, seed 0: split chain / single x1.2 at the picked learning rates; split / equal at 1e-3"]
    fl = [c for c in DNS_FLOWS if c in runs.sigma1]
    es, ec = runs.errors(fl, SPLIT), runs.errors(fl, SINGLE12)
    es1, eu = runs.errors(fl, SPLIT, 0, 1e-3), runs.errors(fl, EQUAL, 0, 1e-3)
    for c in fl:
        r, ru = st.compare(es, ec, [c]), st.compare(es1, eu, [c])
        out[c] = dict(sigma1=runs.sigma1[c], split_over_single_x12=r, split_over_equal=ru,
                      picks=dict(split=runs.pick(c, SPLIT), single_x12=runs.pick(c, SINGLE12)))
        lines.append(f"   {short(c):8s} sigma1 {runs.sigma1[c]:.3f}: split / single x1.2 "
                     f"{r['ratio'] if r else float('nan'):.3f} (rates {lr_tag(runs.pick(c, SPLIT))} | "
                     f"{lr_tag(runs.pick(c, SINGLE12))}),"
                     f" split / equal {ru['ratio'] if ru else float('nan'):.3f}")
    if fl:
        out["pooled"] = st.compare(es, ec, fl)
        out["pooled_split_over_equal"] = st.compare(es1, eu, fl)
        lines.append(f"   pooled over {len(fl)}: split / single x1.2 {fmt(out['pooled'])}")
        lines.append(f"   pooled over {len(fl)}: split / equal      {fmt(out['pooled_split_over_equal'])}")
        out["three_seeds"], more = dns_seeds(runs, fl)
        lines += more
        out["bands"], more = dns_bands(runs)
        lines += more
    return out, lines


def band_pools(runs, flows, label_m, label_b, lr_b=None, field=None):
    """Three-seed pooled ratios (pooled_seeds) of label_m against label_b over the flows of each sigma1 band and over
    all of ``flows``, in the order of ``flows`` (the order of the bootstrap), with the band's bootstrap seed
    (BAND_BOOT_SEED) and the Holm adjustment over the three bands. A band is None (pending) while one of its flows
    lacks a run at a seed; with ``field``, the flows without that field group are left out. Also returns the flows
    and the [flows, seeds] matrices of seed_matrix."""
    names, logr, logr_sum, pairs = seed_matrix(runs, flows, label_m, label_b, lr_b=lr_b, field=field)
    out = {}
    for name, lo, hi in BANDS:
        fl = band_flows(runs, flows, lo, hi)
        ix = [names.index(c) for c in fl if c in names]
        complete = field is not None or len(ix) == len(fl)
        out[name] = st.pooled_seeds(logr[ix], logr_sum[ix], pairs[ix], seed=BAND_BOOT_SEED[name]) \
            if ix and complete else None
    if all(out[b] for b in HOLM_BANDS):
        add_holm(out)
    return out, (names, logr, logr_sum, pairs)


def dns_bands(runs):
    """The DNS flows by sigma1 band over the three seeds, rates frozen at the seed-0 picks (Supplementary Tables 9 and
    10): per DNS flow and pooled per band, r = split chain / single network at equal GPU time (also per field group),
    WANO as deployed / single network at equal GPU time (the single network at the same steps where sigma1 < 0.8) and
    the split chain (picked rate) / equal windows (1e-3); where sigma1 < 0.8 the split chain against WANO's single
    network; the split chain / equal windows over the flows that WANO splits and over all DNS flows; and the
    bands of r and of WANO as deployed for the benchmark flows, the DNS flows and all flows."""
    dns = [c for c in DNS_FLOWS if c in runs.sigma1]
    groups = (("benchmark", [c for c in FLOWS if c in runs.sigma1]), ("DNS", dns),
              ("all", [c for c in FLOWS + DNS_FLOWS if c in runs.sigma1]))
    out = {}
    lines = ["   three seeds by sigma1 band (two-level bootstrap with the band's seed; Holm over the three bands):"]
    for g, fl in groups:
        rec = {}
        rec["split_over_single_x12"], mat = band_pools(runs, fl, SPLIT, SINGLE12)
        rec["wano_over_single_x12"], dmat = band_pools(runs, fl, deployed_labels(runs, fl), SINGLE12)
        low = band_flows(runs, fl, 0.0, 0.8)
        names, logr, logr_sum, pairs = seed_matrix(runs, low, SPLIT, SINGLE)
        rec["split_over_one_network"] = (st.pooled_seeds(logr, logr_sum, pairs, seed=BAND_BOOT_SEED["sigma1 < 0.8"])
                                         if low and names == low else None)
        out[g] = rec
        lines.append(f"   {g} flows ({len(fl)}):")
        for key, text in (("split_over_single_x12", "split / single x1.2 (r)"),
                          ("wano_over_single_x12", "WANO as deployed / single x1.2")):
            for name, lo, hi in BANDS:
                r = rec[key][name]
                lines.append(f"      [{name}, n {len(band_flows(runs, fl, lo, hi))}] {text}: "
                             + (fmt_seeds(r) if r else "pending"))
        r = rec["split_over_one_network"]
        lines.append(f"      [sigma1 < 0.8, n {len(low)}] split chain / WANO's single network: "
                     + (fmt_seeds(r) if r else "pending"))
    d = out["DNS"]
    for field in ("velocity", "p", "th"):
        d["split_over_single_x12_" + field], fm = band_pools(runs, dns, SPLIT, SINGLE12, field=field)
        d.setdefault("per_flow_field", {})[field] = {c: math.exp(float(fm[1][i].mean())) for i, c in enumerate(fm[0])}
    d["split_over_equal"], em = band_pools(runs, dns, SPLIT, EQUAL, lr_b=1e-3)
    split_fl = [c for c in dns if runs.sigma1[c] >= 0.8]
    names, logr, logr_sum, pairs = seed_matrix(runs, split_fl, SPLIT, EQUAL, lr_b=1e-3)
    d["split_over_equal_split_flows"] = (st.pooled_seeds(logr, logr_sum, pairs, seed=7)
                                         if split_fl and names == split_fl else None)
    _, rm = band_pools(runs, dns, SPLIT, SINGLE12)
    _, dm = band_pools(runs, dns, deployed_labels(runs, dns), SINGLE12)
    d["per_flow"] = {}
    for c in dns:
        row = dict(sigma1=runs.sigma1[c])
        for key, (names, logr, _, _) in (("r", rm), ("wano_over_single_x12", dm), ("split_over_equal", em)):
            if c in names:
                v = logr[names.index(c)]
                row[key] = math.exp(float(v.mean()))
                if key == "r":
                    row["r_per_seed"] = [math.exp(float(x)) for x in v]
        for field in ("velocity", "p", "th"):
            row["r_" + field] = d["per_flow_field"][field].get(c)
        d["per_flow"][c] = row
    lines.append("   DNS flows, per field group (r by band): " + "; ".join(
        f"{f} " + " ".join(f"{d['split_over_single_x12_' + f][b]['ratio']:.3f}" if d["split_over_single_x12_" + f][b]
                           else "pending" for b, _, _ in BANDS) for f in ("velocity", "p", "th")))
    lines.append("   DNS flows, split chain (picked rate) / equal windows (1e-3) by band: "
                 + " ".join(f"{d['split_over_equal'][b]['ratio']:.3f}" if d["split_over_equal"][b] else "pending"
                            for b, _, _ in BANDS))
    r = d["split_over_equal_split_flows"]
    lines.append(f"   DNS flows that WANO splits (sigma1 >= 0.8, {len(split_fl)}): split chain / equal windows "
                 + (fmt_seeds(r) if r else "pending"))
    return out, lines


def dns_seeds(runs, fl):
    """The DNS flows at the three seeds, rates frozen at the seed-0 picks: per flow the seed-mean ratio (the geometric
    mean of the per-seed ratios) and the per-seed ratios of the split chain against the single network at equal GPU
    time and against equal windows (1e-3); pooled over the flows (pooled_seeds, two-level bootstrap) once every flow
    has all three seeds."""
    out = {}
    lines = ["   three seeds (" + ", ".join(map(str, SEEDS)) + "), rates frozen at the seed-0 picks; seed mean "
             "[per seed]:"]
    for key, label, lr_b, text in (("split_over_single_x12", SINGLE12, None, "split / single x1.2"),
                                   ("split_over_equal", EQUAL, 1e-3, "split (picked rate) / equal (1e-3)")):
        names, logr, logr_sum, pairs = seed_matrix(runs, fl, SPLIT, label, lr_b)
        res = dict(flows={}, pending=[c for c in fl if c not in names])
        for i, c in enumerate(names):
            res["flows"][c] = dict(ratio=math.exp(float(logr[i].mean())), per_seed=[math.exp(x) for x in logr[i]])
        parts = []
        for c in fl:
            r = res["flows"].get(c)
            parts.append(f"{short(c)} " + (f"{r['ratio']:.3f} [" + " ".join(f"{x:.3f}" for x in r["per_seed"]) + "]"
                                           if r else "pending"))
        lines.append(f"      {text}: " + ", ".join(parts))
        if res["pending"]:
            res["pooled"] = None
            lines.append(f"      pooled over {len(fl)}: pending (seeds missing in "
                         + " ".join(short(c) for c in res["pending"]) + ")")
        else:
            res["pooled"] = st.pooled_seeds(logr, logr_sum, pairs, seed=7)
            lines.append(f"      pooled over {len(fl)}: {fmt_seeds(res['pooled'])}")
        out[key] = res
    return out, lines


# ----------------------------- the time cap of single networks -----------------------------
def time_capped(flows):
    """flow -> (capped, uncapped) time bandwidth of its single network over [0, T], for the flows where the cap binds
    (1.5 kappa_t_hat > 48, kappa_t_hat from data/scales)."""
    out = {}
    for c in flows:
        p = SCALES_DIR / f"{c}.json"
        if p.exists():
            k = json.loads(p.read_text())["kappa_t_hat"]
            capped, free = time_bandwidth(k), time_bandwidth(k, time_cap=False)
            if free > capped:
                out[c] = (capped, free)
    return out


def _by_train_error(rec):
    return (not math.isfinite(rec["train_error"]), rec["train_error"])


def better_of(runs, c, label, label_nc, lr=None, tab=None):
    """The capped single network (``label`` at its seed-0 pick, or at ``lr``) and the uncapped one (``label_nc`` at its
    own pick among its rates, or at ``lr``), and the better of the two by the error at the 4 training Re, the criterion
    of the picks (a tie keeps the capped network). The uncapped pick counts once its learning-rate bracket is closed
    (Runs.bracket; ``tab``: the run table's picks, (flow, label) -> lr): choice None while either run is missing or the
    bracket is open."""
    lc = lr if lr is not None else runs.pick(c, label)
    ln, missing = (lr, []) if lr is not None else runs.bracket(c, label_nc, (tab or {}).get((c, label_nc)))
    rc = runs.at(c, label, 0, lc) if lc is not None else None
    rn = runs.at(c, label_nc, 0, ln) if ln is not None else None
    choice = None
    if rc is not None and rn is not None and not missing:
        choice = "uncapped" if _by_train_error(rn) < _by_train_error(rc) else "capped"
    return dict(capped=(lc, rc), uncapped=(ln, rn), missing=missing, choice=choice)


def single_errors(runs, flows, label, label_nc, capped, better, lr=None, tab=None):
    """flow -> test errors of the single network ``label`` at seed 0 (at its pick, or at ``lr``): the capped network
    (better=False, as in the paper) or, in the flows of ``capped``, the better of the capped and the uncapped network
    (better=True); and the flows of ``capped`` where the better of the two is still open (no uncapped run, or an open
    learning-rate bracket of the uncapped pick)."""
    out, pending = {}, []
    for c in flows:
        if better and c in capped:
            b = better_of(runs, c, label, label_nc, lr, tab)
            if b["choice"] is None:
                if b["capped"][1] is not None:
                    pending.append(c)
                continue
            out[c] = b[b["choice"]][1]["errors"]
        else:
            r = runs.at(c, label, 0, lr if lr is not None else runs.pick(c, label))
            if r is not None:
                out[c] = r["errors"]
    return out, pending


def compare_bands(runs, em, eb, pending):
    """compare() of em against eb over the benchmark flows of each sigma1 band; a band that holds a flow of ``pending``
    is None (pending), and the Holm adjustment over the three bands needs all three."""
    res, n = {}, {}
    for name, lo, hi in BANDS:
        fl = band_flows(runs, FLOWS, lo, hi)
        n[name] = len(fl)
        res[name] = None if set(fl) & set(pending) else st.compare(em, eb, fl)
    if all(res[b] for b in HOLM_BANDS):
        add_holm(res)
    return res, n


def section_time_cap(runs, table=()):
    """The single network with and without the cap of its time bandwidth, seed 0: per flow where the cap binds
    the two bandwidths, the picks (an uncapped pick counts once its learning-rate bracket is closed, Runs.bracket with
    the picks of the run table ``table``), the test-error ratio uncapped / capped and the better of the two by the
    training-Re error; the paper's comparisons with the capped baseline and with the better-of baseline by sigma1
    band (WANO as deployed trains the capped single network where sigma1 < 0.8; WANO with the better-of single
    network is listed as well); the DNS flow where the cap binds (single network at equal GPU time only)."""
    capped = time_capped(FLOWS + DNS_FLOWS)
    tab = {(c, lab): lr for c, lab, lr in table_picks(table)}
    bench = [c for c in FLOWS if c in capped and c in runs.sigma1]
    dns = [c for c in DNS_FLOWS if c in capped and c in runs.sigma1]
    out = dict(flows={})
    lines = ["7. Time bandwidth of single networks over [0, T], seed 0: clip(1.5 kappa_t_hat, 1, 48) as in the "
             "paper (capped) or max(1, 1.5 kappa_t_hat) (uncapped);",
             f"   the cap binds in {len(bench)} benchmark flows (" + " ".join(short(c) for c in bench) + ")"
             + (" and " + " ".join(short(c) for c in dns) if dns else "") + ". The uncapped rate is picked among the "
             "uncapped runs by the error at the 4 training Re;",
             "   it counts once its bracket is closed (a run within a factor 2 on each side, or the end of the grid, "
             "or the run table's pick), else 'open bracket';",
             "   'better of' is the capped or the uncapped network at its pick, whichever has the lower training-Re "
             "error (elsewhere the two networks are the same)"]
    configs = (("single", SINGLE, SINGLE_NC, None, "single     "),
               ("single_x1.2", SINGLE12, SINGLE12_NC, None, "single x1.2"),
               ("single_lr1e-3", SINGLE, SINGLE_NC, 1e-3, "single 1e-3"))
    for c in bench + dns:
        cap_t, free_t = capped[c]
        rec = dict(sigma1=runs.sigma1[c], sigma_t_capped=cap_t, sigma_t_uncapped=free_t)
        lines.append(f"   {short(c):8s} sigma1 {runs.sigma1[c]:.3f}  sigma_t {cap_t:g} capped, {free_t:.1f} uncapped")
        for key, lab, lab_nc, lr, name in configs:
            if c in DNS_FLOWS and lab != SINGLE12:
                continue
            b = better_of(runs, c, lab, lab_nc, lr, tab)
            (lc, rc), (ln, rn), missing = b["capped"], b["uncapped"], b["missing"]
            rates = sorted(runs.by.get((c, lab_nc, 0)) or {})
            f = st.flow_log_ratio(rn["errors"], rc["errors"]) if rc and rn and not missing else None
            rec[key] = dict(lr_capped=lc, lr_uncapped=ln, uncapped_rates=rates,
                            bracket=None if lr is not None or rn is None else ("open" if missing else "closed"),
                            bracket_missing=missing,
                            train_error_capped=rc["train_error"] if rc else None,
                            train_error_uncapped=rn["train_error"] if rn else None,
                            uncapped_over_capped=math.exp(f["log"]) if f else None, better=b["choice"])
            if rc is None:
                text = "no capped run"
            elif rn is None:
                text = (f"pick {lr_tag(lc)} capped; uncapped pending" if lr is None else "uncapped pending")
            else:
                text = ((f"pick {lr_tag(lc)} capped, {lr_tag(ln)} uncapped (of " + " ".join(map(lr_tag, rates)) + ")")
                        if lr is None else "")
                if missing:
                    text += ": open bracket (" + " ".join(map(lr_tag, missing)) + " not run); better of pending"
                else:
                    text += ("; " if lr is None else "") + \
                        (f"test error uncapped / capped {rec[key]['uncapped_over_capped']:.3f}; " if f else "") + \
                        f"training-Re error capped {rc['train_error']:.4g} | uncapped {rn['train_error']:.4g}: " \
                        f"better of = {b['choice']}"
            lines.append(f"      {name}  {text}")
        out["flows"][c] = rec

    es = runs.errors(FLOWS, SPLIT)
    low = band_flows(runs, FLOWS, 0.0, 0.8)
    one_c, _ = single_errors(runs, low, SINGLE, SINGLE_NC, capped, False)
    one_b, pend_one = single_errors(runs, low, SINGLE, SINGLE_NC, capped, True, None, tab)
    wano_c = {c: (one_c if c in low else es)[c] for c in FLOWS if c in (one_c if c in low else es)}
    wano_b = {c: (one_b if c in low else es)[c] for c in FLOWS if c in (one_b if c in low else es)}
    es1, eu1 = runs.errors(FLOWS, SPLIT, 0, 1e-3), runs.errors(FLOWS, EQUAL, 0, 1e-3)
    # (key, text, method's errors against the capped | the better-of baseline (None: no capped row), baseline label,
    # its uncapped label, fixed rate, flows where the method itself is still open)
    comparisons = (
        ("split_over_single_x12", "(i) split chain / single x1.2 (equal GPU time), picked rates", es, es, SINGLE12,
         SINGLE12_NC, None, []),
        ("split_over_single", "(ii) split chain / single (same total steps), picked rates", es, es, SINGLE, SINGLE_NC,
         None, []),
        ("wano_over_single_x12", "(ii) WANO as deployed (sigma1 < 0.8: WANO's single network, the capped same-steps "
         "single network, as train.py --method wano trains it) / single x1.2", wano_c, wano_c, SINGLE12, SINGLE12_NC,
         None, []),
        ("wano_over_single", "(ii) WANO as deployed / single (same total steps)", wano_c, wano_c, SINGLE, SINGLE_NC,
         None, []),
        ("wano_better_one_over_single_x12", "(ii) WANO with the better-of single network (sigma1 < 0.8: the better of "
         "the capped and the uncapped same-steps single network) / single x1.2", None, wano_b, SINGLE12, SINGLE12_NC,
         None, pend_one),
        ("wano_better_one_over_single", "(ii) WANO with the better-of single network / single (same total steps)", None,
         wano_b, SINGLE, SINGLE_NC, None, pend_one),
        ("table1_equal_over_single", "(ii) Table 1, lr 1e-3: equal windows / single", eu1, eu1, SINGLE, SINGLE_NC,
         1e-3, []),
        ("table1_split_over_single", "(ii) Table 1, lr 1e-3: split chain / single", es1, es1, SINGLE, SINGLE_NC, 1e-3,
         []),
    )
    for key, text, em_c, em_b, lab, lab_nc, lr, pend_m in comparisons:
        eb_c, _ = single_errors(runs, FLOWS, lab, lab_nc, capped, False, lr)
        eb_b, pend = single_errors(runs, FLOWS, lab, lab_nc, capped, True, lr, tab)
        pend = sorted(set(pend) | set(pend_m), key=FLOWS.index)
        r_c, n = compare_bands(runs, em_c, eb_c, []) if em_c is not None else (None, None)
        r_b, n = compare_bands(runs, em_b, eb_b, pend)
        out[key] = dict(capped=r_c, better_of=r_b, pending=pend)
        lines.append(f"   {text}")
        for name, lo, hi in BANDS:
            missing = " ".join(short(c) for c in pend if c in band_flows(runs, FLOWS, lo, hi))
            if r_c is not None:
                lines.append(f"      [{name}, n {n[name]}] capped    {fmt(r_c[name])}")
            lines.append(f"      [{name}, n {n[name]}] better of "
                         + (f"pending (uncapped run missing or bracket open in {missing})" if missing
                            else fmt(r_b[name])))
    fl = [c for c in DNS_FLOWS if c in runs.sigma1]
    if dns:
        es_d = runs.errors(fl, SPLIT)
        ec_d, _ = single_errors(runs, fl, SINGLE12, SINGLE12_NC, capped, False)
        eb_d, pend_d = single_errors(runs, fl, SINGLE12, SINGLE12_NC, capped, True, None, tab)
        res = dict(pending=pend_d)
        lines.append("   DNS flows: split chain / single x1.2, picked rates")
        for c in dns:
            rc, rb = st.compare(es_d, ec_d, [c]), (st.compare(es_d, eb_d, [c]) if c not in pend_d else None)
            res[c] = dict(capped=rc, better_of=rb)
            lines.append(f"      {short(c):8s} capped {rc['ratio'] if rc else float('nan'):.3f}, better of "
                         + (f"{rb['ratio']:.3f}" if rb else "pending"))
        res["pooled"] = dict(capped=st.compare(es_d, ec_d, fl),
                             better_of=None if pend_d else st.compare(es_d, eb_d, fl))
        lines.append(f"      pooled over {len(fl)}: capped    {fmt(res['pooled']['capped'])}")
        lines.append(f"      pooled over {len(fl)}: better of " + (fmt(res["pooled"]["better_of"])
                                                                   if res["pooled"]["better_of"] else "pending"))
        out["dns"] = res
    return out, lines


# ----------------------------- equal windows at WANO's learning rate -----------------------------
def section_matched_rate(runs):
    """I5 and I6, where WANO's split chain picks a rate other than 1e-3: equal windows at that rate against the split
    chain, per seed, with equal windows at 1e-3 (Table 1 and the three seeds) for comparison, and the networks that
    diverged in each run (recorded in the run files; the error table omits it)."""
    out = {}
    names = " and ".join(short(c) for c in MATCHED_FLOWS)
    lines = [f"8. {names}: equal windows at the split chain's learning rate (its seed-0 pick) / split chain, per "
             "seed; equal windows at 1e-3 / split chain for comparison;",
             "   diverged: networks that diverged in the run (equal at the split's rate | equal at 1e-3 | split), ? "
             "where the error table is read, - where the run is missing"]
    for c in MATCHED_FLOWS:
        if c not in runs.sigma1:
            continue
        lr = runs.pick(c, SPLIT)
        rec = dict(lr=lr, seeds={})
        for s in SEEDS:
            u, w, u1 = runs.at(c, EQUAL, s, lr), runs.at(c, SPLIT, s, lr), runs.at(c, EQUAL, s, 1e-3)
            f = st.flow_log_ratio(u["errors"], w["errors"]) if u and w else None
            f1 = st.flow_log_ratio(u1["errors"], w["errors"]) if u1 and w else None
            rec["seeds"][s] = dict(equal_over_split=math.exp(f["log"]) if f else None,
                                   equal_1e3_over_split=math.exp(f1["log"]) if f1 else None,
                                   bad_pairs=(f["bad"] if f else None),
                                   diverged=dict(equal=u["diverged"] if u else None,
                                                 equal_1e3=u1["diverged"] if u1 else None,
                                                 split=w["diverged"] if w else None))
        for k in ("equal_over_split", "equal_1e3_over_split"):
            v = [rec["seeds"][s][k] for s in SEEDS]
            rec[k + "_seed_mean"] = math.exp(float(np.mean(np.log(v)))) if all(v) else None

        def dv(r, s):
            return "-" if r is None else ("?" if r["diverged"] is None else str(r["diverged"]))
        lines.append(f"   {short(c):4s} split chain's rate {lr_tag(lr)}")
        for s in SEEDS:
            q = rec["seeds"][s]
            u, w, u1 = runs.at(c, EQUAL, s, lr), runs.at(c, SPLIT, s, lr), runs.at(c, EQUAL, s, 1e-3)
            lines.append(f"      seed {s:7d}: equal {lr_tag(lr)} / split "
                         + (f"{q['equal_over_split']:.3f}" if q["equal_over_split"] else "pending")
                         + (f" ({q['bad_pairs']} non-finite pairs left out)" if q["bad_pairs"] else "")
                         + "; equal 1e-3 / split "
                         + (f"{q['equal_1e3_over_split']:.3f}" if q["equal_1e3_over_split"] else "-")
                         + f"; diverged {dv(u, s)} | {dv(u1, s)} | {dv(w, s)}")
        lines.append("      seed mean: equal " + lr_tag(lr) + " / split "
                     + (f"{rec['equal_over_split_seed_mean']:.3f}" if rec["equal_over_split_seed_mean"] else "pending")
                     + "; equal 1e-3 / split "
                     + (f"{rec['equal_1e3_over_split_seed_mean']:.3f}" if rec["equal_1e3_over_split_seed_mean"]
                        else "-"))
        out[c] = rec
    if not out:
        lines.append(f"   (no runs of {names.replace(' and ', ' or ')})")
    return out, lines


# ----------------------------- the fixed training budget -----------------------------
def section_budget(runs):
    """The split chain and the single network at a common BUDGET = 30,000 total steps, seed 0, lr 1e-3 (budget_labels:
    the split chain keeps the plan's N and cuts with round(BUDGET / N) steps per window; at N = 10 the paper's runs
    serve): per flow r = split / single, the Spearman rho of sigma1 and log r over the flows with both runs and its
    exact two-sided permutation P, and the pooled ratios by sigma1 band with the Holm adjustment. Pending while a flow
    lacks either run."""
    out = dict(flows={})
    lines = [f"9. Fixed budget: split chain and single network at {BUDGET:,} total steps, seed 0, lr 1e-3 (the split "
             "chain with the plan's N and cuts, round(30,000 / N) steps per window)"]
    em, eb, missing = {}, {}, []
    for c in FLOWS:
        if c not in runs.sigma1:
            continue
        chain, single, n, ws = budget_labels(runs.sigma1[c])
        a, b = runs.at(c, chain, 0, 1e-3), runs.at(c, single, 0, 1e-3)
        out["flows"][c] = dict(N=n, window_steps=ws, chain=chain, single=single, present=bool(a and b))
        if a and b:
            em[c], eb[c] = a["errors"], b["errors"]
        else:
            missing.append(short(c))
    if missing or not em:
        out["pending"] = missing
        lines.append("   pending (runs missing in " + (" ".join(missing) if missing else "every flow") + ")")
        return out, lines
    fl = [c for c in FLOWS if c in em]
    for c in fl:
        out["flows"][c]["ratio"] = math.exp(st.flow_log_ratio(em[c], eb[c])["log"])
    s1 = np.array([runs.sigma1[c] for c in fl])
    lr = np.log([out["flows"][c]["ratio"] for c in fl])
    sp = st.spearman_p(s1, lr)
    out["rho"], out["rho_p_two"], out["rho_p_method"], out["n"] = sp["rho"], sp["p_two"], sp["method"], len(fl)
    out["bands"] = {name: st.compare(em, eb, band_flows(runs, fl, lo, hi)) for name, lo, hi in BANDS}
    add_holm(out["bands"])
    lines.append(f"   {len(fl)} flows: Spearman rho of sigma1 and log r {sp['rho']:.4f}, two-sided permutation P "
                 f"{sp['p_two']:.2e} ({sp['method']})")
    for name, _, _ in BANDS:
        lines.append(f"   [{name}] split / single {fmt(out['bands'][name])}")
    lines.append("   per flow r: " + " ".join(f"{short(c)} {out['flows'][c]['ratio']:.3f}"
                                             for c in sorted(fl, key=runs.sigma1.get)))
    return out, lines


def clean(o):
    """A JSON-safe copy: non-finite floats become null, numpy scalars plain numbers."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, help="folder of run files (default: the error table of the paper's runs)")
    ap.add_argument("--errors", type=Path, default=REPO / "data" / "paper_errors.csv",
                    help="error table read when --results is not given")
    ap.add_argument("--export-errors", type=Path, metavar="CSV", help="write the error table of the runs read")
    ap.add_argument("--table", type=Path, default=REPO / "scripts" / "paper_runs.csv",
                    help="the run list whose 'pick' column the learning-rate picks are checked against")
    ap.add_argument("--out", type=Path, help="JSON output (default: <results or ./results>/paper_numbers.json)")
    ap.add_argument("--table1-csv", type=Path, metavar="CSV",
                    help="also write Table 1 over the three seeds as its source-data table (per-flow ratios at each "
                         "seed and over the seeds, pooled values by band)")
    a = ap.parse_args(argv)
    source = a.results if a.results is not None else a.errors
    files = list(read_runs(a.results) if a.results is not None else read_error_table(a.errors))
    runs = Runs(files)
    if not runs.n:
        raise SystemExit(f"no runs with an evaluation and the paper's settings in {source}")
    if a.export_errors:                  # the runs of the analysis, each under its label (table_label)
        write_error_table((dict(j, meta=dict(j["meta"], label=table_label(j["meta"]))) for j in files
                           if table_label(j["meta"]) is not None), a.export_errors)
    table = list(csv.DictReader(a.table.open()))
    rel = os.path.relpath(source)
    shown = source if rel.startswith("..") else rel
    text = [f"WANO: {runs.n} runs from {shown} ({len([c for c in FLOWS if c in runs.sigma1])} of {len(FLOWS)} "
            f"benchmark flows, {len([c for c in DNS_FLOWS if c in runs.sigma1])} of {len(DNS_FLOWS)} DNS flows)"
            + (f"; {runs.skipped} run{'s' * (runs.skipped > 1)} with other settings left out" if runs.skipped else "")]
    numbers = {}
    for key, fn in (("picks", lambda: section_picks(runs, table)), ("table1", lambda: section_table1(runs)),
                    ("table1_three_seeds", lambda: section_table1_seeds(runs)),
                    ("equal_gpu_time", lambda: section_equal_gpu(runs)),
                    ("one_network_rule", lambda: section_rule(runs)),
                    ("one_network_rule_three_seeds", lambda: section_rule_seeds(runs)),
                    ("three_seeds", lambda: section_seeds(runs)), ("dns", lambda: section_dns(runs)),
                    ("time_cap", lambda: section_time_cap(runs, table)),
                    ("matched_rate", lambda: section_matched_rate(runs)),
                    ("fixed_budget", lambda: section_budget(runs))):
        numbers[key], lines = fn()
        text += [""] + lines
    print("\n".join(text))
    out = a.out or (a.results if a.results is not None else REPO / "results") / "paper_numbers.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(numbers), indent=1))
    print(f"\nwrote {out}")
    if a.table1_csv:
        write_table1(runs, numbers["table1_three_seeds"], a.table1_csv)
        print(f"wrote {a.table1_csv}")


if __name__ == "__main__":
    main()
