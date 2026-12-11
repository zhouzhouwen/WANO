"""Statistics of the paper, on run files (numpy and scipy only, so figure scripts can import it without torch).

Errors: per run, the test errors are mean_rel at the 5 test Re (3 interpolation, 2 extrapolation) x the field groups
velocity, p, th (10 pairs where p = 0). A ratio of two methods on one flow is the geometric mean of their error ratios
over these pairs; pooled ratios over flows are pair-weighted geometric means.

Seed-0 comparisons (``compare``, or ``compare_ratios`` from per-flow ratios): pooled ratio with a case-bootstrap 95%
interval (10^5 resamples of the flows, default_rng(0), in the order given; the count-coefficient comparisons use
compare_ratios with 10^4 resamples and default_rng(7)), median flow ratio, wins / ties / losses per flow with a +-2%
tie band (win below 0.98, loss above 1.02), the two-sided sign test and the two-sided Wilcoxon signed-rank test on the
flow log ratios.

Three-seed comparisons (``pooled_seeds``, ``sigma1_relation``): each flow's ratio is the mean log ratio over the seeds;
the interval comes from a two-level bootstrap (flows, then seeds within each drawn flow; 10^4 draws) for every set of
at least 2 flows, and the tie band is symmetric in the log ratio (|ln r| < ln 1.02). The relation to sigma1 is a
Spearman correlation with its exact permutation P (also per seed), the AUC of sigma1 between wins and losses, the
leave-one-out accuracy of a sigma1 threshold with its exact permutation P and the sigma1 at which a Firth-penalised
logistic fit of a win on ln sigma1 crosses 1/2; the intervals of rho and of the crossing come from the same two-level
bootstrap draws.
``spearman_exact_p`` gives the exact two-sided permutation P of a Spearman correlation, the P that the paper prints
for rho (``spearman_p`` falls back on random permutations for ties or a tail out of reach); ``spearman_mc_p`` the P
from random pairings of the paper's three Fig. 6d correlations, ``within_family_exact_p`` the exact P of the
within-family rho and ``loo_exact_p`` that of the leave-one-out sign test.

Holm-adjusted P values (``holm``) adjust over the three sigma1 bands of one comparison.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as ss

TIE = 0.02
FIELDS = ("velocity", "p", "th")
NAN = float("nan")


# ----------------------------- errors of one run -----------------------------
def errors(ev: dict) -> dict:
    """{(Re index, field, split): mean_rel} over the test Re of an evaluation (wano.evaluate.evaluate_run)."""
    out = {}
    for i, r in ev["per_re"].items():
        if r["split"] == "train":
            continue
        for f in FIELDS:
            m = r["metrics"].get(f)
            if m:
                out[(i, f, r["split"])] = m["mean_rel"]
    return out


def train_error(ev: dict) -> float:
    """Geometric-mean error at the 4 training Re, by which the learning rate is picked."""
    v = [math.log(m["mean_rel"]) for r in ev["per_re"].values() if r["split"] == "train" for f in FIELDS
         if (m := r["metrics"].get(f)) and m["mean_rel"] > 0 and math.isfinite(m["mean_rel"])]
    return math.exp(np.mean(v)) if v else NAN


def _pair_logs(em: dict, eb: dict, split=None, field=None) -> tuple[np.ndarray, int]:
    """log(e_m / e_b) over the test-Re x field pairs of em found in eb (optionally one split or one field), and the
    number of pairs skipped because the error on either side is non-finite or not positive."""
    v, bad = [], 0
    for k in em:
        if k in eb and (split is None or k[2] == split) and (field is None or k[1] == field):
            e, b = em[k], eb[k]
            if math.isfinite(e) and math.isfinite(b) and e > 0 and b > 0:
                v.append(math.log(e / b))
            else:
                bad += 1
    return np.asarray(v), bad


def flow_log_ratio(em: dict, eb: dict, split=None, field=None) -> dict | None:
    """Mean, sum and number of the pair log ratios of one flow (None without a valid pair); ``bad`` counts the
    skipped pairs."""
    a, bad = _pair_logs(em, eb, split, field)
    if not a.size:
        return None
    return dict(log=float(a.mean()), sum=float(a.sum()), n=int(a.size), bad=bad)


# ----------------------------- seed-0 comparisons -----------------------------
def compare(em: dict, eb: dict, flows, split=None, field=None, n_boot: int = 100_000) -> dict | None:
    """Method m against baseline b over ``flows`` (em, eb: flow -> errors()); a flow missing on either side is skipped
    and listed. The bootstrap resamples the flows in the order of ``flows``."""
    logs, missing, bad = {}, [], 0
    for c in flows:
        if c not in em or c not in eb:
            missing.append(c); continue
        a, n_bad = _pair_logs(em[c], eb[c], split, field)
        bad += n_bad
        if a.size:
            logs[c] = a
    if not logs:
        return None
    case_g = {c: float(np.exp(v.mean())) for c, v in logs.items()}
    sums = np.array([v.sum() for v in logs.values()]); cnts = np.array([v.size for v in logs.values()])
    return dict(_pooled(case_g, sums, cnts, n_boot), missing=missing, bad_pairs=bad)


def compare_ratios(r: dict, n: dict, flows, n_boot: int = 100_000, seed: int = 0) -> dict | None:
    """compare() from per-flow ratios: r (flow -> ratio of the two methods) and n (flow -> its number of test pairs);
    a flow without a finite positive ratio is skipped and listed. The bootstrap (n_boot draws, default_rng(seed))
    resamples the flows in the order of ``flows``."""
    case_g, missing = {}, []
    for c in flows:
        v = r.get(c)
        if v is None or not (math.isfinite(v) and v > 0):
            missing.append(c)
        else:
            case_g[c] = float(v)
    if not case_g:
        return None
    cnts = np.array([float(n[c]) for c in case_g])
    sums = cnts * np.log(list(case_g.values()))
    return dict(_pooled(case_g, sums, cnts, n_boot, seed), missing=missing)


def _pooled(case_g: dict, sums, cnts, n_boot: int, seed: int = 0) -> dict:
    """Pair-weighted pooled ratio exp(sum sums / sum cnts), its case-bootstrap 95% interval (default_rng(seed), the
    flows in the order of case_g), median flow ratio, wins / ties / losses at +-2 %, sign and Wilcoxon tests."""
    W = sum(g < 1 - TIE for g in case_g.values()); L = sum(g > 1 + TIE for g in case_g.values())
    idx = np.random.default_rng(seed).integers(0, len(case_g), size=(n_boot, len(case_g)))
    ci = np.percentile(np.exp(sums[idx].sum(1) / cnts[idx].sum(1)), [2.5, 97.5])
    lg = np.log(list(case_g.values()))
    try:
        wp = float(ss.wilcoxon(lg).pvalue) if len(lg) > 1 and np.any(lg != 0) else NAN
    except ValueError:
        wp = NAN
    return dict(n=len(case_g), ratio=float(np.exp(sums.sum() / cnts.sum())), ci=[float(ci[0]), float(ci[1])],
                median=float(np.median(list(case_g.values()))), wtl=[int(W), len(case_g) - W - L, int(L)],
                sign_p=float(ss.binomtest(W, W + L, 0.5).pvalue) if W + L else NAN, wilcoxon_p=wp, per_flow=case_g)


# ----------------------------- three-seed comparisons -----------------------------
def outcome(logr, band_log=math.log(1 + TIE)):
    """+1 win (ln r < -ln 1.02), -1 loss (ln r > ln 1.02), 0 tie, for log ratios ln r."""
    return np.where(logr < -band_log, 1, np.where(logr > band_log, -1, 0))


def wtl(logr) -> list:
    o = outcome(np.asarray(logr))
    return [int((o == 1).sum()), int((o == 0).sum()), int((o == -1).sum())]


def wilcoxon_p(v):
    """Two-sided signed-rank p on the flow log ratios (scipy defaults)."""
    v = np.asarray(v, float)
    if v.size < 2 or not np.any(v != 0):
        return None
    try:
        return float(ss.wilcoxon(v).pvalue)
    except ValueError:
        return None


def avg_ranks(A):
    """Average ranks along the last axis (ties share their mean rank, as scipy.stats.rankdata)."""
    less = (A[..., None, :] < A[..., :, None]).sum(-1)
    leq = (A[..., None, :] <= A[..., :, None]).sum(-1)
    return (less + leq + 1) / 2.0


def spearman_rows(X, Y, chunk=2000):
    """Row-wise Spearman correlation of X and Y [draws, n]."""
    out = np.full(X.shape[0], NAN)
    for k in range(0, X.shape[0], chunk):
        rx, ry = avg_ranks(X[k:k + chunk]), avg_ranks(Y[k:k + chunk])
        rx -= rx.mean(1, keepdims=True); ry -= ry.mean(1, keepdims=True)
        den = np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1)); ok = den > 0
        out[k:k + chunk][ok] = (rx * ry).sum(1)[ok] / den[ok]
    return out


def bootstrap(logr, w, n_boot, seed, s1v=None):
    """Two-level bootstrap of a [flows, seeds] matrix of log ratios: draw the flows with replacement, then within each
    drawn flow its seeds with replacement; a drawn flow's value is the mean of its drawn seeds. Returns the pooled
    ratio of every draw (pair-weighted by w) and, with s1v, the Spearman correlation of sigma1 and the drawn values and
    the logistic crossing of the drawn wins and losses (ties excluded)."""
    n, S = logr.shape
    rng = np.random.default_rng(seed)
    I = rng.integers(0, n, (n_boot, n))
    J = rng.integers(0, S, (n_boot, n, S))
    M = logr[I[..., None], J].mean(-1)
    Wt = w[I]
    out = dict(pooled=np.exp((Wt * M).sum(1) / Wt.sum(1)))
    if s1v is not None:
        out["rho"] = spearman_rows(s1v[I], M)
        out["crossing"] = crossing_rows(np.log(s1v[I]), outcome(M))
    return out


def percentile_ci(v) -> list:
    """95% percentile interval over the finite draws."""
    f = v[np.isfinite(v)]
    return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))] if f.size else [None, None]


def holm(p) -> list:
    """Holm step-down adjusted P values of one family (None or NaN entries are left out of it and stay None)."""
    idx = sorted((i for i, v in enumerate(p) if v is not None and math.isfinite(v)), key=lambda i: p[i])
    out, run = [None] * len(p), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - k) * p[i]))
        out[i] = run
    return out


def pooled_seeds(logr, logr_sum, pairs, n_boot: int = 10_000, seed: int = 7) -> dict:
    """Pooled seed-mean ratio of [flows, seeds] matrices of flow log ratios (logr: their mean over the pairs, logr_sum:
    their sum, pairs: the number of pairs behind each): the pair-weighted pooled ratio, its two-level bootstrap
    interval ``ci`` (from 2 flows on; [None, None] for one flow), the median flow ratio, the per-seed pooled ratios,
    wins / ties / losses of the seed means and of each seed, and the Wilcoxon and sign tests on the seed-mean log
    ratios."""
    n = logr.shape[0]
    if n == 0:
        return dict(n=0)
    w = pairs.mean(1); lbar = logr.mean(1)
    W, T, L = wtl(lbar)
    res = dict(n=n, ratio=math.exp(float((w * lbar).sum() / w.sum())), median=float(np.median(np.exp(lbar))),
               per_seed=[math.exp(float(logr_sum[:, i].sum() / pairs[:, i].sum())) for i in range(logr.shape[1])],
               wtl=[W, T, L], wtl_per_seed=[wtl(logr[:, i]) for i in range(logr.shape[1])],
               wilcoxon_p=wilcoxon_p(lbar), sign_p=float(ss.binomtest(W, W + L, 0.5).pvalue) if W + L else None,
               ci=[None, None])
    if n >= 2:
        res["ci"] = percentile_ci(bootstrap(logr, w, n_boot, seed)["pooled"])
    return res


def perm_spearman(x, y, nperm: int = 1_000_000, seed: int = 1, chunk: int = 50_000) -> dict:
    """Spearman rho and its Monte-Carlo permutation p (one-sided 'less' and two-sided), (hits + 1) / (nperm + 1)."""
    rx = ss.rankdata(x); ry = ss.rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = math.sqrt(float(rx @ rx) * float(ry @ ry)); obs = float(rx @ ry / den)
    rng = np.random.default_rng(seed); le = ab = done = 0
    base = np.tile(rx, (chunk, 1))
    while done < nperm:
        m = min(chunk, nperm - done)
        P = rng.permuted(base[:m], axis=1)
        r = P @ ry / den
        le += int(np.sum(r <= obs + 1e-12)); ab += int(np.sum(np.abs(r) >= abs(obs) - 1e-12)); done += m
    return dict(rho=obs, p_less=(le + 1) / (nperm + 1), p_two=(ab + 1) / (nperm + 1))


def _min_completion(A: int, B: int) -> int:
    """Least sum of squared rank differences still to come from the state (A, B) of spearman_tail_counts: the free
    values in ascending order on the free positions in ascending order (the sorted matching is optimal for the convex
    cost (position - value)^2)."""
    bs = sorted((b for b in range(B.bit_length()) if B >> b & 1), reverse=True)          # values ascending
    c = sum((k + 1 + b) ** 2 for k, b in enumerate(bs))
    if A:
        ah = [a for a in range(A.bit_length()) if A >> a & 1]
        for a in range(ah[-1]):
            if not A >> a & 1:
                c += sum(1 for x in ah if x > a) ** 2
    return c


# tables of the vectorised least completion (_min_completion_rows), per 16-bit chunk of a state mask: the popcount;
# for B (free values at or below the position) over its set bits from the top, with r the set bits above in the chunk,
# sum (r + 1 + b) and sum (r + 1 + b)^2; for A (used values above it) over its unset bits, with u the set bits above in
# the chunk, sum u and sum u^2
_CH = 16
_CHV = np.arange(1 << _CH, dtype=np.int64)
_PC, _S1, _S2, _U1, _U2 = (np.zeros(1 << _CH, np.int64) for _ in range(5))
for _b in range(_CH - 1, -1, -1):
    _bit = (_CHV >> _b) & 1
    _S1 += _bit * (_PC + 1 + _b); _S2 += _bit * (_PC + 1 + _b) ** 2
    _U1 += (1 - _bit) * _PC; _U2 += (1 - _bit) * _PC * _PC
    _PC += _bit
del _CHV, _b, _bit


def _min_completion_rows(A, B):
    """_min_completion of arrays of states (A, B), masks below 2^32, from the chunk tables."""
    lb = np.zeros(A.shape, np.int64)
    R = np.zeros(A.shape, np.int64)
    for j in (1, 0):                               # B: the free values in ascending order on the next positions
        ch = (B >> (_CH * j)) & 0xFFFF
        X = R + _CH * j
        lb += _PC[ch] * X * X + 2 * X * _S1[ch] + _S2[ch]
        R += _PC[ch]
    C = np.zeros(A.shape, np.int64)
    for j in (1, 0):                               # A: each free value above, shifted by the used values above it
        ch = (A >> (_CH * j)) & 0xFFFF
        lb += (_CH - _PC[ch]) * C * C + 2 * C * _U1[ch] + _U2[ch]
        C += _PC[ch]
    return lb


def spearman_tail_counts(n: int, K: int, chunk: int = 1 << 23) -> np.ndarray:
    """cnt[d], d = 0 ... K: the number of the n! pairings of two rankings of n items whose sum of squared rank
    differences D equals d (float64, exact to rounding). Dynamic program over the positions 1 ... n: after position i
    the state is (A, B), A the values above i already used (bit a: value i + 1 + a) and B the values up to i still free
    (bit b: value i - b), |A| = |B|. A state keeps only the partial sums that can still end at D <= K, given the least
    completion of _min_completion. All states of a position are advanced at once (numpy): each state holds its counts
    for the partial sums from its smallest one to K minus its least completion, in one flat buffer, and the moves
    scatter-add these segments into the next states (``chunk`` elements at a time). n <= 31. At n = 29: about 3 s at
    K = 390, 50 s and 2 GB at K = 682."""
    n, K = int(n), int(K)
    out = np.zeros(max(K + 1, 0))
    if K < 0 or n == 0:
        if n == 0 and K >= 0:
            out[0] = 1.0
        return out
    if n > 31:
        raise ValueError("spearman_tail_counts: n > 31")
    A = np.zeros(1, np.int64); B = np.zeros(1, np.int64)
    lo = np.zeros(1, np.int64); hi = np.full(1, K, np.int64)     # partial sums held by each state
    off = np.zeros(1, np.int64)                                  # start of each state's counts in buf
    buf = np.zeros(K + 1); buf[0] = 1.0
    for i in range(n):                             # positions 1 ... i are filled; fill position i + 1
        A0 = A & 1
        nA0 = 1 - A0
        idx = np.arange(A.size)
        src, cost, A2s, B2s = [], [], [], []
        for b in range(i):                         # a free value i - b at or below the position: cost (b + 1)^2
            c = (b + 1) ** 2
            m = (((B >> b) & 1) == 1) & (lo + c <= K)
            if m.any():
                s = idx[m]
                src.append(s); cost.append(np.full(s.size, c, np.int64))
                A2s.append(A[s] >> 1); B2s.append(((B[s] & ~np.int64(1 << b)) << 1) | nA0[s])
        m = A0 == 0                                # the value i + 1 itself: cost 0
        if m.any():
            s = idx[m]
            src.append(s); cost.append(np.zeros(s.size, np.int64)); A2s.append(A[s] >> 1); B2s.append(B[s] << 1)
        for a in range(1, n - i):                  # a value i + 1 + a above the position: cost a^2
            c = a * a
            if c > K:
                break
            m = (((A >> a) & 1) == 0) & (lo + c <= K)
            if m.any():
                s = idx[m]
                src.append(s); cost.append(np.full(s.size, c, np.int64))
                A2s.append((A[s] >> 1) | np.int64(1 << (a - 1))); B2s.append((B[s] << 1) | nA0[s])
        src, cost = np.concatenate(src), np.concatenate(cost)
        key = np.concatenate(A2s) | (np.concatenate(B2s) << 32)
        order = np.argsort(key, kind="stable")
        src, cost, key = src[order], cost[order], key[order]
        first_of = np.concatenate([[True], key[1:] != key[:-1]])
        gid = np.cumsum(first_of) - 1
        ukey = key[first_of]
        lbu = _min_completion_rows(ukey & np.int64(0xFFFFFFFF), ukey >> 32)
        lb2 = lbu[gid]
        start = lo[src] + cost                     # the smallest partial sum the move brings to the next state
        ok = start + lb2 <= K
        src, cost, gid, lb2, start = src[ok], cost[ok], gid[ok], lb2[ok], start[ok]
        newg = np.concatenate([[True], gid[1:] != gid[:-1]])
        firsts = np.flatnonzero(newg)
        kept = gid[firsts]                         # the next states that receive a move
        did = np.cumsum(newg) - 1
        dlo = np.minimum.reduceat(start, firsts)
        dhi = K - lbu[kept]
        doff = np.concatenate([[0], np.cumsum(dhi - dlo + 1)])
        nbuf = np.zeros(int(doff[-1]))
        seg = np.minimum(hi[src], K - lb2 - cost) - lo[src] + 1     # the counts of the source that the move carries
        s_start = off[src]
        d_start = doff[did] + (start - dlo[did])
        cs = np.cumsum(seg)
        j0 = 0
        while j0 < seg.size:                       # scatter-add the segments, about ``chunk`` counts at a time
            before = int(cs[j0 - 1]) if j0 else 0
            j1 = max(int(np.searchsorted(cs, before + chunk, side="right")), j0 + 1)
            L = seg[j0:j1]
            rep = np.repeat(np.arange(j1 - j0), L)
            within = np.arange(int(cs[j1 - 1]) - before) - np.repeat(np.cumsum(L) - L, L)
            si = s_start[j0:j1][rep] + within
            di = d_start[j0:j1][rep] + within
            base, top = int(d_start[j0:j1].min()), int(di.max())
            nbuf[base:top + 1] += np.bincount(di - base, weights=buf[si], minlength=top - base + 1)
            j0 = j1
        uk = ukey[kept]
        A, B = uk & np.int64(0xFFFFFFFF), uk >> 32
        lo, hi, off, buf = dlo, dhi, doff[:-1], nbuf
    out[lo[0]:hi[0] + 1] = buf[:hi[0] - lo[0] + 1]
    return out


def spearman_exact_p(x, y) -> dict:
    """Spearman rho of x and y (no ties) with its exact two-sided permutation P. Under the null hypothesis all n!
    pairings of the ranks are equally likely. With D the sum of squared rank differences, rho = 1 - 6 D / (n (n^2 - 1)),
    and D is symmetric about n (n^2 - 1) / 6, so P = 2 N_K / n!, with N_K the number of pairings with D <= K and
    K = min(D, n (n^2 - 1) / 3 - D) (spearman_tail_counts). At n = 29 and |rho| = 0.90 this takes a few seconds."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    if y.size != n or len(set(x)) != n or len(set(y)) != n:
        raise ValueError("spearman_exact_p needs two samples of equal size without ties")
    rx, ry = ss.rankdata(x).astype(int), ss.rankdata(y).astype(int)
    D = int(((rx - ry) ** 2).sum())
    K = min(D, n * (n * n - 1) // 3 - D)
    tail = float(spearman_tail_counts(n, K).sum())
    return dict(n=n, rho=1 - 6 * D / (n * (n * n - 1)), D=D, K=K, tail_count=tail,
                p_two=min(1.0, 2 * tail / math.factorial(n)))


def auc(pos, neg) -> float:
    """Probability that a sigma1 of the first group exceeds one of the second (ties count one half)."""
    pos = np.asarray(pos, float)[:, None]; neg = np.asarray(neg, float)[None, :]
    if pos.size == 0 or neg.size == 0:
        return NAN
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def best_threshold(x, win):
    """Maximum-accuracy threshold on x (predict a win iff x >= theta), midway between neighboring sorted values (or
    -inf, inf beyond the ends); where several cuts tie, the middle one, or the lower of the two middle ones."""
    o = np.argsort(x); xs = x[o]; w = win[o].astype(int); n = x.size
    cw = np.concatenate([[0], np.cumsum(w)])
    k = np.arange(n + 1)
    acc = (k - cw + (cw[-1] - cw)) / n
    best = np.flatnonzero(acc == acc.max())
    kk = best[(len(best) - 1) // 2]
    return -np.inf if kk == 0 else (np.inf if kk == n else 0.5 * (xs[kk - 1] + xs[kk]))


def loo_accuracy(x, win) -> float:
    """Leave-one-out accuracy of the sign prediction with the threshold re-learned on the other flows."""
    n = x.size; corr = np.zeros(n, bool)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        corr[i] = (x[i] >= best_threshold(x[m], win[m])) == win[i]
    return float(corr.mean())


def loo_perm_p(x, win, obs, nperm: int = 2000, seed: int = 11) -> float:
    """Label-permutation p of the leave-one-out accuracy."""
    rng = np.random.default_rng(seed); hits = 0
    for _ in range(nperm):
        hits += loo_accuracy(x, rng.permutation(win)) >= obs - 1e-12
    return (hits + 1) / (nperm + 1)


def _logit_newton(x, y, maxit=500):
    """Firth-penalised logistic regression of y on x by Newton steps capped at 2; (coefficients, converged)."""
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(maxit):
        p = 1.0 / (1.0 + np.exp(-(X @ b))); W = p * (1 - p)
        I = (X.T * W) @ X
        try:
            Ii = np.linalg.inv(I)
        except np.linalg.LinAlgError:
            return np.array([np.nan, np.nan]), False
        h = np.einsum("ij,jk,ik->i", X, Ii, X) * W
        step = Ii @ (X.T @ (y - p + h * (0.5 - p)))
        mx = float(np.max(np.abs(step)))
        if mx > 2.0:
            step *= 2.0 / mx
        b = b + step
        if mx < 1e-10:
            return b, True
    return b, False


def _logit_halving(x, y, maxit=200, maxhalf=60):
    """The same Firth estimate by step-halving Newton steps on the penalised log-likelihood, for samples where the
    capped iteration does not converge; (coefficients, converged)."""
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)

    def pll(bb):
        eta = X @ bb
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        p = 1.0 / (1.0 + np.exp(-eta)); W = p * (1 - p)
        sign, ld = np.linalg.slogdet((X.T * W) @ X)
        if sign <= 0 or not math.isfinite(ld):
            return -math.inf
        return ll + 0.5 * ld

    def score(bb):
        p = 1.0 / (1.0 + np.exp(-(X @ bb))); W = p * (1 - p)
        I = (X.T * W) @ X
        h = np.einsum("ij,jk,ik->i", X, np.linalg.inv(I), X) * W
        return X.T @ (y - p + h * (0.5 - p)), I

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        f = pll(b)
        for _ in range(maxit):
            try:
                U, I = score(b)
                H = np.empty((2, 2))
                for k in range(2):
                    e = np.zeros(2); e[k] = 1e-6 * (1.0 + abs(b[k]))
                    H[:, k] = (score(b + e)[0] - score(b - e)[0]) / (2 * e[k])
                H = 0.5 * (H + H.T)
                step = -np.linalg.solve(H, U) if np.all(np.linalg.eigvalsh(H) < 0) else np.linalg.solve(I, U)
            except np.linalg.LinAlgError:
                return b, False
            if not np.all(np.isfinite(step)):
                return b, False
            mx = float(np.max(np.abs(step)))
            if mx < 1e-10 or float(np.max(np.abs(U))) < 1e-12:
                return b, True
            t = 1.0
            for _ in range(maxhalf):
                bn = b + t * step; fn = pll(bn)
                if fn >= f - 1e-13 * max(1.0, abs(f)):
                    break
                t *= 0.5
            else:
                return b, mx < 1e-7
            b, f = bn, fn
    return b, False


def _crossing(b, conv) -> float:
    """exp(-b0 / b1) of converged logistic coefficients with b1 > 0 and |b0 / b1| < 50, else NaN."""
    if not conv or not np.all(np.isfinite(b)) or not b[1] > 0 or not abs(b[0] / b[1]) < 50:
        return NAN
    return float(math.exp(-b[0] / b[1]))


def logistic_crossing(log_s1, win) -> float:
    """sigma1 at which the Firth-penalised logistic fit of a win on ln sigma1 gives P(win) = 1/2."""
    y = np.asarray(win, float)
    if y.min() == y.max():
        return NAN
    b, conv = _logit_newton(log_s1, y)
    if not (conv and np.all(np.isfinite(b))):
        b, conv = _logit_halving(log_s1, y)
    return _crossing(b, conv)


def crossing_rows(LX, O, maxit: int = 500) -> np.ndarray:
    """logistic_crossing of every row of LX [draws, n] (ln sigma1) against the outcomes O [draws, n] (+1 win, -1 loss,
    0 tie; ties left out): the capped Firth-Newton steps of _logit_newton on all rows at once, a left-out flow carrying
    zero weight; a row whose iteration does not converge gets _logit_halving's estimate, a row without both a win and
    a loss NaN."""
    Y, Mf = (O == 1).astype(float), (O != 0).astype(float)
    B = LX.shape[0]
    cnt, ys = Mf.sum(1), (Y * Mf).sum(1)
    b = np.zeros((B, 2)); conv = np.zeros(B, bool)
    act = (cnt > 0) & (ys > 0) & (ys < cnt)
    eligible = act.copy()
    for _ in range(maxit):
        a = np.flatnonzero(act)
        if a.size == 0:
            break
        x, y, m = LX[a], Y[a], Mf[a]
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(-(b[a, :1] + b[a, 1:] * x)))
        W = p * (1 - p) * m
        i00, i01, i11 = W.sum(1), (W * x).sum(1), (W * x * x).sum(1)
        det = i00 * i11 - i01 * i01
        good = np.isfinite(det) & (det != 0)
        det = np.where(good, det, 1.0)
        j00, j01, j11 = i11 / det, -i01 / det, i00 / det
        h = (j00[:, None] + 2 * j01[:, None] * x + j11[:, None] * x * x) * W     # leverages
        r = (y - p + h * (0.5 - p)) * m
        u0, u1 = r.sum(1), (r * x).sum(1)
        s0, s1 = j00 * u0 + j01 * u1, j01 * u0 + j11 * u1
        with np.errstate(invalid="ignore", divide="ignore"):
            mx = np.maximum(np.abs(s0), np.abs(s1))
            f = np.where(mx > 2.0, 2.0 / mx, 1.0)
        g = a[good]
        b[g, 0] += (s0 * f)[good]; b[g, 1] += (s1 * f)[good]
        done = good & (mx < 1e-10)
        conv[a[done]] = True
        act[a[done | ~good | ~np.isfinite(b[a]).all(1)]] = False
    out = np.full(B, NAN)
    for i in np.flatnonzero(eligible):
        if conv[i] and np.all(np.isfinite(b[i])):
            out[i] = _crossing(b[i], True)
        else:
            keep = Mf[i] > 0
            out[i] = _crossing(*_logit_halving(LX[i][keep], Y[i][keep]))
    return out


def sigma1_relation(logr, s1v, pairs, n_boot: int = 10_000, seed: int = 7, nperm: int = 1_000_000) -> dict:
    """How sigma1 orders the seed-mean flow log ratios (logr, pairs: as in pooled_seeds): Spearman rho with its exact
    two-sided permutation P (spearman_p) and two-level bootstrap interval, rho of each seed alone, the AUC of sigma1
    between wins and losses (ties excluded), the leave-one-out sign accuracy of a sigma1 threshold (ties excluded) with
    its exact permutation P over all arrangements of the win and loss labels (loo_exact_p), and the logistic crossing
    (ties excluded) with its interval from the same bootstrap draws. rho_p_two is exact unless the data hold ties or
    the dynamic program is out of reach (then nperm random pairings, rho_p_method says which); rho_p_less is the
    one-sided P of a negative rho, half the exact two-sided P."""
    lbar = logr.mean(1); o = outcome(lbar); x = np.log(s1v)
    sp = spearman_p(s1v, lbar, nperm=nperm)
    draws = bootstrap(logr, pairs.mean(1), n_boot, seed, s1v=s1v)
    keep = o != 0
    acc = loo_accuracy(x[keep], o[keep] == 1)
    loo = loo_exact_p(x[keep], o[keep] == 1, acc)
    xk, wk = x[keep], o[keep] == 1                # the thresholds re-learned with each flow left out, as sigma1
    th = [best_threshold(np.delete(xk, i), np.delete(wk, i)) for i in range(xk.size)]
    th = [math.exp(t) for t in th if math.isfinite(t)]
    return dict(n=int(lbar.size), wtl=wtl(lbar), rho=sp["rho"], rho_ci=percentile_ci(draws["rho"]),
                rho_p_less=sp["p_less"], rho_p_two=sp["p_two"], rho_p_method=sp["method"],
                rho_per_seed=[float(ss.spearmanr(s1v, logr[:, i]).statistic) for i in range(logr.shape[1])],
                auc=auc(s1v[o == 1], s1v[o == -1]), loo_accuracy=acc,
                loo_correct=int(round(acc * keep.sum())), loo_n=int(keep.sum()),
                loo_perm_p=loo["p"], loo_p_hits=loo["hits"], loo_p_arrangements=loo["arrangements"],
                loo_thresholds=[min(th), max(th)] if th else [None, None],
                logistic_crossing=logistic_crossing(x[keep], (o == 1).astype(float)[keep]),
                crossing_ci=percentile_ci(draws["crossing"]),
                crossing_finite_draws=float(np.isfinite(draws["crossing"]).mean()))


# ----------------------------- exact and Monte-Carlo permutation P -----------------------------
SPEARMAN_DP_MAX_K = 700          # spearman_p counts the tail exactly up to this K (n = 29: |rho| >= 0.83; 50 s at 682)


def spearman_p(x, y, nperm: int = 1_000_000, seed: int = 1) -> dict:
    """Spearman rho of x and y with its two-sided permutation P: exact (the tail of spearman_tail_counts) when neither
    sample has ties, n <= 31 and K <= SPEARMAN_DP_MAX_K, else from nperm random permutations (perm_spearman, (hits + 1) / (nperm + 1); average
    ranks for ties). p_less: the one-sided P of rho <= the observed rho."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    if len(set(x)) == n and len(set(y)) == n and 2 <= n <= 31:
        D = int(((ss.rankdata(x) - ss.rankdata(y)) ** 2).sum())
        Dm = n * (n * n - 1) // 3
        K = min(D, Dm - D)
        if K <= SPEARMAN_DP_MAX_K:
            cnt = spearman_tail_counts(n, K)
            nf = math.factorial(n)
            tail = float(cnt.sum())
            # one-sided P(D >= D_obs): the tail itself for rho < 0 (D symmetric about Dm / 2), else 1 - P(D < D_obs)
            p_less = tail / nf if 2 * D > Dm else 1 - (tail - float(cnt[K])) / nf
            return dict(rho=1 - 6 * D / (n * (n * n - 1)), p_two=min(1.0, 2 * tail / nf), p_less=p_less,
                        method="exact", D=D, K=K)
    r = perm_spearman(x, y, nperm=nperm, seed=seed)
    return dict(rho=r["rho"], p_two=r["p_two"], p_less=r["p_less"], method=f"{nperm} random permutations")


def _mc_stream(args):
    """Hits of one stream of spearman_mc_p (a top-level function, so that a process pool can run it)."""
    n, K, nperm, ss_, chunk = args
    rng = np.random.default_rng(ss_)
    Dm = n * (n * n - 1) // 3
    idx = np.arange(n, dtype=np.int32)
    base = np.tile(idx, (chunk, 1))
    hits = done = 0
    while done < nperm:
        m = min(chunk, nperm - done)
        P = rng.permuted(base[:m], axis=1)
        Dp = ((P - idx) ** 2).sum(1)
        hits += int(((Dp <= K) | (Dp >= Dm - K)).sum())
        done += m
    return hits


def spearman_mc_p(n: int, K: int, nperm: int = 10 ** 9, entropy: int = 2026120709, streams: int = 4,
                  chunk: int = 250_000, procs: int = 1) -> dict:
    """Two-sided permutation P of a Spearman correlation without ties, where the exact count is out of reach, from
    nperm random pairings of the ranks: the share of uniform random permutations pi of n ranks with D(pi) <= K or
    D(pi) >= n (n^2 - 1) / 3 - K, K = min(D, n (n^2 - 1) / 3 - D). The pairings come in ``streams`` independent
    streams of numpy's default generator (numpy.random.SeedSequence(entropy).spawn(streams)), nperm // streams each,
    drawn ``chunk`` at a time with Generator.permuted; the hits do not depend on ``procs``, the number of processes
    that run the streams. The paper's 10^9 pairings of the three correlations of Fig. 6d used streams = 4,
    chunk = 250,000 and entropy 2026120709, 2026120710 and 2026120711 (scripts/paper/spearman_p.py). Returns hits,
    P = hits / nperm and its standard error."""
    seqs = np.random.SeedSequence(entropy).spawn(streams)
    jobs = [(int(n), int(K), nperm // streams, s, chunk) for s in seqs]
    if procs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(procs, streams)) as ex:
            hits = sum(ex.map(_mc_stream, jobs))
    else:
        hits = sum(map(_mc_stream, jobs))
    total = (nperm // streams) * streams
    p = hits / total
    return dict(n=int(n), K=int(K), nperm=total, hits=int(hits), p_two=p, se=math.sqrt(p * (1 - p) / total),
                entropy=entropy, streams=streams, chunk=chunk)


def within_family_rho(x, y, groups):
    """Within-group rank correlation: the Pearson correlation over all items of the ranks of x and of y taken within
    each group and centred at the group mean (average ranks for ties)."""
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    rx, ry = np.zeros(x.size), np.zeros(y.size)
    for f in sorted(set(g.tolist())):
        m = g == f
        rx[m] = ss.rankdata(x[m]) - (m.sum() + 1) / 2
        ry[m] = ss.rankdata(y[m]) - (m.sum() + 1) / 2
    return rx, ry, float(rx @ ry / math.sqrt(float(rx @ rx) * float(ry @ ry)))


def within_family_exact_p(x, y, groups) -> dict:
    """The within-group rank correlation (within_family_rho) with its exact two-sided permutation P under random
    permutations of x within each group: S = sum rx ry is a sum of independent per-group terms, each group's null
    distribution is enumerated over all n_g! permutations (4 S_g is an integer for centred ranks without ties), and the
    distributions are convolved in exact integers. P = #{|S| >= |S_obs|} / prod(n_g!). Groups of up to 9 items."""
    rx, ry, rho = within_family_rho(x, y, groups)
    g = np.asarray(groups)
    dist, total = {0: 1}, 1
    for f in sorted(set(g.tolist())):
        m = np.flatnonzero(g == f)
        if m.size > 9:
            raise ValueError("within_family_exact_p enumerates each group: at most 9 items per group")
        xf, yf = rx[m], ry[m]
        cnt = {}
        for p in __import__("itertools").permutations(range(m.size)):
            v4 = 4 * float(xf[list(p)] @ yf)
            v = int(round(v4))
            if abs(v4 - v) > 1e-9:
                raise ValueError("within_family_exact_p needs 4 S to be an integer (no ties of more than two items)")
            cnt[v] = cnt.get(v, 0) + 1
        new = {}
        for v1, c1 in dist.items():
            for v2, c2 in cnt.items():
                new[v1 + v2] = new.get(v1 + v2, 0) + c1 * c2
        dist, total = new, total * math.factorial(m.size)
    obs = int(round(4 * float(rx @ ry)))
    hits = sum(c for v, c in dist.items() if abs(v) >= abs(obs))
    return dict(n=int(rx.size), rho=rho, S=obs / 4, hits=hits, permutations=total, p_two=hits / total,
                groups={str(f): int((g == f).sum()) for f in sorted(set(g.tolist()))})


def loo_exact_p(x, win, obs: float | None = None) -> dict:
    """Exact permutation P of the leave-one-out accuracy of loo_accuracy: the share of all arrangements of the win and
    loss labels among the points of x (C(n, losses) of them, each equally likely under random labels) whose accuracy is
    at least the observed one (obs; default: that of ``win``). The arrangements are counted, not sampled: the points
    are split into two halves, and a point's prediction depends on the other half only through the maximum of the
    accuracy walk over its cuts and the number of cuts that attain it, so the count is a convolution over these
    summaries of the two halves (meet in the middle; well below a second at n = 29). x must have no ties. Returns p,
    hits, arrangements and the distribution of the number of correct predictions over all arrangements."""
    x = np.asarray(x, float)
    win = np.asarray(win, bool)
    n = x.size
    if len(set(x.tolist())) != n:
        raise ValueError("loo_exact_p needs x without ties")
    if obs is None:
        obs = loo_accuracy(x, win)
    need = int(math.ceil(obs * n - 1e-9))            # the release counts accuracies >= obs - 1e-12
    xs = np.sort(x)
    nW = int(win.sum()); nL = n - nW
    total = math.comb(n, nL)
    dist = loo_correct_distribution(xs, nW)
    hits = int(dist[need:].sum())
    return dict(n=n, wins=nW, losses=nL, observed_correct=need, hits=hits, arrangements=total, p=hits / total,
                distribution=[int(v) for v in dist])


def _mid_win(xs):
    """Prediction (win) for the left-out sorted point p when the re-learned cut falls next to it: threshold -inf at the
    first point, +inf at the last, else the midpoint of its two neighbours (best_threshold)."""
    n = xs.size
    mw = np.zeros(n, bool)
    mw[0] = True
    for p in range(1, n - 1):
        mw[p] = xs[p] >= 0.5 * (xs[p - 1] + xs[p + 1])
    return mw


def _patterns(m, k):
    """All 0/1 rows of length m with k ones (1 = loss), as an int8 array [C(m, k), m]."""
    import itertools
    rows = np.zeros((math.comb(m, k), m), np.int8)
    for r, c in enumerate(itertools.combinations(range(m), k)):
        rows[r, list(c)] = 1
    return rows


def _decide(ML, a, last_max, MR, b, y, mw):
    """Correct leave-one-out prediction of a point with label y (1 = win): ML, a the left maximum and its number of
    maximizers (cuts at or below the point), last_max whether the cut next to it is one of them; MR, b the same for the
    cuts above it; mw its prediction when the chosen cut is next to it. The chosen cut is the lower middle maximizer."""
    M = np.maximum(ML, MR)
    a = np.where(ML == M, a, 0)
    b = np.where(MR == M, b, 0)
    chosen = (a + b - 1) // 2
    at = (chosen == a - 1) & last_max & (a > 0)
    pred = np.where(chosen < a, np.where(at, mw, True), False)
    return pred == (y == 1)


def loo_correct_distribution(xs, nW: int) -> np.ndarray:
    """dist[c]: the number of arrangements of nW wins among the sorted points xs (no ties) whose leave-one-out
    prediction (loo_accuracy) is right for exactly c points. Meet in the middle: points 0 .. m - 1 and m .. n - 1."""
    xs = np.asarray(xs, float)
    n = xs.size
    nL = n - nW
    out = np.zeros(n + 1, np.int64)
    if n < 2:
        raise ValueError("loo_correct_distribution needs at least 2 points")
    mw = _mid_win(xs)
    m = n // 2 + 1                                   # first half: points 0 .. m - 1; second half: m .. n - 1
    n2 = n - m
    NEG = -10 ** 6
    for j in range(max(0, nL - n2), min(nL, m) + 1):            # losses in the first half
        L1 = _patterns(m, j)                         # 1 = loss
        L2 = _patterns(n2, nL - j)
        # walk of the first half at the cuts 0 .. m (g[0] = nW), relative walk of the second half at its cuts 0 .. n2
        g1 = nW + np.concatenate([np.zeros((L1.shape[0], 1), np.int64), np.cumsum(2 * L1.astype(np.int64) - 1, 1)], 1)
        r2 = np.concatenate([np.zeros((L2.shape[0], 1), np.int64), np.cumsum(2 * L2.astype(np.int64) - 1, 1)], 1)
        gm = g1[:, m]                                # g at the cut m, the cut between the halves
        # summaries: first half, max over cuts 0 .. m of g - g[m] and its count; second half, max over cuts 1 .. n2
        s1max = (g1 - gm[:, None]).max(1); s1cnt = ((g1 - gm[:, None]) == s1max[:, None]).sum(1)
        s2max = r2[:, 1:].max(1); s2cnt = (r2[:, 1:] == s2max[:, None]).sum(1)
        S1, inv1 = np.unique(np.stack([s1max, s1cnt], 1), axis=0, return_inverse=True)
        S2, inv2 = np.unique(np.stack([s2max, s2cnt], 1), axis=0, return_inverse=True)
        inv1, inv2 = inv1.ravel(), inv2.ravel()
        # first-half points against every second-half summary: C1[row, s2]
        C1 = np.zeros((L1.shape[0], S2.shape[0]), np.int64)
        W1 = 1 - L1.astype(np.int64)                 # 1 = win
        for p in range(m):
            y = W1[:, p][:, None]
            left = g1[:, :p + 1]
            lmax = left.max(1)
            ML = (lmax[:, None] - y)
            a = (left == lmax[:, None]).sum(1)[:, None]
            last = (g1[:, p] == lmax)[:, None]
            if p + 2 <= m:
                r1 = g1[:, p + 2:m + 1]
                r1max = r1.max(1)[:, None]; r1cnt = (r1 == r1max).sum(1)[:, None]
            else:
                r1max = np.full((L1.shape[0], 1), NEG); r1cnt = np.zeros((L1.shape[0], 1), np.int64)
            o2max = gm[:, None] + S2[None, :, 0]     # second-half cuts m + 1 .. n, as absolute walk values
            rmax = np.maximum(r1max, o2max)
            rcnt = np.where(r1max == rmax, r1cnt, 0) + np.where(o2max == rmax, S2[None, :, 1], 0)
            MR = rmax - (1 - y)
            C1 += _decide(ML, a, last, MR, rcnt, y, mw[p])
        # second-half points against every first-half summary: C2[row, s1]
        C2 = np.zeros((L2.shape[0], S1.shape[0]), np.int64)
        W2 = 1 - L2.astype(np.int64)
        for u in range(n2):
            p = m + u
            y = W2[:, u][:, None]
            if u >= 1:
                l2 = r2[:, 1:u + 1]
                l2max = l2.max(1)[:, None]; l2cnt = (l2 == l2max).sum(1)[:, None]
            else:
                l2max = np.full((L2.shape[0], 1), NEG); l2cnt = np.zeros((L2.shape[0], 1), np.int64)
            o1max = np.broadcast_to(S1[None, :, 0], (L2.shape[0], S1.shape[0]))
            lmax = np.maximum(o1max, l2max)
            a = np.where(o1max == lmax, S1[None, :, 1], 0) + np.where(l2max == lmax, l2cnt, 0)
            last = (r2[:, u][:, None] == lmax)       # the cut p itself (u = 0: the cut m, value 0 relative to g[m])
            ML = lmax - y
            if u + 2 <= n2:
                rr = r2[:, u + 2:]
                rmax = rr.max(1)[:, None]; rcnt = (rr == rmax).sum(1)[:, None]
            else:
                rmax = np.full((L2.shape[0], 1), NEG); rcnt = np.zeros((L2.shape[0], 1), np.int64)
            MR = rmax - (1 - y)
            C2 += _decide(ML, a, last, MR, rcnt, y, mw[p])
        # combine: pairs of rows whose summaries match
        for i1 in range(S1.shape[0]):
            rows1 = inv1 == i1
            for i2 in range(S2.shape[0]):
                rows2 = inv2 == i2
                h1 = np.bincount(C1[rows1, i2], minlength=m + 1)
                h2 = np.bincount(C2[rows2, i1], minlength=n2 + 1)
                out += np.convolve(h1, h2)[:n + 1]
    assert out.sum() == math.comb(n, nL)
    return out
