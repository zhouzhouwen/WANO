"""Train one window of a chain, or the single network (a window over [0, T]).

Loss = lam_d L_data + lam_b L_bc + lam_p L_pde with
  * the hard initial condition q = A(x, t) + phi(tau) s_f N(mu_hat, x_hat, tau) (A = background, see fields.py);
  * data: the time series at the sensors at the 4 training Re, weighted per (Re, t, field) like the error metric,
    1 / max(E_f(Re, t), eta^2 Ebar_f(Re)), so late times and low-energy fields count;
  * Dirichlet boundary values and the PDE residual at 26 Re levels between the training Re, each drawn from a large
    collocation pool redrawn every 1000 steps (the background and its derivatives are precomputed on the pool, so a
    chained window costs the same per step as the single network); on the periodic DNS box the boundary slot holds
    the pressure gauge instead;
  * causal weighting of the residual in time (Wang, Sankaran & Perdikaris 2024), applied per point;
  * gradient-norm loss balancing with a debiased running average (Wang et al. 2023);
  * Adam, linear warm-up and exponential decay, gradient clipping, and a bias-free EMA of the weights, which is what
    evaluation and the hand-off use.

Speed: the derivatives come from one Taylor-mode pass (model.forward_with_derivs), the three losses of a step and the
batch gather are one torch.compile graph on the GPU, Adam is fused, the EMA is one foreach lerp, and the host reads
loss values only at log and check steps.

Every schedule (warm-up, balancing, causal checks, EMA horizon, divergence checks) is a fixed fraction of the model's
own step budget, so the single network and every window follow the same rule.
"""
from __future__ import annotations

import copy
import csv
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .cases.base import Case
from .exact import field_names, fields_np, sources_np
from .model import OperatorNet, forward_with_derivs
from .physics import residual_sq
from .sampling import Normaliser, boundary, interior_uniform, re_levels, train_re
from .sensors import sensor_points

# one compiled graph per window is expected; a process trains many windows, so the cache must not fall back to eager
torch._dynamo.config.cache_size_limit = 64
LOSSES = ("data", "bc", "pde")


@dataclass
class TrainConfig:
    lr: float = 1.0e-3
    warmup_frac: float = 0.05            # fraction of the model budget, capped at 1000 steps
    lr_final_ratio: float = 0.1          # exponential decay to lr * ratio at the end of the budget
    grad_clip: float = 1.0
    n_data: int = 2048                   # points per step
    n_pde: int = 2048
    n_bc: int = 1024
    pool_data: int = 65536
    pool_pde: int = 65536
    pool_bc: int = 16384
    redraw_every: int = 1000
    n_re_levels: int = 24
    eta: float = 0.1                     # energy floor of the data weights (as in the metric)
    causal_bins: int = 32
    causal_eps0: float = 1e-2
    causal_eps_max: float = 10.0
    causal_checks: int = 150             # epsilon-schedule checks per model budget
    balance_n: int = 100                 # loss-balancing updates per model budget
    balance_min_every: int = 25
    balance_ema: float = 0.9
    ema_horizon_frac: float = 0.05       # EMA horizon as a fraction of the model budget
    n_checks: int = 100                  # divergence checks (finite loss and weights, snapshot) per model budget
    log_every: int = 100                 # log interval in steps, and the last step of every model is logged too
    seed: int = 0                        # initial weights, Fourier features, collocation pools and batches
    n_sensors: int = 0                   # sensors per flow (0: 32 in 2D, 64 in 3D)
    sensor_seed: int = 4242
    compile: bool = True                 # torch.compile the per-step loss graph on the GPU

    def signature(self) -> dict:
        return asdict(self)


class WindowTrainer:
    def __init__(self, case: Case, scales: dict, cfg: TrainConfig, t0: float, t1: float, background: list,
                 model: OperatorNet, device: torch.device, log_path: Path, free: np.ndarray | None = None):
        self.case, self.cfg = case, cfg
        self.t0, self.t1 = float(t0), float(t1)
        self.background = background
        self.model = model.to(device)
        self.device = device
        self.log_path = Path(log_path)
        self.norm = Normaliser(case, t0, t1)
        # every window draws its collocation pools from its own stream, keyed by the training seed and its start time
        self.rng = np.random.default_rng(cfg.seed + int(1000 * t0 / max(case.T, 1e-9)))
        self.F = len(field_names(case.dim)); self.d = case.dim
        self.train_re = train_re(case)
        self.levels = re_levels(case, cfg.n_re_levels)
        self.field_rms = np.asarray(scales["field_rms"], np.float64)
        self.dscale_np = np.maximum(self.field_rms, 1e-6)
        self.norms = {k: float(v) for k, v in scales["res_norm"].items()}
        self.inc_scales = None                                    # s_f, set from the first data pool
        self.dx = torch.tensor(self.norm.dx_scale, dtype=torch.float32, device=device)
        self.dt_scale = float(self.norm.dt_scale)
        self.dt_t = torch.tensor(self.dt_scale, dtype=torch.float32, device=device)   # tensor: no recompile per window
        # free fields have no hard initial condition: the pressure after a hand-off (in incompressible flow it follows
        # the velocity instantaneously, so the window chooses it at its start); no background and no phi ramp
        self.free = np.zeros(self.F, bool) if free is None else np.asarray(free, bool)
        self.hard_np = (~self.free).astype(np.float64)
        self.hard_t = torch.tensor(self.hard_np, dtype=torch.float32, device=device)
        self.free_t = 1.0 - self.hard_t
        # periodic DNS box: the network is periodic by construction (integer spatial frequencies, chain.make_model) and
        # the boundary slot carries the pressure gauge, zero domain mean of p at each (t, Re), instead of Dirichlet
        # values; the closed-form flows have neither key
        self.periodic = tuple(case.extra.get("periodic", ()))
        self.gauge = case.extra.get("gauge") == "p_zero_mean"
        if self.periodic or self.gauge:
            from .cases.dns import GAUGE_BLOCK, check_periodic_model
            check_periodic_model(self.model, self.periodic)
            self.gauge_m = GAUGE_BLOCK ** 2
            if case.dim != 2 or any(v % self.gauge_m for v in (cfg.n_bc, cfg.pool_bc)):
                raise ValueError(f"periodic flow {case.key}: 2D and n_bc, pool_bc multiples of {self.gauge_m} required")
        self._loss_fn = (torch.compile(self._losses) if cfg.compile and device.type == "cuda" else self._losses)
        # data weights: E_f(Re, t) at the sensors for each training Re on a fine time grid
        self.E_t = np.asarray(scales["E_t"]); self.E_train = np.asarray(scales["E_train"])     # [n_re, n_t, F]
        self.sensors = sensor_points(case, cfg.n_sensors, cfg.sensor_seed)

    # ---------------------------- pools ----------------------------
    def _t(self, X, t, Re):
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        return f32(self.norm.x_hat(X)), f32(self.norm.tau(t))[:, None], \
            f32(np.broadcast_to(self.norm.mu_hat(Re), (X[0].shape[0],)).copy())[:, None]

    def _times(self, n):
        return self.rng.uniform(self.t0, self.t1, n)

    def _bg_values(self, X, t, Re):
        A = np.zeros((X[0].shape[0], self.F))
        for term in self.background:
            A = A + term.values(X, t, Re)
        return A * self.hard_np

    def _bg_derivs(self, X, t, Re):
        n = X[0].shape[0]
        A, g = np.zeros((n, self.F)), np.zeros((n, self.F, self.d))
        lap, dtA = np.zeros((n, self.F)), np.zeros((n, self.F))
        for term in self.background:
            a, gg, ll, tt = term.with_derivs(X, t, Re)
            A += a; g += gg; lap += ll; dtA += tt
        h = self.hard_np
        return A * h, g * h[None, :, None], lap * h, dtA * h

    def _data_weights(self, ir: int, t: np.ndarray) -> np.ndarray:
        """1 / max(E_f(Re,t), eta^2 Ebar_f(Re)) per point and field; a field that vanishes identically at this Re
        falls back to 1 / field_rms^2."""
        n = t.size
        E = self.E_train[ir]                                                     # [n_t, F]
        Ebar = E.mean(0)
        w = np.empty((n, self.F))
        for f in range(self.F):
            if Ebar[f] < 1e-20:
                w[:, f] = 1.0 / self.dscale_np[f] ** 2
            else:
                w[:, f] = 1.0 / np.maximum(np.interp(t, self.E_t, E[:, f]), self.cfg.eta ** 2 * Ebar[f])
        return w

    def build_data_pool(self, n: int):
        """n // 4 samples per training Re: a random sensor at a time drawn uniformly in the training interval."""
        per = n // len(self.train_re)
        Xs, ts, qs, res, ws = [], [], [], [], []
        for ir, Re in enumerate(self.train_re):
            idx = self.rng.integers(0, self.sensors[0].size, per)
            X = [a[idx] for a in self.sensors]
            t = self._times(per)
            Xs.append(X); ts.append(t); res.append(np.full(per, Re))
            qs.append(fields_np(self.case, X, t, Re))
            ws.append(self._data_weights(ir, t))
        X = [np.concatenate([x[j] for x in Xs]) for j in range(self.d)]
        t = np.concatenate(ts); Re = np.concatenate(res)
        xh, tau, mu = self._t(X, t, Re)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        q_np, A_np = np.concatenate(qs), self._bg_values(X, t, Re)            # background: one batched pass
        return dict(xh=xh, tau=tau, mu=mu, q=f32(q_np), A=f32(A_np), w=f32(np.concatenate(ws)), q_np=q_np, A_np=A_np)

    def build_bc_pool(self, n: int):
        if self.gauge:
            return self.build_gauge_pool(n)
        lv = self.rng.choice(self.levels, n)
        X = boundary(self.case, n, self.rng); t = self._times(n)
        q = np.zeros((n, self.F))
        for Re in np.unique(lv):
            m = lv == Re
            q[m] = fields_np(self.case, [a[m] for a in X], t[m], Re)
        A = self._bg_values(X, t, lv)
        xh, tau, mu = self._t(X, t, lv)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        w = np.broadcast_to(1.0 / self.dscale_np ** 2, (n, self.F)).copy()
        return dict(xh=xh, tau=tau, mu=mu, q=f32(q), A=f32(A), w=f32(w))

    def build_gauge_pool(self, n: int):
        """n // m blocks of m = GAUGE_BLOCK^2 points. A block shares one time and one physics Re level and covers the
        box with a randomly shifted GAUGE_BLOCK x GAUGE_BLOCK lattice, so its mean is the domain mean of a periodic
        field up to aliasing at wavenumbers that are multiples of GAUGE_BLOCK. Target: zero mean pressure, weight
        1 / s_p^2 (the Dirichlet weight of p); the other fields carry no boundary term."""
        m = self.gauge_m; g = int(round(m ** 0.5)); nb = n // m
        lv = self.rng.choice(self.levels, nb); tb = self._times(nb)
        sh = self.rng.uniform(0.0, 1.0, (nb, 2))
        i = np.arange(g)
        (x0, x1), (y0, y1) = self.case.domain
        gx = x0 + (x1 - x0) * (i[None, :] + sh[:, :1]) / g                       # [nb, g]
        gy = y0 + (y1 - y0) * (i[None, :] + sh[:, 1:]) / g
        X = [np.repeat(gx, g, 1).reshape(-1), np.tile(gy, (1, g)).reshape(-1)]   # block-major, m rows per block
        t = np.repeat(tb, m); lvp = np.repeat(lv, m)
        A = self._bg_values(X, t, lvp)
        xh, tau, mu = self._t(X, t, lvp)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        w = np.zeros((nb * m, self.F)); w[:, self.d] = 1.0 / self.dscale_np[self.d] ** 2
        return dict(xh=xh, tau=tau, mu=mu, q=f32(np.zeros((nb * m, self.F))), A=f32(A), w=f32(w))

    def build_pde_pool(self, n: int):
        lv = self.rng.choice(self.levels, n)
        X = interior_uniform(self.case, n, self.rng); t = self._times(n)
        src = np.zeros((n, self.d + 1))
        for Re in np.unique(lv):
            m = lv == Re
            src[m] = sources_np(self.case, [a[m] for a in X], t[m], Re)
        A, g, lap, dtA = self._bg_derivs(X, t, lv)                              # background: one batched pass
        xh, tau, mu = self._t(X, t, lv)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        return dict(xh=xh, tau=tau, mu=mu, src=f32(src), A=f32(A), gA=f32(g), lapA=f32(lap), dtA=f32(dtA),
                    Re=f32(lv))

    def redraw(self):
        self.pool_d = self.build_data_pool(self.cfg.pool_data)
        self.pool_b = self.build_bc_pool(self.cfg.pool_bc)
        self.pool_p = self.build_pde_pool(self.cfg.pool_pde)
        self._tp = [{k: v for k, v in pool.items() if torch.is_tensor(v)}
                    for pool in (self.pool_d, self.pool_b, self.pool_p)]
        if self.inc_scales is None:                             # increment scale from the first data pool
            inc = np.sqrt(np.mean((self.pool_d["q_np"] - self.pool_d["A_np"]) ** 2, 0))
            self.inc_scales = np.maximum(np.maximum(inc, 0.02 * self.field_rms), 1e-8)
        self.s = torch.tensor(self.inc_scales, dtype=torch.float32, device=self.device)

    # ---------------------------- losses ----------------------------
    @staticmethod
    def phi(tau):
        return 0.5 * (1.0 + tau)

    def phi_eff(self, tau):
        """Per-field ramp [n, F]: phi(tau) for fields with a hard initial condition, 1 for free fields."""
        return self.phi(tau) * self.hard_t + self.free_t

    def loss_fit(self, b):
        N = self.model(b["mu"], b["xh"], b["tau"])
        qhat = b["A"] + self.phi_eff(b["tau"]) * self.s * N
        return torch.mean(b["w"] * (qhat - b["q"]) ** 2)

    def loss_gauge(self, b):
        """Weighted squared block mean of the pressure (zero-mean gauge of the periodic box); rows come in whole
        blocks."""
        N = self.model(b["mu"], b["xh"], b["tau"])
        p = (b["A"] + self.phi_eff(b["tau"]) * self.s * N)[:, self.d].view(-1, self.gauge_m).mean(1)
        return torch.mean(b["w"][:: self.gauge_m, self.d] * p ** 2)

    def _gauge_rows(self, r):
        """Whole gauge blocks from a row draw: blocks r // m of the first len(r) / m rows, all m rows of each."""
        m = self.gauge_m
        blk = torch.div(r[: r.shape[0] // m], m, rounding_mode="floor")
        return (blk[:, None] * m + torch.arange(m, device=r.device)[None, :]).reshape(-1)

    def loss_pde(self, b, eps):
        v, gx, gt, lx = forward_with_derivs(self.model, b["mu"], b["xh"], b["tau"], second=True)
        ph = self.phi_eff(b["tau"])                                              # [n,F]
        N = self.s * v
        gN = self.s[None, :, None] * gx * self.dx                                # physical gradient
        lapN = self.s * (lx * self.dx ** 2).sum(-1)
        dtN = self.s * gt * self.dt_t
        q = b["A"] + ph * N
        gq = b["gA"] + ph[:, :, None] * gN
        lapq = b["lapA"] + ph * lapN
        dtq = b["dtA"] + N * (0.5 * self.dt_t * self.hard_t) + ph * dtN          # d phi/dt = dt_scale/2 (hard fields)
        r2 = residual_sq(self.case, q, gq, lapq, dtq, b["src"], b["Re"], self.norms)   # [n]
        nb = self.cfg.causal_bins
        bins = torch.clamp(((b["tau"][:, 0] + 1) * 0.5 * nb).long(), 0, nb - 1)
        sums = torch.zeros(nb, device=self.device).index_add_(0, bins, r2.detach())
        cnt = torch.zeros(nb, device=self.device).index_add_(0, bins, torch.ones_like(r2))
        lb = sums / cnt.clamp(min=1)                                              # per-bin mean residual
        w = torch.exp(-eps * (torch.cumsum(lb, 0) - lb))                          # causal weights (detached)
        return (w[bins] * r2).mean(), w.min()                                     # per point: keeps sampling density

    def _losses(self, pd, pb, pp, i_d, i_b, i_p, eps):
        """Data, boundary and PDE loss of one step from pool row indices (compiled as one graph)."""
        pick = lambda pool, i: {k: v[i] for k, v in pool.items()}
        Lp, wmin = self.loss_pde(pick(pp, i_p), eps)
        if self.gauge:
            return self.loss_fit(pick(pd, i_d)), self.loss_gauge(pick(pb, i_b)), Lp, wmin
        return self.loss_fit(pick(pd, i_d)), self.loss_fit(pick(pb, i_b)), Lp, wmin

    # ---------------------------- training loop ----------------------------
    def train(self, budget: int, lam0: dict | None = None) -> dict:
        """Train ``budget`` steps; ``lam0`` carries the loss weights of the previous window of a chain. Returns the run
        information; the model holds the EMA weights afterwards (or the last finite snapshot if the loss diverged)."""
        cfg = self.cfg
        torch.manual_seed(cfg.seed)                     # the batch indices restart from the training seed each window
        self.redraw()
        params = list(self.model.parameters())
        opt = torch.optim.Adam(params, lr=cfg.lr, fused=self.device.type == "cuda")
        warm = int(min(1000, max(1, cfg.warmup_frac * budget)))
        decay = math.log(cfg.lr_final_ratio) / max(budget - warm, 1)
        lr_at = lambda s: cfg.lr * (s / warm if s < warm else math.exp(decay * (s - warm)))
        bal_every = max(cfg.balance_min_every, budget // cfg.balance_n)
        lam = dict(lam0) if lam0 else {"data": 1.0, "bc": 1.0, "pde": 1.0}
        n_bal = 10 ** 6 if lam0 else 0                  # carried weights are already converged
        eps = cfg.causal_eps0
        eps_t = torch.tensor(eps, dtype=torch.float32, device=self.device)
        eps_every = max(10, budget // cfg.causal_checks)
        ema_decay = 1.0 - 1.0 / max(10.0, cfg.ema_horizon_frac * budget)    # EMA from the end of warm-up
        ema, ema_p, n_ema = None, None, 0
        check_every = max(1, budget // cfg.n_checks)
        diverged = False
        snapshot = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        loss_ema_t, loss_ema = None, float("nan")          # smoothed raw loss, kept on the device between reads
        ld = lb_ = lp = float("nan")
        sizes = (cfg.n_data, cfg.n_bc, cfg.n_pde)
        t_start = time.time()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(self.log_path, "w", newline=""); logw = csv.writer(logf)
        logw.writerow(["step", "lr", "L_data", "L_bc", "L_pde", "lam_data", "lam_bc", "lam_pde", "eps", "wmin",
                       "raw_total", "wall_s"])
        step = 0
        for step in range(1, budget + 1):
            if step > 1 and step % cfg.redraw_every == 1:
                self.redraw()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            idx = [torch.randint(0, p["xh"].shape[0], (m,), device=self.device) for p, m in zip(self._tp, sizes)]
            if self.gauge:                                 # the gauge loss needs whole blocks
                idx[1] = self._gauge_rows(idx[1])
            balance = step > warm and (step - warm - 1) % bal_every == 0
            # balancing needs three retained backward passes, which the compiled graph does not allow: those (rare)
            # steps run the same losses eagerly
            Ld, Lb, Lp, wmin = (self._losses if balance else self._loss_fn)(*self._tp, *idx, eps_t)
            if balance:
                sq = []                                     # squared gradient norms, read back with one sync
                for L in (Ld, Lb, Lp):
                    gs = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
                    sq.append(torch.stack([(g.double() ** 2).sum() for g in gs if g is not None]).sum())
                norms = {k: math.sqrt(v) + 1e-12 for k, v in zip(LOSSES, torch.stack(sq).tolist())}
                tot = sum(norms.values())
                beta = min(cfg.balance_ema, n_bal / (n_bal + 1.0))
                for k in LOSSES:
                    new = min(max(tot / norms[k], 1e-3), 1e3)
                    if math.isfinite(new):
                        lam[k] = beta * lam[k] + (1 - beta) * new
                n_bal += 1
            loss = lam["data"] * Ld + lam["bc"] * Lb + lam["pde"] * Lp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, foreach=True)
            opt.step()
            if step >= warm:
                if ema is None:
                    ema = copy.deepcopy(self.model).eval(); ema_p = list(ema.parameters())
                    for p in ema_p:
                        p.requires_grad_(False)
                else:
                    d = min(ema_decay, (1.0 + n_ema) / (10.0 + n_ema)); n_ema += 1
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_p, params, 1.0 - d)          # ema = d ema + (1 - d) p
            raw_t = (Ld + Lb + Lp).detach()
            loss_ema_t = raw_t.clone() if loss_ema_t is None else loss_ema_t.mul_(0.98).add_(raw_t, alpha=0.02)
            # host reads below happen only every few steps
            if step % eps_every == 0 and eps < cfg.causal_eps_max and float(wmin) > 0.99:
                eps = min(eps * 10.0, cfg.causal_eps_max)
                eps_t = torch.tensor(eps, dtype=torch.float32, device=self.device)
            if step % cfg.log_every == 0 or step == budget:
                ld, lb_, lp, loss_ema, wm = torch.stack([Ld.detach(), Lb.detach(), Lp.detach(), loss_ema_t,
                                                         wmin.float()]).tolist()
                logw.writerow([step, f"{lr_at(step):.3e}", f"{ld:.4e}", f"{lb_:.4e}", f"{lp:.4e}",
                               f"{lam['data']:.3e}", f"{lam['bc']:.3e}", f"{lam['pde']:.3e}", f"{eps:.2e}",
                               f"{wm:.3f}", f"{ld + lb_ + lp:.4e}", f"{time.time() - t_start:.1f}"])
                logf.flush()
                if not math.isfinite(loss_ema):              # non-finite loss: fall back to the last snapshot
                    diverged = True
                    break
            if step % check_every == 0:
                loss_ema = loss_ema_t.item()
                src = ema if ema is not None else self.model
                snap = {k: v.detach().clone() for k, v in src.state_dict().items()}
                finite = bool(torch.stack([torch.isfinite(v).all() for v in snap.values()]).all())
                if not (math.isfinite(loss_ema) and finite):
                    diverged = True
                    break
                snapshot = snap
        logf.close()
        wall = time.time() - t_start
        if loss_ema_t is not None and not diverged:
            loss_ema = loss_ema_t.item()
        if diverged:
            self.model.load_state_dict(snapshot)
        elif ema is not None:
            self.model.load_state_dict(ema.state_dict())           # evaluate and hand off with the EMA weights
        return dict(steps=step if not diverged else step - 1, budget=budget, wall_s=wall, diverged=diverged,
                    final_raw_loss=loss_ema, final=dict(L_data=ld, L_bc=lb_, L_pde=lp), lam=lam, eps=eps,
                    n_balance=n_bal, scales=self.inc_scales.tolist())
