"""Per-flow scales, computed once from the reference solution at the training Re and shipped in data/scales/.

* ``field_rms``           RMS of every field over (x, t, training Re): boundary-loss weights, increment-scale floor
* ``res_norm``            continuity / momentum / energy residual normalisers (RMS of the largest term)
* ``kappa_x_hat``, ``kappa_t_hat``  energy-floored RMS wavenumbers in normalised units: Fourier-feature bandwidths
* ``E_t``, ``E_train``    field energy per training Re on a 241-point time grid: data-loss weights
* ``monitor_t``, ``monitor``  the rate-of-change monitor M(t) on the same grid

The training runs replace E_train and the monitor by their values at the sensors (wano.sensors.sensor_scales); the
other entries stay those of this file. The DNS flows ship their files too: compute_scales needs finite-difference
neighbours of every point, which only a closed form can give.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .cases.base import Case
from .exact import field_names, fields_np, residual_terms_np
from .sampling import interior_sobol, train_re

ETA = 0.1              # energy floor of the monitor, the data weights and the error metric
N_MONITOR_T = 241
N_E_T = 241
SCALES_DIR = Path(__file__).resolve().parents[1] / "data" / "scales"


def compute_scales(case: Case, n_space: int = 4096, n_time: int = 48, seed: int = 0) -> dict:
    X = interior_sobol(case, n_space, seed=seed)
    tr = train_re(case)
    F = len(field_names(case.dim)); d = case.dim
    # field RMS, wavenumbers and residual normalisers on a coarse time grid
    ts = np.linspace(0.0, case.T, n_time + 1)[:-1] + 0.5 * case.T / n_time
    E = np.zeros((len(tr), n_time, F)); Gx = np.zeros((len(tr), n_time, F, d)); Tt = np.zeros((len(tr), n_time, F))
    terms = {k: [] for k in ("div", "grad_u", "m_dt", "m_conv", "m_gradp", "m_visc", "m_buoy", "m_f",
                             "e_dt", "e_adv", "e_strat", "e_diff", "e_q")}
    for ir, Re in enumerate(tr):
        for it, t in enumerate(ts):
            r = residual_terms_np(case, X, np.full(n_space, t), Re)
            E[ir, it] = np.mean(r["base"] ** 2, 0)
            Gx[ir, it] = np.mean(r["grad"] ** 2, 0); Tt[ir, it] = np.mean(r["dt"] ** 2, 0)
            terms["div"].append(np.mean(r["div"] ** 2)); terms["grad_u"].append(np.mean(r["grad_u"] ** 2))
            for k, v in r["mom"].items():
                terms["m_" + k].append(np.mean(v ** 2))
            for k, v in r["energy"].items():
                terms["e_" + k].append(np.mean(v ** 2))
    rms = {k: float(np.sqrt(np.mean(v))) for k, v in terms.items()}
    # field energy per training Re on a fine time grid (data weights aligned with the error metric)
    tE = np.linspace(0.0, case.T, N_E_T)
    E_train = np.zeros((len(tr), N_E_T, F))
    for ir, Re in enumerate(tr):
        for it, t in enumerate(tE):
            E_train[ir, it] = np.mean(fields_np(case, X, np.full(n_space, t), Re) ** 2, 0)
    scales = dict(case=case.key, fields=field_names(d), **moment_scales(E, Gx, Tt, rms, case.domain, case.T),
                  E_t=tE.tolist(), E_train=E_train.tolist())
    scales["monitor_t"], scales["monitor"] = monitor_curve(case, X, tr, E.mean((0, 1)))
    return scales


def moment_scales(E, Gx, Tt, rms: dict, domain, T: float) -> dict:
    """The scales that follow from the moments on the coarse time grid: E, Gx, Tt [training Re, times, fields(, axes)]
    are the means of the squared fields, spatial gradients and time derivatives, rms the RMS of every term of the
    equations. dns/postprocess.py computes the same moments from the DNS and calls this function too."""
    d = Gx.shape[-1]
    field_rms = np.sqrt(E.mean((0, 1)))                                     # [F]
    active = field_rms > 1e-9 * max(field_rms.max(), 1e-300)
    floor = ETA ** 2 * E.mean((0, 1))                                       # per field energy floor
    den = np.maximum(E, floor[None, None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        kx = np.sqrt(np.mean((Gx / den[..., None])[:, :, active, :], (0, 1, 2)))  # [d] rad / length
        kt = np.sqrt(np.mean((Tt / den)[:, :, active], (0, 1, 2)))               # rad / time
    kx = np.nan_to_num(kx); kt = float(np.nan_to_num(kt))
    L = np.array([b - a for a, b in domain])
    # residual normalisers: largest exact term, floored by a dimensional scale so that an equation the exact solution
    # satisfies trivially (S6: u = (Sy, 0) makes every momentum term vanish) cannot get a round-off-sized normaliser
    U_c = float(np.sqrt(np.mean(field_rms[:d] ** 2)))                       # per-component velocity RMS
    G_c = rms["grad_u"]                                                     # per-entry RMS of grad u
    TH = float(field_rms[d + 1])
    G_th = float(np.sqrt(np.mean(Gx[:, :, d + 1, :])))                     # per-axis RMS of grad theta
    cont = max(G_c, 1e-12)
    mom = max(rms["m_dt"], rms["m_conv"], rms["m_gradp"], rms["m_visc"], rms["m_buoy"], rms["m_f"],
              0.1 * d * U_c * G_c, 1e-12)
    energy = max(rms["e_dt"], rms["e_adv"], rms["e_strat"], rms["e_diff"], rms["e_q"],
                 0.1 * max(d * U_c * G_th, TH / T), 1e-12)
    top = max(cont, mom, energy)
    cont, mom, energy = max(cont, 1e-3 * top), max(mom, 1e-3 * top), max(energy, 1e-3 * top)
    return dict(field_rms=field_rms.tolist(), active=active.tolist(), res_norm=dict(cont=cont, mom=mom, energy=energy),
                term_rms=rms, kappa_x_hat=(kx * L / 2).tolist(), kappa_t_hat=float(kt * T / 2))


def monitor_curve(case: Case, X, tr, Ebar, n_t: int = N_MONITOR_T, ht: float | None = None):
    """M(t) = RMS over the training Re of sqrt(mean_f <(d_t q_f)^2>_x / max(<q_f^2>_x, eta^2 <q_f^2>_{x,t})) on
    linspace(0, T, n_t), with central differences of step ``case.fd_ht`` in time."""
    ts = np.linspace(0.0, case.T, n_t)
    ht = float(case.fd_ht if ht is None else ht)
    n = X[0].size
    active = Ebar > 1e-18 * max(Ebar.max(), 1e-300)
    M2 = np.zeros((len(tr), n_t))
    for ir, Re in enumerate(tr):
        for it, t in enumerate(ts):
            tt = np.full(n, t)
            fp = fields_np(case, X, tt + ht, Re); fm = fields_np(case, X, tt - ht, Re)
            b = fields_np(case, X, tt, Re)
            dt2 = np.mean(((fp - fm) / (2 * ht)) ** 2, 0)
            den = np.maximum(np.maximum(np.mean(b ** 2, 0), ETA ** 2 * Ebar), 1e-300)
            with np.errstate(invalid="ignore", divide="ignore"):
                M2[ir, it] = np.mean((dt2 / den)[active])
    M = np.sqrt(M2.mean(0))
    return ts.tolist(), M.tolist()


def load_scales(case: Case, cache_dir: Path | None = None) -> dict:
    """The scales of a flow: the shipped file data/scales/<key>.json, else cache_dir/scales/<key>.json, else computed
    from the closed form (and written to cache_dir when one is given)."""
    paths = [SCALES_DIR / f"{case.key}.json"] + ([Path(cache_dir) / "scales" / f"{case.key}.json"] if cache_dir else [])
    for p in paths:
        if p.exists():
            return json.loads(p.read_text())
    if case.kind == "dns":
        raise FileNotFoundError(f"no scales file for {case.key} in {SCALES_DIR}")
    s = compute_scales(case)
    if cache_dir is not None:
        p = Path(cache_dir) / "scales" / f"{case.key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(s)); os.replace(tmp, p)
    return s
