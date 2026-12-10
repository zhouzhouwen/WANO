"""Nineteen of the 29 benchmark flows: closed-form (or rapidly convergent series) solutions of the non-dimensional
incompressible Navier-Stokes equations with a temperature equation (see wano.cases.base for the system and the meaning
of ``kind``).

Field functions take a backend ``xp`` (numpy or torch), so the manufactured sources come from autograd of the same code
that produces the data. Each ``register`` call adds one flow to ``wano.cases.base.CASES``.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.special as sps
import torch

from .base import CASES, NPX, PI, TWO_PI, Case, re_grid, register


# ----------------------------- shared building blocks -----------------------------
def lo_vel(xp, dx, dy, s, gam):
    """Lamb-Oseen velocity (u, v) at offset (dx, dy) with core variance s."""
    r2 = xp.clamp_min(dx * dx + dy * dy, 1e-300)
    f = gam / TWO_PI * (-xp.expm1(-r2 / s)) / r2      # u_theta / r
    return -f * dy, f * dx


def lo_pres(xp, dx, dy, s, gam):
    rho = xp.clamp_min((dx * dx + dy * dy) / s, 1e-300)
    return -(gam ** 2 / (8.0 * PI ** 2 * s)) * (xp.expm1(-rho) ** 2 / rho + 2.0 * xp.e1diff(rho))


def chirp_sweep(t, a_s, w_a, w_b, T, xp):
    """X(t) = a_s sin(phi), phi = w_a t + (w_b-w_a) t^2/(2T); returns X, X', X''."""
    beta = (w_b - w_a) / T
    phi = w_a * t + 0.5 * beta * t * t
    dphi = w_a + beta * t
    X = a_s * xp.sin(phi)
    dX = a_s * xp.cos(phi) * dphi
    ddX = a_s * (-xp.sin(phi) * dphi * dphi + xp.cos(phi) * beta)
    return X, dX, ddX


def jerk_sweep(t, times, taus, disp, xp):
    """Sum of smooth steps d_j (1+tanh((t-t_j)/tau_j))/2, vector displacement per axis."""
    ndim = len(disp[0])
    X = [0.0 * t for _ in range(ndim)]; dX = [0.0 * t for _ in range(ndim)]; ddX = [0.0 * t for _ in range(ndim)]
    for tj, tau, d in zip(times, taus, disp):
        s = (t - tj) / tau
        th = xp.tanh(s); sc2 = xp.sech2(s)
        for a in range(ndim):
            X[a] = X[a] + d[a] * 0.5 * (1.0 + th)
            dX[a] = dX[a] + d[a] * 0.5 * sc2 / tau
            ddX[a] = ddX[a] - d[a] * sc2 * th / tau ** 2
    return X, dX, ddX


# =============================================================================
# Wall-bounded oscillating and transient layers (exact)
# =============================================================================
# --- P4: Stokes layers under a beating wall ---------------------------------------------
_P4 = dict(w=[1.0, 1.25, 3.1], a=[0.6, 0.6, 0.25], ph=[0.0, 0.7, 1.9],
           W=[0.8, 1.0, 2.6], b=[0.6, 0.5, 0.3], ps=[0.3, 1.1, 2.2])


def _p4_fields(xp, X, t, Re):
    x, y = X
    Pr = 0.7
    u = 0.0 * y; th = 0.0 * y
    for w, a, ph in zip(_P4["w"], _P4["a"], _P4["ph"]):
        eta = np.sqrt(w * Re / 2.0)
        u = u + a * xp.exp(-eta * y) * xp.cos(w * t - eta * y + ph)
    for W, b, ps in zip(_P4["W"], _P4["b"], _P4["ps"]):
        zeta = np.sqrt(W * Re * Pr / 2.0)
        th = th + b * xp.exp(-zeta * y) * xp.cos(W * t - zeta * y + ps)
    z = 0.0 * (x + y + t)
    return dict(u=u + z, v=z, p=z, th=th + z)


register(Case(
    key="P4_stokes_beats",
    title="Stokes layers under a beat-frequency oscillating wall, with thermal Stokes layers",
    dim=2, kind="exact",
    family="periodic or pulsating forcing", domain=[(0.0, 1.0), (0.0, 1.5)], T=50.0,
    re_list=re_grid(50.0, 2 ** 0.5), Pr=0.7, fields=_p4_fields, fd_hx=2e-5, fd_ht=2e-4,
    notes="Wall velocity sum a_j cos(w_j t + ph_j): w = 1 and 1.25 beat with period 25, plus w = 3.1; the wall "
          "temperature oscillates at three frequencies. u = sum a e^{-eta y} cos(w t - eta y + ph), eta = "
          "sqrt(w Re / 2). Exact, unforced."))

# --- P1: pulsatile channel (Womersley) with heat transfer -----------------------------
_P1 = dict(w0=TWO_PI / 8.0, nh=6, Kp=0.8, sp=0.45, tp=2.0, G0=2.0, Pr=2.0,
           Wm=[TWO_PI / 13.0, TWO_PI / 5.5], Am=[0.5, 0.3])


def _p1_coeffs(Re):
    c = _P1; Pr = c["Pr"]; out = []
    for n in range(1, c["nh"] + 1):
        w = n * c["w0"]
        Kn = c["Kp"] * np.exp(-0.5 * (n * c["sp"]) ** 2) * np.exp(-1j * w * c["tp"])
        lam = np.sqrt(1j * w * Re); mu = np.sqrt(1j * w * Re * Pr)
        Gam = c["G0"] / (Re * Pr)
        A0 = Gam * Kn / (1j * w) ** 2
        C = -Gam * Kn / ((1j * w) ** 2 * (1.0 - 1.0 / Pr) * np.cosh(lam))
        D = -(A0 + C * np.cosh(lam)) / np.cosh(mu)
        out.append((w, Kn, lam, mu, A0, C, D))
    return out


def _p1_fields(xp, X, t, Re):
    x, y = X
    c = _P1; Pr = c["Pr"]
    K0 = 2.0 / Re; Gam = c["G0"] / (Re * Pr)
    u = (K0 * Re / 2.0) * (1.0 - y * y) + 0.0 * t
    Kt = K0 + 0.0 * t
    phi = c["G0"] * (5.0 / 12.0 - y * y / 2.0 + y ** 4 / 12.0) + 0.0 * t
    for (w, Kn, lam, mu, A0, C, D) in _p1_coeffs(Re):
        e = np.exp(1j * w * t)
        u = u + np.real(Kn / (1j * w) * (1.0 - np.cosh(lam * y) / np.cosh(lam)) * e)
        Kt = Kt + np.real(Kn * e)
        phi = phi + np.real((A0 + C * np.cosh(lam * y) + D * np.cosh(mu * y)) * e)
    for Wm, Am in zip(c["Wm"], c["Am"]):           # oscillating wall temperature
        mu = np.sqrt(1j * Wm * Re * Pr)
        phi = phi + np.real(Am * np.cosh(mu * y) / np.cosh(mu) * np.exp(1j * Wm * t))
    p = -(x - 1.0) * Kt
    th = -Gam * (x - 1.0) + phi
    return dict(u=u + 0.0 * x, v=0.0 * (x + y + t), p=p + 0.0 * y, th=th)


register(Case(
    key="P1_womersley_heat",
    title="Pulsatile channel flow (Womersley, sharp systolic pulse) with a constant axial temperature gradient",
    dim=2,
    kind="exact", family="periodic or pulsating forcing", domain=[(0.0, 2.0), (-1.0, 1.0)], T=40.0,
    re_list=re_grid(8.0, 2 ** 0.625), Pr=2.0, fields=_p1_fields, fd_hx=5e-5, fd_ht=2e-4,
    notes="-dp/dx = 2/Re + sum_{n<=6} K_n cos(n w0 (t - tp)) with a Gaussian pulse spectrum K_n, so each period "
          "has one sharp systolic peak; Womersley number sqrt(w0 Re) from 2.5 to 14. Temperature -Gam x + "
          "phi(y, t), phi in closed form per harmonic (cosh of a complex argument), plus two incommensurate "
          "wall-temperature oscillations. Exact, pressure driven."))

# --- O4: start-up Couette + exponentially growing wall gust ---------------------------
_O4 = dict(d0=0.03, sig=0.35, wg=TWO_PI / 1.5, Ag=0.6, sigT=0.3, wgT=TWO_PI / 2.0, AgT=0.6, Pr=1.5)


def _startup(xp, y, tau, diff):
    g = 2.0 * xp.sqrt(diff * tau)
    out = 0.0 * y
    for n in range(10):
        out = out + xp.erfc((1.0 - y + 2 * n) / g) - xp.erfc((1.0 + y + 2 * n) / g)
    return out


def _o4_fields(xp, X, t, Re):
    x, y = X
    c = _O4; Pr = c["Pr"]; T = 24.0
    nu = 1.0 / Re; ka = 1.0 / (Re * Pr)
    t0 = c["d0"] ** 2 / nu; t0T = c["d0"] ** 2 / ka
    s = c["sig"] + 1j * c["wg"]; lam = np.sqrt(s * Re)
    sT = c["sigT"] + 1j * c["wgT"]; lamT = np.sqrt(sT * Re * Pr)
    u = _startup(xp, y, t + t0, nu) + np.real(c["Ag"] * np.exp(s * (t - T)) * np.sinh(lam * y) / np.sinh(lam))
    th = _startup(xp, y, t + t0T, ka) + np.real(c["AgT"] * np.exp(sT * (t - T)) * np.sinh(lamT * y) / np.sinh(lamT))
    z = 0.0 * (x + y + t)
    return dict(u=u + z, v=z, p=z, th=th + z)


register(Case(
    key="O4_couette_startup_gust",
    title="Impulsively started Couette flow with an exponentially growing late wall gust, with heat transfer",
    dim=2,
    kind="exact", family="onset or merger", domain=[(0.0, 1.0), (0.0, 1.0)], T=24.0,
    re_list=re_grid(100.0, 2 ** 0.5), Pr=1.5, fields=_o4_fields, fd_hx=2e-5, fd_ht=1e-4,
    notes="u = start-up solution (erfc image series, initial layer 0.03) + Re{A e^{(sig + i w)(t - T)} sinh(lam "
          "y) / sinh(lam)}: a sharp start-up layer at the beginning and a growing thin Stokes layer at the end. "
          "Exact, unforced."))


# =============================================================================
# Vortex patterns carried by a prescribed translation, and sheared waves (exact)
# =============================================================================
# --- T5, T4: Taylor-Green array swept at a chirped or at a constant frequency ----------
def _tg_sweep_fields(xp, X, t, Re, chirp: bool):
    x, y = X
    k, A, Pr, T = 2.0, 1.0, 0.7, 30.0
    e = (np.cos(PI / 6), np.sin(PI / 6))
    wa, wb = (0.3, 2.4) if chirp else (1.35, 1.35)
    S, dS, ddS = chirp_sweep(t, 0.6, wa, wb, T, xp)
    xi = x - e[0] * S; et = y - e[1] * S
    D = xp.exp(-2.0 * k * k * t / Re)
    u = e[0] * dS + A * D * xp.sin(k * xi) * xp.cos(k * et)
    v = e[1] * dS - A * D * xp.cos(k * xi) * xp.sin(k * et)
    p = 0.25 * A * A * D * D * (xp.cos(2 * k * xi) + xp.cos(2 * k * et))
    th = xp.exp(-2.0 * k * k * t / (Re * Pr)) * xp.sin(k * xi) * xp.sin(k * et)
    return dict(u=u, v=v, p=p, th=th)


def _tg_sweep_forcing(X, t, Re, chirp: bool):
    x, y = X
    e = (np.cos(PI / 6), np.sin(PI / 6))
    wa, wb = (0.3, 2.4) if chirp else (1.35, 1.35)
    _, _, ddS = chirp_sweep(t, 0.6, wa, wb, 30.0, NPX)
    z = 0.0 * (x + y)
    return dict(fx=e[0] * ddS + z, fy=e[1] * ddS + z, q=z + 0.0 * t)


register(Case(
    key="T5_tg_chirp_sweep",
    title="Taylor-Green array swept back and forth at a chirped frequency, temperature carried along streamlines",
    dim=2,
    kind="exact", family="bulk translation", domain=[(0.0, TWO_PI), (0.0, TWO_PI)], T=30.0,
    re_list=re_grid(60.0, 2 ** 0.5), Pr=0.7,
    fields=lambda xp, X, t, Re: _tg_sweep_fields(xp, X, t, Re, True),
    forcing=lambda X, t, Re: _tg_sweep_forcing(X, t, Re, True), fd_hx=1e-4, fd_ht=1e-4,
    notes="u = X'(t) + w_TG(x - X(t), t), X along 30 degrees, 0.6 sin(phi), instantaneous frequency rising "
          "linearly from 0.3 to 2.4; body force f = X''(t), uniform in space. th ~ psi_TG(x - X) e^{-2 k^2 t / "
          "(Re Pr)} along streamlines. Exact."))

register(Case(
    key="T4_tg_uniform_sweep",
    title="Taylor-Green array swept back and forth at a constant frequency (T5 without the chirp)",
    dim=2,
    kind="exact", family="bulk translation", domain=[(0.0, TWO_PI), (0.0, TWO_PI)], T=30.0,
    re_list=re_grid(60.0, 2 ** 0.5), Pr=0.7,
    fields=lambda xp, X, t, Re: _tg_sweep_fields(xp, X, t, Re, False),
    forcing=lambda X, t, Re: _tg_sweep_forcing(X, t, Re, False), fd_hx=1e-4, fd_ht=1e-4,
    notes="The only difference from T5: the sweep frequency is constant at 1.35 (T5's mean frequency, same "
          "total phase), so the change is spread evenly over the horizon."))

# --- T2: eigen-lattice (|k|^2=25) with irregular jerks ---------------------------------
_T2_MODES = [((3, 4), 1.0, 0.3), ((4, 3), 0.8, 1.7), ((5, 0), 0.6, 2.9),
             ((0, 5), 0.7, 4.1), ((3, -4), 0.9, 5.3), ((4, -3), 0.5, 0.9)]
_T2_KSQ = 25.0
_T2_JERK = dict(times=[4.0, 9.0, 11.0, 19.5, 26.0], taus=[0.25, 0.4, 0.2, 0.5, 0.3],
                disp=[(0.9, 0.3), (-0.5, 0.8), (0.7, -0.6), (-1.1, -0.2), (0.4, 0.9)])


def _t2_psi(xp, xi, et):
    psi = 0.0 * xi; ux = 0.0 * xi; vy = 0.0 * xi
    for (kx, ky), c, ph in _T2_MODES:
        arg = kx * xi + ky * et + ph
        psi = psi + c * xp.cos(arg)
        ux = ux - c * ky * xp.sin(arg)      # u = d psi/dy
        vy = vy + c * kx * xp.sin(arg)      # v = -d psi/dx
    return psi, ux, vy


_T2_NORM = 1.0 / 14.0   # max|grad psi0| ~ 14 → |w| ~ 1


def _t2_fields(xp, X, t, Re):
    x, y = X
    Pr = 1.0
    (Sx, Sy), (dSx, dSy), _ = jerk_sweep(t, _T2_JERK["times"], _T2_JERK["taus"], _T2_JERK["disp"], xp)
    xi = x - Sx; et = y - Sy
    psi, uw, vw = _t2_psi(xp, xi, et)
    D = xp.exp(-_T2_KSQ * t / Re) * _T2_NORM
    uw = D * uw; vw = D * vw; ps = D * psi
    p = -(0.5 * (uw * uw + vw * vw) + 0.5 * _T2_KSQ * ps * ps)
    th = xp.exp(-_T2_KSQ * t / (Re * Pr)) * psi / 3.5
    return dict(u=dSx + uw, v=dSy + vw, p=p, th=th)


def _t2_forcing(X, t, Re):
    x, y = X
    _, _, (ax, ay) = jerk_sweep(t, _T2_JERK["times"], _T2_JERK["taus"], _T2_JERK["disp"], NPX)
    z = 0.0 * (x + y)
    return dict(fx=ax + z, fy=ay + z, q=z + 0.0 * t)


register(Case(
    key="T2_eigen_lattice_jerks",
    title="Disordered eigen-lattice (|k|^2 = 25) displaced by irregular jerks, temperature carried along streamlines",
    dim=2,
    kind="exact", family="bulk translation", domain=[(0.0, TWO_PI), (0.0, TWO_PI)], T=30.0,
    re_list=re_grid(150.0, 2 ** 0.5), Pr=1.0, fields=_t2_fields, forcing=_t2_forcing,
    fd_hx=5e-5, fd_ht=5e-5,
    notes="psi0 = sum over |k|^2 = 25 of c cos(k.x + ph) (6 modes); any superposition on one eigenvalue is an "
          "exact solution. Five irregular jerks (tanh-smoothed steps, durations 0.2-0.5) make the motion "
          "intermittent; th ~ psi0 along streamlines. Exact."))

# --- T1: Lamb-Oseen vortex shuttling across the box ------------------------------------
_T1 = dict(Ax=1.5, Ay=0.25, ws=TWO_PI / 12.0, r0=0.08, gam=1.0, rT0=0.08, Pr=2.0)


def _t1_path(t, xp):
    c = _T1
    wa, wb, T = TWO_PI / 16.0, TWO_PI / 5.0, 36.0
    beta = (wb - wa) / T
    ph = wa * t + 0.5 * beta * t * t; dph = wa + beta * t
    X1 = c["Ax"] * xp.sin(ph); dX1 = c["Ax"] * xp.cos(ph) * dph
    ddX1 = c["Ax"] * (-xp.sin(ph) * dph * dph + xp.cos(ph) * beta)
    a2 = 0.5 * ph + 0.4
    X2 = c["Ay"] * xp.sin(a2); dX2 = 0.5 * c["Ay"] * xp.cos(a2) * dph
    ddX2 = c["Ay"] * (-0.25 * xp.sin(a2) * dph * dph + 0.5 * xp.cos(a2) * beta)
    return (X1, X2), (dX1, dX2), (ddX1, ddX2)


def _t1_fields(xp, X, t, Re):
    x, y = X
    c = _T1
    (X1, X2), (dX1, dX2), _ = _t1_path(t, xp)
    dx = x - X1; dy = y - X2
    s = c["r0"] ** 2 + 4.0 * t / Re
    sT = c["rT0"] ** 2 + 4.0 * t / (Re * c["Pr"])
    uw, vw = lo_vel(xp, dx, dy, s, c["gam"])
    p = lo_pres(xp, dx, dy, s, c["gam"])
    th = (c["rT0"] ** 2 / sT) * xp.exp(-(dx * dx + dy * dy) / sT)
    return dict(u=dX1 + uw, v=dX2 + vw, p=p, th=th)


def _t1_forcing(X, t, Re):
    x, y = X
    _, _, (a1, a2) = _t1_path(t, NPX)
    z = 0.0 * (x + y)
    return dict(fx=a1 + z, fy=a2 + z, q=z + 0.0 * t)


register(Case(
    key="T1_lamb_oseen_shuttle",
    title="Lamb-Oseen vortex with a heat core shuttled back and forth across the box",
    dim=2, kind="exact",
    family="bulk translation", domain=[(-1.0, 1.0), (-1.0, 1.0)], T=36.0,
    re_list=re_grid(500.0, 2 ** 0.5), Pr=2.0, fields=_t1_fields, forcing=_t1_forcing,
    fd_hx=2e-5, fd_ht=5e-5,
    notes="Vortex centre X(t) = (1.5 sin phi, 0.25 sin(phi/2 + 0.4)), the frequency of phi chirped from 2 pi/16 "
          "to 2 pi/5, so the crossings become more frequent; gradients are large while the vortex is inside the "
          "box and the flow is nearly uniform while it is outside. Initial core radius 0.08, core variance r0^2 "
          "+ 4t/Re; pressure in closed form with the exponential integral E_1."))


# --- S3: Kelvin mode (Craik-Criminale) in plane Couette — Orr burst ---------------------
def _kelvin(xp, X, t, Re, kx, ky0, kz, S, v0, Gth):
    """Single sheared plane wave in u_b = (S y,0[,0]); returns perturbation amplitudes and phase."""
    nu = 1.0 / Re
    ky = ky0 - S * kx * t
    a2 = kx * kx + kz * kz
    a = np.sqrt(a2)
    Ksq = a2 + ky * ky
    K0sq = a2 + ky0 * ky0
    IK = a2 * t + (ky0 ** 3 - ky ** 3) / (3.0 * S * kx)
    E = xp.exp(-nu * IK)
    c = S * kx
    J = (np.arctan(ky0 / a) - xp.arctan(ky / a)) / (a * c)
    vh = v0 * K0sq / Ksq * E
    c1 = -ky * vh
    c2 = -kz * S * K0sq * v0 * J * E
    uh = (kx * c1 + kz * c2) / a2
    wh = (kz * c1 - kx * c2) / a2
    ph = 2.0 * S * kx * vh / Ksq           # p' = -ph sin(Phi)
    thh = -Gth * v0 * K0sq * J * E          # Pr = 1
    if len(X) == 2:
        Phi = kx * X[0] + ky * X[1]
    else:
        Phi = kx * X[0] + ky * X[1] + kz * X[2]
    return uh, vh, wh, ph, thh, Phi


def _s3_fields(xp, X, t, Re):
    x, y = X
    S, Gth = 1.0, 1.0
    uh, vh, wh, ph, thh, Phi = _kelvin(xp, X, t, Re, kx=2.0, ky0=16.0, kz=0.0, S=S, v0=0.4 / 65.0, Gth=Gth)
    cP = xp.cos(Phi); sP = xp.sin(Phi)
    return dict(u=S * y + uh * cP, v=vh * cP, p=-ph * sP, th=Gth * y + thh * cP)


register(Case(
    key="S3_kelvin_orr_burst",
    title="Kelvin wave (Craik-Criminale) in plane Couette flow: Orr burst and thermal burst",
    dim=2,
    kind="exact", family="shear transients", domain=[(0.0, PI), (-1.0, 1.0)], T=20.0,
    re_list=re_grid(1000.0, 2 ** 0.5), Pr=1.0, fields=_s3_fields, fd_hx=2e-5, fd_ht=1e-4,
    notes="Single sheared plane wave k(t) = (2, 16 - 2t): tilted upright by the shear (Orr burst, v amplified "
          "65 times at t* = 8), then sheared into thin layers and damped; the burst of v stirs the mean "
          "temperature gradient G = 1 into a thermal burst (closed form for Pr = 1, arctan). A single mode does "
          "not interact with itself, so this solves the full nonlinear equations (Craik & Criminale 1986)."))


# --- P3: internal gravity waves, exact nonlinear Boussinesq ----------------------------
_P3 = dict(N2=4.0, Pr=7.0, modes=[(1, 1.0, 0.0), (2, 0.6, 1.3), (3, 0.4, 2.5)])


def _p3_coeffs(Re):
    nu = 1.0 / Re; ka = 1.0 / (Re * _P3["Pr"]); N2 = _P3["N2"]; out = []
    for j, A, ph in _P3["modes"]:
        kx = ky = float(j); Ksq = kx * kx + ky * ky; K = np.sqrt(Ksq)
        M = np.array([[-nu * Ksq, 1j * kx / Ksq], [1j * kx * N2, -ka * Ksq]], dtype=complex)
        lam, V = np.linalg.eig(M)
        w0 = kx * np.sqrt(N2) / K
        psi0 = A / K
        b0 = -(w0 * Ksq / kx) * psi0          # inviscid eigenvector, lambda = -i w0
        cvec = np.linalg.solve(V, np.array([psi0, b0], dtype=complex))
        out.append((kx, ky, Ksq, lam, V, cvec, ph))
    return out


def _p3_fields(xp, X, t, Re):
    x, y = X
    u = 0.0 * (x + y + t); v = u.copy(); b = u.copy(); p = u.copy()
    for kx, ky, Ksq, lam, V, cvec, ph in _p3_coeffs(Re):
        e1 = np.exp(lam[0] * t); e2 = np.exp(lam[1] * t)
        psi = cvec[0] * V[0, 0] * e1 + cvec[1] * V[0, 1] * e2
        bh = cvec[0] * V[1, 0] * e1 + cvec[1] * V[1, 1] * e2
        E = np.exp(1j * (kx * x + ky * y + ph))
        u = u + np.real(1j * ky * psi * E)
        v = v + np.real(-1j * kx * psi * E)
        b = b + np.real(bh * E)
        p = p + np.real(-1j * ky * bh / Ksq * E)
    return dict(u=u, v=v, p=p, th=b)


register(Case(
    key="P3_internal_gravity_wave",
    title="Internal gravity waves in a stratified fluid (exact nonlinear Boussinesq solution)",
    dim=2,
    kind="exact", family="periodic or pulsating forcing", domain=[(0.0, TWO_PI), (0.0, TWO_PI)], T=40.0,
    re_list=re_grid(100.0, 2 ** 0.5), Pr=7.0, fields=_p3_fields, Ri=1.0, N2=4.0,
    fd_hx=1e-4, fd_ht=1e-4,
    notes="Three internal waves with parallel wave vectors k_j = j(1, 1): every field depends on k.x only and u "
          "is normal to k, so the advective terms vanish and the superposition solves the full nonlinear "
          "Boussinesq equations; th is the buoyancy perturbation (background stratification N^2 = 4) and enters "
          "the momentum equation as +th e_y. One natural frequency sqrt(2) with viscous and thermal decay."))


# =============================================================================
# Manufactured transients in 2D (f and q from autograd of the closed form)
# =============================================================================
_O2 = dict(gam=1.5, d0=0.9, taum=1.5, r0=0.15, Pr=1.0, T=30.0)


def _o2_kin(xp, t, Re, re_list):
    c = _O2
    ell = (np.log(Re) - np.log(re_list[0])) / (np.log(re_list[-1]) - np.log(re_list[0]))
    tm = c["T"] * (0.35 + 0.3 * ell)
    d = c["d0"] * xp.sqrt(0.5 * (1.0 - xp.tanh((t - tm) / c["taum"])))
    W0 = c["gam"] / (PI * c["d0"] ** 2)
    phi = W0 * (1.75 * t + 0.75 * c["taum"] * (xp.logcosh((t - tm) / c["taum"])
                                               - float(np.log(np.cosh(tm / c["taum"])))))
    return d, phi


def _o2_fields(xp, X, t, Re):
    x, y = X
    c = _O2
    d, phi = _o2_kin(xp, t, Re, CASES["O2_mms_vortex_merger"].re_list)
    s = c["r0"] ** 2 + 4.0 * t / Re
    sT = c["r0"] ** 2 + 4.0 * t / (Re * c["Pr"])
    u = 0.0 * (x + y + t); v = 0.0 * u; p = 0.0 * u; th = 0.0 * u
    for sgn in (1.0, -1.0):
        xc = sgn * 0.5 * d * xp.cos(phi); yc = sgn * 0.5 * d * xp.sin(phi)
        dx = x - xc; dy = y - yc
        uu, vv = lo_vel(xp, dx, dy, s, c["gam"])
        u = u + uu; v = v + vv
        p = p + lo_pres(xp, dx, dy, s, c["gam"])
        th = th + (c["r0"] ** 2 / sT) * xp.exp(-(dx * dx + dy * dy) / sT)
    return dict(u=u, v=v, p=p, th=th)


register(Case(
    key="O2_mms_vortex_merger",
    title="Merger of a co-rotating vortex pair with heat cores (manufactured, merger time shifts with Re)",
    dim=2, kind="mms",
    family="onset or merger", domain=[(-PI, PI), (-PI, PI)], T=30.0,
    re_list=re_grid(200.0, 2 ** 0.5), Pr=1.0, fields=_o2_fields, fd_hx=5e-5, fd_ht=1e-4,
    notes="Two Lamb-Oseen vortices co-rotate and merge smoothly into one vortex of circulation 2 Gam at t_m(Re) "
          "= T (0.35 + 0.3 ell); core variance r0^2 + 4t/Re; the pressure is the sum of the two cyclostrophic "
          "pressures; f and q from autograd."))

_O1 = dict(Uc=0.8, k=2.0, d0=0.2, sinv=0.35, Rec=40.0, A0=2e-3, As=0.45, Pr=1.0)


def _o1_fields(xp, X, t, Re):
    x, y = X
    c = _O1
    sig = c["sinv"] * (1.0 - c["Rec"] / Re)
    eg = xp.exp(2.0 * sig * t)
    A = c["A0"] * xp.exp(sig * t) / xp.sqrt(1.0 + (c["A0"] / c["As"]) ** 2 * (eg - 1.0))
    r = A / c["As"]
    dl = xp.sqrt(c["d0"] ** 2 + 2.0 * t / Re)
    dT = xp.sqrt(c["d0"] ** 2 + 2.0 * t / (Re * c["Pr"]))
    k = c["k"]; xi = x - c["Uc"] * t
    sh2 = xp.sech2(y / dl); tn = xp.tanh(y / dl)
    m1 = xp.cos(k * xi) + 0.35 * r * xp.cos(2 * k * xi + 0.5)
    m2 = xp.sin(k * xi) + 0.7 * r * xp.sin(2 * k * xi + 0.5)
    up = A * (-2.0 * sh2 * tn / dl) * m1
    vp = A * sh2 * k * m2
    u = c["Uc"] + tn + up
    p = -0.5 * (up * up + vp * vp)
    th = xp.tanh(y / dT) + 0.6 * r * xp.sech2(y / dT) * xp.sin(k * xi - 0.4)
    return dict(u=u, v=vp, p=p, th=th)


register(Case(
    key="O1_mms_kh_rollup",
    title="Kelvin-Helmholtz roll-up of a shear layer with a thermal mixing layer (manufactured, Landau saturation)",
    dim=2,
    kind="mms", family="onset or merger", domain=[(0.0, TWO_PI), (-2.0, 2.0)], T=36.0,
    re_list=re_grid(100.0, 2 ** 0.5), Pr=1.0, fields=_o1_fields, fd_hx=5e-5, fd_ht=1e-4,
    notes="tanh shear layer plus the perturbation stream function A(t) sech^2(y/delta) cos(k (x - Uc t)); A(t) "
          "solves the Landau equation in closed form with growth rate sig(Re) = 0.35 (1 - 40/Re), so the onset "
          "moves earlier with Re (t about 15-24); after roll-up the pattern passes fixed points at the "
          "frequency k Uc = 1."))

_O5 = dict(A0=1e-3, Asat=0.25, c2=0.3, Pr=1.0)


def _o5_fields(xp, X, t, Re):
    x, y = X
    c = _O5; Pr = c["Pr"]
    k = PI / np.sqrt(2.0); Ksq = k * k + PI * PI
    nu = 1.0 / Re; ka = 1.0 / (Re * Pr)
    sig = -0.5 * (nu + ka) * Ksq + np.sqrt((0.5 * (nu - ka) * Ksq) ** 2 + k * k / Ksq)
    Rec = Ksq ** 1.5 / k
    As = c["Asat"] * np.sqrt(max(1e-6, 1.0 - (Rec / Re) ** 2))
    eg = xp.exp(2.0 * sig * t)
    A = c["A0"] * xp.exp(sig * t) / xp.sqrt(1.0 + (c["A0"] / As) ** 2 * (eg - 1.0))
    r = A / As
    B = -k * A / (sig + ka * Ksq)
    sy, cy = xp.sin(PI * y), xp.cos(PI * y)
    s2y, c2y = xp.sin(2 * PI * y), xp.cos(2 * PI * y)
    u = A * (PI * cy * xp.sin(k * x) + c["c2"] * r * r * 2 * PI * c2y * xp.sin(2 * k * x))
    v = -A * (k * sy * xp.cos(k * x) + c["c2"] * r * r * 2 * k * s2y * xp.cos(2 * k * x))
    Nu = max(1.0, (Re / Rec) ** 0.6)
    dl = 0.5 / Nu
    bl = 0.5 + 0.5 * (xp.exp(-y / dl) - xp.exp(-(1.0 - y) / dl)) / (1.0 - np.exp(-1.0 / dl))
    w = 0.8 * r * r
    th = (1.0 - y) * (1.0 - w) + w * bl + B * sy * xp.cos(k * x) + 0.5 * B * r * s2y * xp.cos(2 * k * x)
    p = (y - 0.5 * y * y) - 0.5 * (u * u + v * v)
    return dict(u=u, v=v, p=p, th=th)


register(Case(
    key="O5_mms_rb_onset",
    title="Onset of Rayleigh-Benard convection (manufactured, two-way Boussinesq coupling, exact linear growth rate)",
    dim=2,
    kind="mms", family="onset or merger", domain=[(0.0, 2.0 * np.sqrt(2.0)), (0.0, 1.0)], T=40.0,
    re_list=re_grid(40.0, 2 ** 0.5), Pr=1.0, fields=_o5_fields, Ri=1.0, fd_hx=5e-5, fd_ht=1e-4,
    notes="Free-slip Rayleigh-Benard cell: growth rate sig(Re) from the exact root of the linear stability "
          "problem (Ra_c = 657.5), Landau saturation; after saturation the mean temperature forms boundary "
          "layers of thickness 0.5/Nu and harmonic plumes. Re is the free-fall Reynolds number sqrt(Ra/Pr); the "
          "onset time (t about 10-25) varies with Re."))


# =============================================================================
# Advection-dominated heat transport
# =============================================================================
_O3 = dict(W0=TWO_PI / 8.0, ts=18.0, taus=1.0, s0=0.06 ** 2, Pr=7.0,
           hills=[(0.3, 0.0, 1.0), (0.55, 2.0 * PI / 3.0, 0.8), (0.78, 4.0 * PI / 3.0, 0.6)])


def _o3_omega(xp, t):
    c = _O3
    z = (t - c["ts"]) / c["taus"]
    W = c["W0"] * (2.0 + xp.tanh(z))
    dW = c["W0"] * xp.sech2(z) / c["taus"]
    Ph = c["W0"] * (2.0 * t + c["taus"] * (xp.logcosh(z) - float(np.log(np.cosh(c["ts"] / c["taus"])))))
    return W, dW, Ph


def _o3_fields(xp, X, t, Re):
    x, y = X
    c = _O3
    W, _, Ph = _o3_omega(xp, t)
    s = c["s0"] + 2.0 * t / (Re * c["Pr"])
    th = 0.0 * (x + y + t)
    for r0, a0, amp in c["hills"]:
        xc = r0 * xp.cos(a0 + Ph); yc = r0 * xp.sin(a0 + Ph)
        th = th + amp * (c["s0"] / s) * xp.exp(-((x - xc) ** 2 + (y - yc) ** 2) / (2.0 * s))
    return dict(u=-W * y, v=W * x, p=0.5 * W * W * (x * x + y * y), th=th)


def _o3_forcing(X, t, Re):
    x, y = X
    _, dW, _ = _o3_omega(NPX, t)
    return dict(fx=-dW * y, fy=dW * x, q=0.0 * (x + y + t))


register(Case(
    key="O3_rotating_hills_spinup",
    title="Solid-body spin-up carrying three sharp hot spots that rotate and diffuse (high Peclet number)",
    dim=2,
    kind="exact", family="onset or merger", domain=[(-1.0, 1.0), (-1.0, 1.0)], T=30.0,
    re_list=re_grid(100.0, 2 ** 0.5), Pr=7.0, fields=_o3_fields, forcing=_o3_forcing,
    fd_hx=2e-5, fd_ht=1e-4,
    notes="u = Omega(t) (-y, x); the rotation rate rises from W0 to 3 W0 at t = 18 (torque body force Omega'(t) "
          "(-y, x) in closed form). Three Gaussian hot spots (initial sigma 0.06) stay isotropic under "
          "solid-body rotation, an exact advection-diffusion solution (Molenkamp type); Pe = Re Pr = 700-11200."))

_S6 = dict(S=1.0, s0=0.12 ** 2, Pr=1.0, Lx=2.0,
           blobs=[(-0.5, 0.45, 1.0), (0.3, -0.35, 0.8), (0.0, 0.1, 0.6)])


def _s6_fields(xp, X, t, Re):
    x, y = X
    c = _S6; S = c["S"]; s0 = c["s0"]; ka = 1.0 / (Re * c["Pr"])
    Syy = s0 + 2.0 * ka * t
    Sxy = S * (s0 * t + ka * t * t)
    Sxx = s0 + 2.0 * ka * t + S * S * (s0 * t * t + (2.0 / 3.0) * ka * t ** 3)
    det = Sxx * Syy - Sxy * Sxy
    amp0 = s0 / xp.sqrt(det)
    th = 0.0 * (x + y + t)
    for x0, y0, a in c["blobs"]:
        xc = x0 + S * y0 * t
        if isinstance(xc, np.ndarray) or isinstance(xc, float):
            xc = (np.asarray(xc) + 1.0) % c["Lx"] - 1.0
        else:
            xc = torch.remainder(xc + 1.0, c["Lx"]) - 1.0
        dy = y - y0
        for n in range(-14, 15):
            dx = x - xc - n * c["Lx"]
            Q = (Syy * dx * dx - 2.0 * Sxy * dx * dy + Sxx * dy * dy) / det
            th = th + a * amp0 * xp.exp(-0.5 * Q)
    z = 0.0 * (x + y + t)
    return dict(u=S * y + z, v=z, p=z, th=th)


register(Case(
    key="S6_couette_filaments",
    title="Hot spots stretched into filaments by plane Couette shear (exact covariance solution)",
    dim=2,
    kind="exact", family="shear transients", domain=[(-1.0, 1.0), (-1.0, 1.0)], T=20.0,
    re_list=re_grid(250.0, 2 ** 0.5), Pr=1.0, fields=_s6_fields, fd_hx=2e-5, fd_ht=1e-4,
    notes="u = (S y, 0) is an exact unforced solution; a Gaussian hot spot stays Gaussian in a linear flow, "
          "with covariance Sigma' = A Sigma + Sigma A^T + 2 kappa I (polynomial closed form). The spots are "
          "sheared into ever thinner filaments whose gradients grow until diffusion cuts them off (at a time ~ "
          "Pe^{1/3}). Periodic images in x."))


# =============================================================================
# Three-dimensional flows
# =============================================================================
_T6 = dict(k=2.0, A=1.0, B=0.8, C=0.6, Pr=0.7, T=24.0)
_T6_E = np.array([1.0, 0.6, 0.35]) / np.linalg.norm([1.0, 0.6, 0.35])


def _t6_fields(xp, X, t, Re):
    x, y, z = X
    c = _T6; k = c["k"]
    S, dS, _ = chirp_sweep(t, 0.5, 0.3, 2.0, c["T"], xp)
    e = _T6_E
    xi, et, ze = x - e[0] * S, y - e[1] * S, z - e[2] * S
    D = xp.exp(-k * k * t / Re)
    wu = D * (c["A"] * xp.sin(k * ze) + c["C"] * xp.cos(k * et))
    wv = D * (c["B"] * xp.sin(k * xi) + c["A"] * xp.cos(k * ze))
    ww = D * (c["C"] * xp.sin(k * et) + c["B"] * xp.cos(k * xi))
    p = -0.5 * (wu * wu + wv * wv + ww * ww)
    th = xp.exp(-k * k * t / (Re * c["Pr"])) * xp.sin(k * xi + 0.3) * xp.sin(k * et) * xp.cos(k * ze - 0.5)
    return dict(u=e[0] * dS + wu, v=e[1] * dS + wv, w=e[2] * dS + ww, p=p, th=th)


register(Case(
    key="T6_abc_chirp_sweep_3d",
    title="3D ABC (Beltrami) flow swept at a chirped frequency (manufactured temperature)",
    dim=3,
    kind="exact-u/mms", family="bulk translation", domain=[(0.0, TWO_PI)] * 3, T=24.0,
    re_list=re_grid(25.0, 2 ** 0.5), Pr=0.7, fields=_t6_fields, fd_hx=1e-4, fd_ht=1e-4,
    notes="Beltrami field: curl w = k w, so (w.grad) w = grad |w|^2 / 2 and p = -|w|^2 / 2 is exact; the sweep "
          "frequency rises from 0.3 to 2.0. Velocity and pressure exact (body force X''(t)); heat source q from "
          "autograd."))

_T3 = dict(a=0.75 * PI, d=1.5 * PI, Pr=1.0,
           times=[3.0, 7.5, 9.0, 14.5, 17.0], taus=[0.3, 0.25, 0.4, 0.2, 0.35],
           disp=[(0.3, -0.2, 0.15), (-0.25, 0.3, 0.1), (0.2, 0.15, -0.3), (-0.3, -0.1, 0.25), (0.15, 0.25, -0.2)])


def _es(xp, x, y, z, a, d):
    u = -a * (xp.exp(a * x) * xp.sin(a * y + d * z) + xp.exp(a * z) * xp.cos(a * x + d * y))
    v = -a * (xp.exp(a * y) * xp.sin(a * z + d * x) + xp.exp(a * x) * xp.cos(a * y + d * z))
    w = -a * (xp.exp(a * z) * xp.sin(a * x + d * y) + xp.exp(a * y) * xp.cos(a * z + d * x))
    p = -0.5 * a * a * (xp.exp(2 * a * x) + xp.exp(2 * a * y) + xp.exp(2 * a * z)
                        + 2 * xp.sin(a * x + d * y) * xp.cos(a * z + d * x) * xp.exp(a * (y + z))
                        + 2 * xp.sin(a * y + d * z) * xp.cos(a * x + d * y) * xp.exp(a * (z + x))
                        + 2 * xp.sin(a * z + d * x) * xp.cos(a * y + d * z) * xp.exp(a * (x + y)))
    return u, v, w, p


def _t3_fields(xp, X, t, Re):
    x, y, z = X
    c = _T3; a, d = c["a"], c["d"]
    (Sx, Sy, Sz), (dSx, dSy, dSz), _ = jerk_sweep(t, c["times"], c["taus"], c["disp"], xp)
    cn = 1.0 / (2.0 * a * np.exp(a))
    D = xp.exp(-d * d * t / Re)
    u, v, w, p = _es(xp, x - Sx, y - Sy, z - Sz, a, d)
    th = (xp.exp(-d * d * t / (Re * c["Pr"])) * xp.exp(0.5 * a * (x - Sx) - 0.5 * a)
          * xp.cos(a * (y - Sy) + d * (z - Sz)))
    return dict(u=dSx + cn * D * u, v=dSy + cn * D * v, w=dSz + cn * D * w, p=cn * cn * D * D * p, th=th)


def _t3_forcing(X, t, Re):
    x, y, z = X
    c = _T3
    _, _, (a1, a2, a3) = jerk_sweep(t, c["times"], c["taus"], c["disp"], NPX)
    zz = 0.0 * (x + y + z)
    return dict(fx=a1 + zz, fy=a2 + zz, fz=a3 + zz, q=None)


register(Case(
    key="T3_ethier_steinman_jerks_3d",
    title="3D Ethier-Steinman flow displaced by irregular jerks (manufactured temperature)",
    dim=3,
    kind="exact-u/mms", family="bulk translation", domain=[(-1.0, 1.0)] * 3, T=20.0,
    re_list=re_grid(120.0, 2 ** 0.5), Pr=1.0, fields=_t3_fields, forcing=_t3_forcing,
    fd_hx=5e-5, fd_ht=5e-5,
    notes="The classical unsteady 3D exact solution (a = 3 pi/4, d = 3 pi/2; e^{a x} gives a tenfold amplitude "
          "contrast and strong gradients), displaced by five jerks. Velocity and pressure exact (body force "
          "X''(t)); temperature manufactured."))

_P5 = dict(g0=0.05, g1=0.8, W=TWO_PI / 5.0, g2=0.7, W2=1.18 * TWO_PI / 5.0, gam=1.5, s0=0.02, sT0=0.03, Pr=1.0, nb=24)


_P5_CACHE: dict = {}


def _p5_GI(t):
    """G(t) and I(t) = int_0^t e^{G} (independent of the diffusivity), double Jacobi-Anger series.

    e^{a t} = e^{g0 t} e^{i n W t} e^{i m W2 t}, so the double sum is one matrix product per chunk of
    distinct times.  Memoised on the time array: the velocity and heat cores and the spatial
    finite-difference stencils all share the same t."""
    t = np.asarray(t, np.float64)
    key = (t.shape, hashlib.blake2b(t.tobytes(), digest_size=16).digest())
    if key in _P5_CACHE:
        return _P5_CACHE[key]
    c = _P5
    b1, b2 = c["g1"] / c["W"], c["g2"] / c["W2"]
    G = c["g0"] * t + b1 * np.sin(c["W"] * t) + b2 * np.sin(c["W2"] * t)
    k = np.arange(-c["nb"], c["nb"] + 1)
    c1 = np.array([sps.iv(abs(n), b1) * (-1j) ** int(n) for n in k])
    c2 = np.array([sps.iv(abs(m), b2) * (-1j) ** int(m) for m in k])
    coef = np.outer(c1, c2)
    a = c["g0"] + 1j * (k[:, None] * c["W"] + k[None, :] * c["W2"])
    C = np.where(np.abs(coef) < 1e-18, 0.0, coef / a)                        # [n, m]
    tu, inv = np.unique(np.ravel(t), return_inverse=True)
    I = np.empty(tu.shape)
    kk = k.astype(np.float64)[:, None]
    for i in range(0, tu.size, 4096):
        tc = tu[i:i + 4096][None, :]
        En = np.exp(1j * c["W"] * kk * tc); Em = np.exp(1j * c["W2"] * kk * tc)
        I[i:i + 4096] = np.real(np.exp(c["g0"] * tc[0]) * np.sum(En * (C @ Em), 0) - C.sum())
    I = I[inv].reshape(t.shape)
    if len(_P5_CACHE) >= 8:
        _P5_CACHE.clear()
    _P5_CACHE[key] = (G, I)
    return G, I


def _p5_series(t, diff, s0):
    """s(t) = e^{-G}(s0 + 4 diff int_0^t e^{G})."""
    G, I = _p5_GI(t)
    return np.exp(-G) * (s0 + 4.0 * diff * I), G


def _p5_fields(xp, X, t, Re):
    x, y, z = X
    c = _P5; Pr = c["Pr"]
    gam_t = c["g0"] + c["g1"] * np.cos(c["W"] * t) + c["g2"] * np.cos(c["W2"] * t)
    dgam = -c["g1"] * c["W"] * np.sin(c["W"] * t) - c["g2"] * c["W2"] * np.sin(c["W2"] * t)
    s, G = _p5_series(t, 1.0 / Re, c["s0"])
    sT, _ = _p5_series(t, 1.0 / (Re * Pr), c["sT0"])
    uw, vw = lo_vel(xp, x, y, s, c["gam"])
    u = -0.5 * gam_t * x + uw
    v = -0.5 * gam_t * y + vw
    w = gam_t * z
    p = (dgam / 4.0) * (x * x + y * y - 2.0 * z * z) - (gam_t ** 2 / 8.0) * (x * x + y * y + 4.0 * z * z) \
        + lo_pres(xp, x, y, s, c["gam"])
    A = (c["sT0"] / sT) * np.exp(-G)
    th = A * xp.exp(-(x * x + y * y) / sT)
    return dict(u=u, v=v, w=w, p=p, th=th + 0.0 * z)


register(Case(
    key="P5_burgers_breathing_3d",
    title="Breathing Burgers vortex with a heat core under oscillating axial strain",
    dim=3, kind="exact",
    family="periodic or pulsating forcing", domain=[(-1.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)], T=30.0,
    re_list=re_grid(400.0, 2 ** 0.5), Pr=1.0, fields=_p5_fields, fd_hx=2e-5, fd_ht=1e-4,
    notes="u_r = -gam(t) r / 2, u_z = gam(t) z, gam = 0.05 + 0.8 cos(W t) + 0.7 cos(1.18 W t) (a two-frequency "
          "beat of the compression); the core variance obeys s' = 4 nu - gam s, solved in closed form by a "
          "double Jacobi-Anger series (modified Bessel I_n); the heat core likewise, with u.grad th nonzero "
          "(radial inflow). The core contracts sharply during the strong compression beats."))

_P2 = dict(w0=TWO_PI / 8.0, nh=6, Kp=0.8, sp=0.45, tp=2.0, G0=4.0, Pr=2.0,
           Wm=[TWO_PI / 13.0, TWO_PI / 5.5], Am=[0.5, 0.3])


def _p2_fields(xp, X, t, Re):
    x, y, z = X
    c = _P2; Pr = c["Pr"]
    r = np.sqrt(x * x + y * y)
    K0 = 4.0 / Re; Gam = c["G0"] / (Re * Pr)
    uz = (K0 * Re / 4.0) * (1.0 - r * r) + 0.0 * t
    Kt = K0 + 0.0 * t
    phi = c["G0"] * (3.0 / 16.0 - r * r / 4.0 + r ** 4 / 16.0) + 0.0 * t
    for n in range(1, c["nh"] + 1):
        w = n * c["w0"]
        Kn = c["Kp"] * np.exp(-0.5 * (n * c["sp"]) ** 2) * np.exp(-1j * w * c["tp"])
        be = np.sqrt(1j * w * Re); bT = np.sqrt(1j * w * Re * Pr)
        I0b = sps.iv(0, be); I0T = sps.iv(0, bT)
        e = np.exp(1j * w * t)
        uz = uz + np.real(Kn / (1j * w) * (1.0 - sps.iv(0, be * r) / I0b) * e)
        Kt = Kt + np.real(Kn * e)
        A0 = Gam * Kn / (1j * w) ** 2
        C = -Gam * Kn / ((1j * w) ** 2 * (1.0 - 1.0 / Pr) * I0b)
        D = -(A0 + C * I0b) / I0T
        phi = phi + np.real((A0 + C * sps.iv(0, be * r) + D * sps.iv(0, bT * r)) * e)
    for Wm, Am in zip(c["Wm"], c["Am"]):
        mu = np.sqrt(1j * Wm * Re * Pr)
        phi = phi + np.real(Am * sps.iv(0, mu * r) / sps.iv(0, mu) * np.exp(1j * Wm * t))
    zz = 0.0 * (x + y + z + t)
    return dict(u=zz, v=zz, w=uz + zz, p=-(z - 1.0) * Kt + zz, th=-Gam * (z - 1.0) + phi + zz)


register(Case(
    key="P2_womersley_pipe_heat_3d",
    title="3D pulsatile pipe flow (Womersley, Bessel closed form) with heat transfer",
    dim=3, kind="exact",
    family="periodic or pulsating forcing", domain=[(-1.0, 1.0), (-1.0, 1.0), (0.0, 2.0)], T=40.0,
    re_list=re_grid(8.0, 2 ** 0.625), Pr=2.0, fields=_p2_fields,
    mask=lambda X: X[0] ** 2 + X[1] ** 2 <= 1.0, fd_hx=5e-5, fd_ht=2e-4,
    notes="Circular pipe (sampled through a mask); the systolic pulse waveform of P1, in closed form with I0 "
          "Bessel functions of complex argument; temperature -Gam z + phi(r, t)."))


def _s2_fields(xp, X, t, Re):
    x, y, z = X
    S, Gth = 1.0, 1.0
    uh, vh, wh, ph, thh, Phi = _kelvin(xp, X, t, Re, kx=1.0, ky0=8.0, kz=2.0, S=S, v0=0.006, Gth=Gth)
    cP = xp.cos(Phi); sP = xp.sin(Phi)
    return dict(u=S * y + uh * cP, v=vh * cP, w=wh * cP, p=-ph * sP, th=Gth * y + thh * cP)


register(Case(
    key="S2_kelvin_liftup_3d",
    title="3D Kelvin wave: Orr burst, lift-up streaks and thermal streaks",
    dim=3, kind="exact",
    family="shear transients", domain=[(0.0, TWO_PI), (-1.0, 1.0), (0.0, PI)], T=20.0,
    re_list=re_grid(500.0, 2 ** 0.5), Pr=1.0, fields=_s2_fields, fd_hx=2e-5, fd_ht=1e-4,
    notes="k(t) = (1, 8 - t, 2): Orr amplification of v by 13.8 times (t* = 8); the wall-normal vorticity grows "
          "algebraically by lift-up (closed form, arctan) into streamwise streaks, and the mean temperature "
          "gradient is stirred into thermal streaks. An exact nonlinear solution of Craik-Criminale type."))
