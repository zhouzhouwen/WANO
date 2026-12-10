"""Ten of the 29 benchmark flows: long horizons with temporally localised, high-gradient events.

I5, I6 and I7: forcing pulses and strain episodes that switch the pattern; S1, S4 and S5: shear jerks; I3, I2 and I1:
aperiodic versions of P1, P4 and P2 (same physics, domain and Re range, irregular events instead of periodic
forcing); I4: I5 with the same pulses evenly spaced. Each flow stores its events in extra['events'] as (t_centre,
duration, label).
"""
from __future__ import annotations

import numpy as np
import scipy.special as sps

from .base import NPX, PI, TWO_PI, Case, re_grid, register
from .closed_form import lo_pres, lo_vel


def _case(**kw) -> Case:
    events = kw.pop("events", [])
    kw.setdefault("extra", {})["events"] = events
    return Case(**kw)


def _z(*a):
    s = 0.0
    for x in a:
        s = s + x
    return 0.0 * s


class StepHistory:
    """Strain history Sigma(t) = sum_j b_j (1 + tanh((t - t_j)/tau))/2 - Sigma_raw(0)  (common tau), with
    S = Sigma', S' and the closed-form integrals Q1 = int_0^t Sigma, Q2 = int_0^t Sigma^2.
    Cross terms use tanh(a) tanh(b) = 1 - (tanh a - tanh b) coth(a - b), a - b = (t_j - t_i)/tau = const."""

    def __init__(self, times, b, tau):
        self.t = np.asarray(times, float); self.b = np.asarray(b, float); self.tau = float(tau)
        d = np.abs(self.t[:, None] - self.t[None, :])[~np.eye(self.t.size, dtype=bool)]
        assert d.size == 0 or d.min() >= 2.0 * tau, "steps must be separated by >= 2 tau"
        self.sig0 = float(np.sum(self.b * 0.5 * (1.0 + np.tanh(-self.t / self.tau))))

    def _raw(self, xp, t):
        out = 0.0 * t
        for tj, bj in zip(self.t, self.b):
            out = out + bj * 0.5 * (1.0 + xp.tanh((t - tj) / self.tau))
        return out

    def Sigma(self, xp, t):
        return self._raw(xp, t) - self.sig0

    def S(self, xp, t):
        out = 0.0 * t
        for tj, bj in zip(self.t, self.b):
            out = out + bj * xp.sech2((t - tj) / self.tau) / (2.0 * self.tau)
        return out

    def dS(self, xp, t):
        out = 0.0 * t
        for tj, bj in zip(self.t, self.b):
            a = (t - tj) / self.tau
            out = out - bj * xp.sech2(a) * xp.tanh(a) / self.tau ** 2
        return out

    def _G1(self, xp, t):          # antiderivative of the raw sum  sum_j b_j T_j
        out = 0.0 * t
        for tj, bj in zip(self.t, self.b):
            out = out + bj * 0.5 * (t + self.tau * xp.logcosh((t - tj) / self.tau))
        return out

    def _G2(self, xp, t):          # antiderivative of (sum_j b_j T_j)^2
        tau = self.tau; out = 0.0 * t
        n = self.t.size
        for i in range(n):
            ai = (t - self.t[i]) / tau
            for j in range(n):
                bij = self.b[i] * self.b[j]
                if i == j:
                    # int (1+th)^2/4 = int (2 + 2 th - sech^2)/4
                    out = out + bij * 0.25 * (2.0 * t + 2.0 * tau * xp.logcosh(ai) - tau * xp.tanh(ai))
                else:
                    aj = (t - self.t[j]) / tau
                    cth = 1.0 / np.tanh((self.t[j] - self.t[i]) / tau)
                    out = out + bij * 0.25 * (2.0 * t + (1.0 - cth) * tau * xp.logcosh(ai)
                                              + (1.0 + cth) * tau * xp.logcosh(aj))
        return out

    def Q1(self, xp, t):
        # int_0^t (raw - sig0) = G1(t) - G1(0) - sig0 t
        return self._G1(xp, t) - float(self._G1(NPX, np.float64(0.0))) - self.sig0 * t

    def Q2(self, xp, t):
        # int_0^t (raw - sig0)^2 = [G2] - 2 sig0 [G1] + sig0^2 t
        G20 = float(self._G2(NPX, np.float64(0.0))); G10 = float(self._G1(NPX, np.float64(0.0)))
        return (self._G2(xp, t) - G20) - 2.0 * self.sig0 * (self._G1(xp, t) - G10) + self.sig0 ** 2 * t


# =============================================================================
# I7 — 3D Burgers vortex under impulsive stretching / compression episodes (exact)
# =============================================================================
# E(t) = 1 + sum_j a_j (1 + tanh((t-t_j)/tau_j)),  gamma = E'/E  (axial strain rate),
# G = int gamma = log(E/E(0)),  int_0^t e^G = I(t)/E(0),  I = int_0^t E  (closed form, log cosh).
# Lamb-Oseen core in unsteady strain: s' = 4 nu - gamma s  ->  s = (E(0) s0 + 4 nu I)/E.
# Thermal core: th = A exp(-r^2/sT), sT = (E(0) sT0 + 4 kappa I)/E, A = E(0) sT0/(E(0) sT0 + 4 kappa I).
_I7 = dict(gam=1.5, s0=0.03, sT0=0.045, Pr=1.0,
           tj=[4.0, 5.2, 6.0, 20.0, 31.0, 32.0], tau=[0.30, 0.12, 0.25, 0.60, 0.10, 0.20],
           ratio=[2.0, 1.6, 0.6, 0.5, 2.5, 1.5])
_lv = np.cumprod([1.0] + _I7["ratio"])
_I7["a"] = list(0.5 * np.diff(_lv))
_I7["E0"] = float(1.0 + sum(a * (1.0 + np.tanh(-tj / ta)) for a, tj, ta in zip(_I7["a"], _I7["tj"], _I7["tau"])))


def _i7_E(xp, t):
    c = _I7
    E = 1.0 + 0.0 * t; dE = 0.0 * t; ddE = 0.0 * t; I = 1.0 * t
    for a, tj, ta in zip(c["a"], c["tj"], c["tau"]):
        z = (t - tj) / ta
        th = xp.tanh(z); s2 = xp.sech2(z)
        E = E + a * (1.0 + th)
        dE = dE + a * s2 / ta
        ddE = ddE - 2.0 * a * s2 * th / ta ** 2
        I = I + a * (t + ta * (xp.logcosh(z) - float(np.logaddexp(tj / ta, -tj / ta) - np.log(2.0))))
    return E, dE, ddE, I


def _i7_fields(xp, X, t, Re):
    x, y, z = X
    c = _I7; E0 = c["E0"]
    nu = 1.0 / Re; ka = 1.0 / (Re * c["Pr"])
    E, dE, ddE, I = _i7_E(xp, t)
    g = dE / E
    dg = ddE / E - g * g
    s = (E0 * c["s0"] + 4.0 * nu * I) / E
    sT = (E0 * c["sT0"] + 4.0 * ka * I) / E
    A = E0 * c["sT0"] / (E0 * c["sT0"] + 4.0 * ka * I)
    uw, vw = lo_vel(xp, x, y, s, c["gam"])
    u = -0.5 * g * x + uw
    v = -0.5 * g * y + vw
    w = g * z
    p = (dg / 4.0) * (x * x + y * y - 2.0 * z * z) - (g * g / 8.0) * (x * x + y * y + 4.0 * z * z) \
        + lo_pres(xp, x, y, s, c["gam"])
    th = A * xp.exp(-(x * x + y * y) / sT)
    return dict(u=u, v=v, w=w + _z(x, y), p=p, th=th + 0.0 * z)


register(_case(
    key="I7_burgers_stretch_episodes_3d", title="Burgers vortex under impulsive axial stretching/compression episodes",
    dim=3, kind="exact", family="impulsive events", domain=[(-1.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)], T=40.0,
    re_list=re_grid(400.0, 2 ** 0.5), Pr=1.0, fields=_i7_fields, fd_hx=2e-5, fd_ht=2e-5,
    events=[(tj, 4 * ta, "stretch x%.2f" % r) for tj, ta, r in zip(_I7["tj"], _I7["tau"], _I7["ratio"])],
    notes="u_r=-gamma(t) r/2, u_z=gamma(t) z, gamma=E'/E with E=1+sum a_j(1+tanh((t-t_j)/tau_j)): six episodes "
          "(tau=0.10-0.60, E ratio 0.5-2.5) separated by quiet diffusion; core variance s=(E0 s0+4 nu int E)/E."))


# =============================================================================
# S5 — 2D Kelvin wave in an impulsively jerked plane-Couette shear: several Orr bursts (exact)
# =============================================================================
# Base flow U = S(t) y e_x with S = Sigma'(t) (smooth impulses, common tau) needs f_x = S'(t) y.
# Single sheared plane wave k(t) = (kx, ky0 - kx Sigma(t)): self-interaction vanishes (Craik-Criminale);
# vorticity amplitude decays as E = exp(-nu int K^2), v-hat = v0 K0^2/K^2 E, u-hat = -(ky/kx) v-hat,
# p' = -(2 S kx v-hat/K^2) sin(Phi).  Orr burst each time ky(t) passes through 0.
# Temperature: passive wave with the same phase, th = th0 exp(-kappa int K^2) cos(Phi + ph) (u'.k = 0).
_S5 = dict(kx=1.0, ky0=3.0, v0=0.05, th0=0.6, ph=0.6, Pr=0.7,
           hist=StepHistory([5.0, 6.2, 7.0, 19.0, 30.0, 31.0, 36.0], [4.0, -2.5, 1.2, 5.0, -6.0, 1.0, -3.5], 0.25))


def _kelvin_td(xp, X, t, Re, Pr, kx, ky0, kz, v0, hist):
    nu = 1.0 / Re; ka = 1.0 / (Re * Pr)
    Sig = hist.Sigma(xp, t); S = hist.S(xp, t)
    ky = ky0 - kx * Sig
    a2 = kx * kx + kz * kz; a = np.sqrt(a2)
    Ksq = a2 + ky * ky; K0sq = a2 + ky0 * ky0
    I = (a2 + ky0 * ky0) * t - 2.0 * ky0 * kx * hist.Q1(xp, t) + kx * kx * hist.Q2(xp, t)
    E = xp.exp(-nu * I); ET = xp.exp(-ka * I)
    vh = v0 * K0sq / Ksq * E
    c1 = -ky * vh
    c2 = -kz * K0sq * v0 * E * (np.arctan(ky0 / a) - xp.arctan(ky / a)) / (a * kx)
    uh = (kx * c1 + kz * c2) / a2
    wh = (kz * c1 - kx * c2) / a2
    ph = 2.0 * S * kx * vh / Ksq
    Phi = kx * X[0] + ky * X[1] + (kz * X[2] if len(X) == 3 else 0.0)
    return S, uh, vh, wh, ph, ET, Phi


def _s5_fields(xp, X, t, Re):
    x, y = X
    c = _S5
    S, uh, vh, wh, ph, ET, Phi = _kelvin_td(xp, X, t, Re, c["Pr"], c["kx"], c["ky0"], 0.0, c["v0"], c["hist"])
    cP = xp.cos(Phi); sP = xp.sin(Phi)
    return dict(u=S * y + uh * cP, v=vh * cP, p=-ph * sP, th=c["th0"] * ET * xp.cos(Phi + c["ph"]))


def _s5_forcing(X, t, Re):
    x, y = X
    return dict(fx=_S5["hist"].dS(NPX, t) * y + 0.0 * x, fy=0.0 * (x + y + t), q=None)


register(_case(
    key="S5_kelvin_multi_orr_2d", title="Kelvin wave in an impulsively jerked plane-Couette shear: repeated Orr bursts",
    dim=2, kind="exact", family="shear transients", domain=[(0.0, TWO_PI), (-1.0, 1.0)], T=40.0,
    re_list=re_grid(250.0, 2 ** 0.5), Pr=0.7, fields=_s5_fields, forcing=_s5_forcing, fd_hx=5e-5, fd_ht=5e-5,
    events=[(tj, 1.0, "shear jerk b=%+.1f" % b) for tj, b in zip(_S5["hist"].t, _S5["hist"].b)],
    notes="U=S(t)y, S=sum b_j sech^2((t-t_j)/tau)/(2tau) (tau=0.25, 7 jerks in 3 clusters), f_x=S'(t)y closed form; "
          "ky/kx = 3 - Sigma(t) passes through 0 in 4 jerks (Orr bursts, v amplified up to 10x) and only approaches "
          "it in 2 (frozen amplified states)."))


# =============================================================================
# S4 — 3D Kelvin wave in impulsive shear: Orr bursts + reversible lift-up streaks (exact)
# =============================================================================
# Same as S5 with kz != 0.  The lift-up term int S/K^2 dt = int dSigma/K^2 is closed form for ANY S(t):
# c2 = -kz K0^2 v0 E (arctan(ky0/a) - arctan(ky/a))/(a kx).
_S4 = dict(kx=1.0, ky0=3.0, kz=2.0, v0=0.08, th0=0.6, ph=0.9, Pr=1.0,
           hist=StepHistory([4.0, 5.0, 6.3, 18.0, 29.0, 30.2, 37.0], [4.5, -2.5, 1.5, 5.0, -6.0, 1.0, -3.0], 0.25))


def _s4_fields(xp, X, t, Re):
    x, y, z = X
    c = _S4
    S, uh, vh, wh, ph, ET, Phi = _kelvin_td(xp, X, t, Re, c["Pr"], c["kx"], c["ky0"], c["kz"], c["v0"], c["hist"])
    cP = xp.cos(Phi); sP = xp.sin(Phi)
    return dict(u=S * y + uh * cP, v=vh * cP, w=wh * cP, p=-ph * sP, th=c["th0"] * ET * xp.cos(Phi + c["ph"]))


def _s4_forcing(X, t, Re):
    x, y, z = X
    zz = 0.0 * (x + y + z + t)
    return dict(fx=_S4["hist"].dS(NPX, t) * y + zz, fy=zz, fz=zz, q=None)


register(_case(
    key="S4_kelvin_liftup_jerks_3d",
    title="3D Kelvin wave in impulsive shear: Orr bursts and reversible lift-up streaks",
    dim=3, kind="exact", family="shear transients", domain=[(0.0, TWO_PI), (-1.0, 1.0), (0.0, PI)], T=40.0,
    re_list=re_grid(250.0, 2 ** 0.5), Pr=1.0, fields=_s4_fields, forcing=_s4_forcing, fd_hx=5e-5, fd_ht=5e-5,
    events=[(tj, 1.0, "shear jerk b=%+.1f" % b) for tj, b in zip(_S4["hist"].t, _S4["hist"].b)],
    notes="k(t)=(1, 3-Sigma(t), 2): 7 jerks (tau=0.25) in 3 clusters; ky crosses 0 six times (Orr x2.8) and the "
          "streak amplitude ~ arctan(ky0/a)-arctan(ky/a) jumps up/down with each crossing (lift-up created and "
          "undone)."))


# =============================================================================
# S1 — shear echo: hot spots stretched into filaments and refocused by reversing shear jerks (exact)
# =============================================================================
# u = (S(t) y, 0), f_x = S'(t) y.  Gaussian blob in a linear flow stays Gaussian:
# C(t) = F [C0 + 2 kappa int_0^t F^-1 F^-T] F^T, F = [[1, Sigma],[0, 1]]
#  -> M = C0 + 2 kappa [[t + Q2, -Q1], [-Q1, t]],  C = F M F^T,  det C = det M,  centre x0 + Sigma y0.
_S1 = dict(Pr=1.0, Lx=2.0, nimg=10,
           blobs=[(-0.5, 0.45, 1.0, 0.10 ** 2), (0.3, -0.35, 0.8, 0.08 ** 2), (0.0, 0.10, 0.6, 0.12 ** 2)],
           hist=StepHistory([5.0, 6.5, 7.6, 20.0, 31.0, 32.2, 37.0], [2.5, -2.3, -3.0, 2.5, 3.8, -3.5, 1.5], 0.2))


def _s1_fields(xp, X, t, Re):
    x, y = X
    c = _S1; ka = 1.0 / (Re * c["Pr"]); h = c["hist"]
    Sig = h.Sigma(xp, t); S = h.S(xp, t)
    Q1 = h.Q1(xp, t); Q2 = h.Q2(xp, t)
    th = 0.0 * (x + y + t)
    for x0, y0, amp, s0 in c["blobs"]:
        Mxx = s0 + 2.0 * ka * (t + Q2); Mxy = -2.0 * ka * Q1; Myy = s0 + 2.0 * ka * t
        Cxx = Mxx + 2.0 * Sig * Mxy + Sig * Sig * Myy
        Cxy = Mxy + Sig * Myy
        Cyy = Myy
        det = Mxx * Myy - Mxy * Mxy
        a0 = amp * s0 / xp.sqrt(det)
        xc = x0 + Sig * y0
        dy = y - y0
        for n in range(-c["nimg"], c["nimg"] + 1):
            dx = x - xc - n * c["Lx"]
            Q = (Cyy * dx * dx - 2.0 * Cxy * dx * dy + Cxx * dy * dy) / det
            th = th + a0 * xp.exp(-0.5 * Q)
    zz = 0.0 * (x + y + t)
    return dict(u=S * y + zz, v=zz, p=zz, th=th)


def _s1_forcing(X, t, Re):
    x, y = X
    return dict(fx=_S1["hist"].dS(NPX, t) * y + 0.0 * x, fy=0.0 * (x + y + t), q=None)


register(_case(
    key="S1_shear_echo_2d",
    title="Shear echo: hot spots stretched into filaments and refocused by reversing shear jerks",
    dim=2, kind="exact", family="shear transients", domain=[(-1.0, 1.0), (-1.0, 1.0)], T=40.0,
    re_list=re_grid(250.0, 2 ** 0.5), Pr=1.0, fields=_s1_fields, forcing=_s1_forcing, fd_hx=2e-5, fd_ht=2e-5,
    events=[(tj, 0.8, "shear jerk b=%+.1f" % b) for tj, b in zip(_S1["hist"].t, _S1["hist"].b)],
    notes="Plateaus of the accumulated strain 0,2.5,0.2,-2.8,-0.3,3.5,0,1.5 (7 jerks, tau=0.2, 3 clusters): "
          "filaments are formed and refocused (echo); "
          "the echo is degraded by 2 kappa int Sigma^2 (strongly Pe-dependent). x-periodic images."))


# =============================================================================
# I5 — pulse-forced eigen-lattice (|k|^2 = 25): irregular pattern switching (exact, closed-form forcing)
# =============================================================================
# psi = sum_m A_m(t) psi_m(x), all modes on |k|^2 = K^2  ->  J(psi, lap psi) = 0 for any amplitudes;
# f = sum_m g_m(t) (d_y psi_m, -d_x psi_m) with Gaussian pulses g_m; A_m' = -nu K^2 A_m + g_m (erfcx closed form);
# p = -(|u|^2/2 + K^2 psi^2/2);  Pr = 1: th = c psi with q = c sum_m g_m psi_m.
_I5_MODES = [((3, 4), 0.3), ((4, 3), 1.7), ((5, 0), 2.9), ((0, 5), 4.1), ((3, -4), 5.3), ((4, -3), 0.9)]
_I5 = dict(Ksq=25.0, cth=3.0, A0=[0.0, 0.35, 0.0, 0.0, 0.0, 0.25],
           pulses=[(5.0, 0.15, 0.60, [0]), (6.5, 0.06, -0.45, [0]), (7.4, 0.30, 0.50, [2]),
                   (24.0, 0.50, 0.55, [3, 5]),
                   (40.0, 0.10, 0.70, [4]), (41.2, 0.20, 0.45, [1]), (42.5, 0.06, -0.50, [3]),
                   (55.0, 0.25, 0.60, [0, 2])])


def pulse_response(xp, t, tj, w, lam):
    """R(t) = int_0^t exp(-lam (t-s)) G(s) ds, G = unit-area Gaussian centred t_j, std w (stable erfcx form)."""
    r2 = np.sqrt(2.0) * w
    al = (t - tj - lam * w * w) / r2
    be = (-tj - lam * w * w) / r2
    g_t = xp.exp(-(t - tj) ** 2 / (2.0 * w * w))
    neg = 0.5 * (xp.erfcx(-xp.where(al < 0, al, 0.0 * al)) * g_t
                 - float(sps.erfcx(-be)) * float(np.exp(-tj * tj / (2.0 * w * w))) * xp.exp(-lam * t))
    alp = xp.where(al >= 0, al, 0.0 * al)
    pos = 0.5 * xp.exp(-lam * (t - tj) + 0.5 * lam * lam * w * w) * (
        2.0 - xp.erfcx(alp) * xp.exp(-alp * alp) - float(sps.erfcx(-be)) * float(np.exp(-be * be)))
    return xp.where(al < 0, neg, pos)


def gauss_pulse(xp, t, tj, w):
    return xp.exp(-(t - tj) ** 2 / (2.0 * w * w)) / (np.sqrt(TWO_PI) * w)


def _i5_amps(xp, t, Re, pulses=None):
    c = _I5; lam = c["Ksq"] / Re
    pulses = c["pulses"] if pulses is None else pulses
    A = [a0 * xp.exp(-lam * t) for a0 in c["A0"]]
    g = [0.0 * t for _ in c["A0"]]
    for tj, w, P, ms in pulses:
        R = pulse_response(xp, t, tj, w, lam); G = gauss_pulse(xp, t, tj, w)
        for m in ms:
            A[m] = A[m] + P * R
            g[m] = g[m] + P * G
    return A, g


def _i5_modes(xp, x, y):
    K = np.sqrt(_I5["Ksq"]); out = []
    for (kx, ky), ph in _I5_MODES:
        arg = kx * x + ky * y + ph
        out.append((xp.cos(arg) / K, -ky * xp.sin(arg) / K, kx * xp.sin(arg) / K))    # psi, u = psi_y, v = -psi_x
    return out


def _i5_fields(xp, X, t, Re, pulses=None):
    x, y = X
    A, _ = _i5_amps(xp, t, Re, pulses)
    psi = 0.0 * (x + y + t); u = psi * 1.0; v = psi * 1.0
    for Am, (pm, um, vm) in zip(A, _i5_modes(xp, x, y)):
        psi = psi + Am * pm; u = u + Am * um; v = v + Am * vm
    p = -(0.5 * (u * u + v * v) + 0.5 * _I5["Ksq"] * psi * psi)
    return dict(u=u, v=v, p=p, th=_I5["cth"] * psi)


def _i5_forcing(X, t, Re, pulses=None):
    x, y = X
    _, g = _i5_amps(NPX, t, Re, pulses)
    fx = 0.0 * (x + y + t); fy = fx * 1.0; q = fx * 1.0
    for gm, (pm, um, vm) in zip(g, _i5_modes(NPX, x, y)):
        fx = fx + gm * um; fy = fy + gm * vm; q = q + _I5["cth"] * gm * pm
    return dict(fx=fx, fy=fy, q=q)


register(_case(
    key="I5_pulsed_lattice_switching_2d", title="Pulse-forced eigen-lattice: irregular vortex-pattern switching",
    dim=2, kind="exact", family="impulsive events", domain=[(0.0, TWO_PI), (0.0, TWO_PI)], T=60.0,
    re_list=re_grid(150.0, 2 ** 0.5), Pr=1.0, fields=_i5_fields, forcing=_i5_forcing, fd_hx=5e-5, fd_ht=1e-5,
    events=[(tj, 4 * w, "pulse P=%+.2f modes %s" % (P, ms)) for tj, w, P, ms in _I5["pulses"]],
    notes="Kolmogorov-type forcing f=sum g_m(t) u_m(x) on the |k|^2=25 shell, g_m = 8 Gaussian pulses "
          "(std 0.08-0.60, two of them brakes); between pulses the pattern decays at nu K^2 (Re-dependent)."))


# =============================================================================
# I6 — ABC (Beltrami) flow with impulsive, irregular amplitude switching (exact velocity, manufactured th)
# =============================================================================
_I6 = dict(k=2.0, Pr=1.0, A0=(0.5, 0.3, 0.0),
           pulses={0: [(4.0, 0.10, 0.6), (30.0, 0.15, -0.5)], 1: [(5.2, 0.20, 0.7), (31.0, 0.06, 0.5)],
                   2: [(5.9, 0.08, 0.8), (18.0, 0.40, -0.6)]},
           ph=(0.4, 0.7, 1.1))


def _i6_amps(xp, t, lam):
    out = []
    for i in range(3):
        A = _I6["A0"][i] * xp.exp(-lam * t)
        for tj, w, P in _I6["pulses"][i]:
            A = A + P * pulse_response(xp, t, tj, w, lam)
        out.append(A)
    return out


def _i6_fields(xp, X, t, Re):
    x, y, z = X
    c = _I6; k = c["k"]
    A, B, C = _i6_amps(xp, t, k * k / Re)
    u = A * xp.sin(k * z) + C * xp.cos(k * y)
    v = B * xp.sin(k * x) + A * xp.cos(k * z)
    w = C * xp.sin(k * y) + B * xp.cos(k * x)
    p = -0.5 * (u * u + v * v + w * w)
    # heat released with the pulses, diffusing at 2 kappa k^2 (manufactured: q from autograd)
    TA, TB, TC = _i6_amps(xp, t, 2.0 * k * k / (Re * c["Pr"]))
    th = (TA * xp.cos(k * z + c["ph"][0]) * xp.cos(k * x) + TB * xp.cos(k * x + c["ph"][1]) * xp.cos(k * y)
          + TC * xp.cos(k * y + c["ph"][2]) * xp.cos(k * z))
    return dict(u=u, v=v, w=w, p=p, th=th)


register(_case(
    key="I6_abc_switching_3d",
    title="ABC (Beltrami) flow with impulsive irregular amplitude switching (manufactured temperature)",
    dim=3, kind="exact-u/mms", family="impulsive events", domain=[(0.0, TWO_PI)] * 3, T=40.0,
    re_list=re_grid(50.0, 2 ** 0.5), Pr=1.0, fields=_i6_fields, fd_hx=5e-5, fd_ht=1e-5,
    events=[(tj, 4 * w, "pulse %s" % "ABC"[i]) for i in range(3) for tj, w, P in _I6["pulses"][i]],
    notes="A, B, C(t) each driven by Gaussian forcing pulses on its own Beltrami component (curl u = k u for any "
          "amplitudes -> p=-|u|^2/2 exact); the streamline topology switches at 6 irregular instants."))


# =============================================================================
# I3 — aperiodic pressure surges in a channel (Womersley, many harmonics) + heat transfer (exact)
# =============================================================================
# -dp/dx = K(t) = K0 + sum_j A_j [G_wj(t - t_j) periodised with period P - 1/P]  (P > T: aperiodic in [0, T]).
# Every harmonic has the P1 closed form; cosh ratios evaluated stably.
_I3 = dict(P=64.0, G0=2.0, Pr=2.0, nmax=None,
           surges=[(4.0, 0.25, 2.5), (4.8, 0.40, -2.5), (6.0, 0.20, -1.5), (6.6, 0.30, 1.5),
                   (20.0, 0.60, 2.5), (22.0, 1.00, -2.5), (33.0, 0.20, 3.0), (33.7, 0.30, -3.0),
                   (34.5, 0.30, 1.5), (35.5, 0.50, -1.5), (42.0, 0.50, 1.0), (43.0, 0.50, -1.0)])


def _ch(lam, y):
    """cosh(lam y)/cosh(lam), Re(lam) > 0, |y| <= 1 (no overflow)."""
    return (np.exp(lam * (y - 1.0)) + np.exp(-lam * (y + 1.0))) / (1.0 + np.exp(-2.0 * lam))


def _surge_coeffs(surges, P, wmin_tol=30.0):
    wmin = min(w for _, w, _ in surges)
    wN = np.sqrt(2.0 * wmin_tol) / wmin
    N = int(np.ceil(wN * P / TWO_PI))
    n = np.arange(1, N + 1); om = TWO_PI * n / P
    Kn = np.zeros(N, complex)
    for tj, w, A in surges:
        Kn += (2.0 / P) * A * np.exp(-1j * om * tj) * np.exp(-0.5 * (om * w) ** 2)
    return om, Kn


_I3_CACHE: dict = {}


def _i3_coeffs(Re):
    if Re in _I3_CACHE:
        return _I3_CACHE[Re]
    c = _I3; Pr = c["Pr"]
    om, Kn = _surge_coeffs(c["surges"], c["P"])
    lam = np.sqrt(1j * om * Re); mu = np.sqrt(1j * om * Re * Pr)
    Gam = c["G0"] / (Re * Pr)
    A0 = Gam * Kn / (1j * om) ** 2
    Cc = -Gam * Kn / ((1j * om) ** 2 * (1.0 - 1.0 / Pr))     # times cosh(lam y)/cosh(lam)
    Dd = -(A0 + Cc)                                            # times cosh(mu y)/cosh(mu)
    _I3_CACHE[Re] = (om, Kn, lam, mu, A0, Cc, Dd)
    return _I3_CACHE[Re]


def _i3_fields(xp, X, t, Re):
    x, y = X
    c = _I3
    om, Kn, lam, mu, A0, Cc, Dd = _i3_coeffs(Re)
    shp = np.broadcast(x, y, t).shape
    yy = np.broadcast_to(y, shp).ravel(); tt = np.broadcast_to(t, shp).ravel()
    K0 = 2.0 / Re; Gam = c["G0"] / (Re * c["Pr"])
    u = (K0 * Re / 2.0) * (1.0 - yy * yy)
    Kt = K0 + 0.0 * tt
    phi = c["G0"] * (5.0 / 12.0 - yy * yy / 2.0 + yy ** 4 / 12.0)
    for i0 in range(0, om.size, 64):
        sl = slice(i0, min(om.size, i0 + 64))
        e = np.exp(1j * om[sl][None, :] * tt[:, None])
        chl = _ch(lam[sl][None, :], yy[:, None]); chm = _ch(mu[sl][None, :], yy[:, None])
        u = u + np.real((Kn[sl] / (1j * om[sl]))[None, :] * (1.0 - chl) * e).sum(1)
        Kt = Kt + np.real(Kn[sl][None, :] * e).sum(1)
        phi = phi + np.real((A0[sl][None, :] + Cc[sl][None, :] * chl + Dd[sl][None, :] * chm) * e).sum(1)
    u = u.reshape(shp); Kt = Kt.reshape(shp); phi = phi.reshape(shp)
    p = -(x - 1.0) * Kt
    th = -Gam * (x - 1.0) + phi
    return dict(u=u + 0.0 * x, v=0.0 * (x + y + t), p=p + 0.0 * y, th=th)


register(_case(
    key="I3_surge_channel_heat_2d",
    title="Aperiodic pressure surges in a channel (Womersley) + heat transfer",
    dim=2, kind="exact", family="impulsive events", domain=[(0.0, 2.0), (-1.0, 1.0)], T=48.0,
    re_list=re_grid(8.0, 2 ** 0.625), Pr=2.0, fields=_i3_fields, fd_hx=1e-4, fd_ht=4e-4,
    events=[(tj, 4 * w, "surge pulse %+.1f" % A) for tj, w, A in _I3["surges"]],
    notes="Same physics, domain, Re range, Pr and heat-transfer closed form as P1, but the pressure gradient is 6 "
          "irregular zero-net-impulse surge events (accelerate/decelerate pulse pairs, std 0.2-1.0, one reversed) in 3 "
          "clusters, periodised with P=64>T: aperiodic on [0,T], baseline K0 between events, exact."))


# =============================================================================
# I2 — Couette cell with impulsive starts/stops of the wall + wall-heating impulses (exact)
# =============================================================================
# Bottom wall U_w(t) = c + sum_j dU_j H_wj(t - t_j) periodised (sum dU_j = 0), top wall (y = h) at rest:
# u = c0 (1 - y/h) + sum_n 2 Re[c_n e^{i w_n t} sh(lam_n, y)], sh = sinh(lam (h-y))/sinh(lam h), lam = sqrt(i w Re).
# th = -Gam (x - 1/2) + phi, phi_t - Gam u = kappa phi_yy, phi(0,t) = wall heating, phi(h,t) = 0,
# Gam = G0/(Re Pr) (P1 scaling).
_I2 = dict(P=64.0, h=1.5, Pr=0.7, G0=1.0,
           wall=[(3.0, 0.10, 1.0), (4.5, 0.08, -1.0), (5.5, 0.15, -0.8), (7.5, 0.30, 0.8), (22.0, 0.50, 0.6),
                 (30.0, 0.12, -0.6), (38.0, 0.08, 1.2), (38.8, 0.10, -1.2), (39.6, 0.10, -0.7), (40.8, 0.20, 0.7)],
           heat=[(6.0, 0.20, 1.0), (7.0, 0.10, -1.0), (21.0, 0.30, 0.7), (21.8, 0.10, 0.5), (29.0, 0.15, -1.2),
                 (40.0, 0.25, 0.9), (46.0, 0.20, -0.9)])


def _step_series(steps, P, tol=30.0):
    """Complex Fourier coefficients (n >= 1, real signal = c0 + sum 2 Re[c_n e^{i w_n t}]) of a periodised sum of
    erf-smoothed steps with zero net jump; c0 makes the signal zero before the first step (t = first - 6 w)."""
    assert abs(sum(d for _, _, d in steps)) < 1e-12
    wmin = min(w for _, w, _ in steps)
    N = int(np.ceil(np.sqrt(2.0 * tol) / wmin * P / TWO_PI))
    n = np.arange(1, N + 1); om = TWO_PI * n / P
    cd = np.zeros(N, complex)                        # coefficients of the derivative (Gaussian pulses)
    for tj, w, d in steps:
        cd += (d / P) * np.exp(-1j * om * tj) * np.exp(-0.5 * (om * w) ** 2)
    cn = cd / (1j * om)
    t_rest = steps[0][0] - 6.0 * steps[0][1]
    osc = float(np.sum(2.0 * np.real(cn * np.exp(1j * om * t_rest))))
    return om, cn, -osc


def _sh(lam, y, h):
    """sinh(lam (h - y))/sinh(lam h) for Re(lam) > 0, 0 <= y <= h."""
    return (np.exp(-lam * y) - np.exp(-lam * (2.0 * h - y))) / (1.0 - np.exp(-2.0 * lam * h))


_I2_CACHE: dict = {}


def _i2_coeffs(Re):
    if Re in _I2_CACHE:
        return _I2_CACHE[Re]
    c = _I2
    omu, cu, c0u = _step_series(c["wall"], c["P"])
    omt, ct, c0t = _step_series(c["heat"], c["P"])
    _I2_CACHE[Re] = (omu, cu, c0u, omt, ct, c0t)
    return _I2_CACHE[Re]


def _i2_fields(xp, X, t, Re):
    x, y = X
    c = _I2; h = c["h"]; Pr = c["Pr"]
    omu, cu, c0u, omt, ct, c0t = _i2_coeffs(Re)
    ka = 1.0 / (Re * Pr); Gam = c["G0"] / (Re * Pr)
    shp = np.broadcast(x, y, t).shape
    yy = np.broadcast_to(y, shp).ravel(); tt = np.broadcast_to(t, shp).ravel()
    # steady parts: u0 = c0u (1 - y/h);  phi0'' = -(Gam/ka) u0, phi0(0) = c0t, phi0(h) = 0
    u = c0u * (1.0 - yy / h)
    G = Gam / ka
    beta = (G * c0u * h * h / 3.0 - c0t) / h
    phi = -G * c0u * (yy * yy / 2.0 - yy ** 3 / (6.0 * h)) + c0t + beta * yy
    for i0 in range(0, omu.size, 64):
        sl = slice(i0, min(omu.size, i0 + 64))
        om = omu[sl]; lam = np.sqrt(1j * om * Re); mu = np.sqrt(1j * om * Re * Pr)
        e = np.exp(1j * om[None, :] * tt[:, None])
        shl = _sh(lam[None, :], yy[:, None], h); shm = _sh(mu[None, :], yy[:, None], h)
        u = u + 2.0 * np.real(cu[sl][None, :] * shl * e).sum(1)
        cp = Gam * cu[sl] / (1j * om * (1.0 - 1.0 / Pr))
        phi = phi + 2.0 * np.real(cp[None, :] * (shl - shm) * e).sum(1)
    for i0 in range(0, omt.size, 64):
        sl = slice(i0, min(omt.size, i0 + 64))
        om = omt[sl]; mu = np.sqrt(1j * om * Re * Pr)
        e = np.exp(1j * om[None, :] * tt[:, None])
        phi = phi + 2.0 * np.real(ct[sl][None, :] * _sh(mu[None, :], yy[:, None], h) * e).sum(1)
    u = u.reshape(shp); phi = phi.reshape(shp)
    th = -Gam * (x - 0.5) + phi
    return dict(u=u + 0.0 * x, v=0.0 * (x + y + t), p=0.0 * (x + y + t), th=th)


register(_case(
    key="I2_couette_startstop_heat_2d",
    title="Couette cell with impulsive wall starts/stops + wall-heating impulses",
    dim=2, kind="exact", family="impulsive events", domain=[(0.0, 1.0), (0.0, 1.5)], T=50.0,
    re_list=re_grid(50.0, 2 ** 0.5), Pr=0.7, fields=_i2_fields, fd_hx=1e-4, fd_ht=2e-4,
    events=[(tj, 4 * w, "wall dU=%+.1f" % d) for tj, w, d in _I2["wall"]] +
           [(tj, 4 * w, "heat dT=%+.1f" % d) for tj, w, d in _I2["heat"]],
    notes="Same Re range, Pr and domain as P4; wall velocity = 10 erf-smoothed starts/stops (rise times 0.08-0.5), "
          "wall temperature = 7 impulsive switchings; Fourier synthesis with period 64 > T (exact on [0,T])."))


# =============================================================================
# I1 — aperiodic pressure surges in a circular pipe (Bessel I0) + heat transfer (exact)
# =============================================================================
_I1 = dict(P=64.0, G0=4.0, Pr=2.0,
           surges=[(3.0, 0.25, 2.0), (3.8, 0.40, -2.0), (4.6, 0.20, -1.2), (5.2, 0.30, 1.2),
                   (18.0, 0.60, 2.0), (20.0, 1.00, -2.0), (28.0, 0.20, 3.0), (28.7, 0.30, -3.0),
                   (29.5, 0.30, 1.5), (30.5, 0.50, -1.5), (35.0, 0.50, 1.0), (36.0, 0.50, -1.0)])


def _i0r(lam, r):
    """I0(lam r)/I0(lam), Re(lam) > 0, 0 <= r <= 1 (exponentially scaled Bessel, no overflow)."""
    return sps.ive(0, lam * r) / sps.ive(0, lam) * np.exp(np.real(lam) * (r - 1.0))


_I1_CACHE: dict = {}


def _i1_coeffs(Re):
    if Re in _I1_CACHE:
        return _I1_CACHE[Re]
    c = _I1; Pr = c["Pr"]
    om, Kn = _surge_coeffs(c["surges"], c["P"])
    lam = np.sqrt(1j * om * Re); mu = np.sqrt(1j * om * Re * Pr)
    Gam = c["G0"] / (Re * Pr)
    A0 = Gam * Kn / (1j * om) ** 2
    Cc = -Gam * Kn / ((1j * om) ** 2 * (1.0 - 1.0 / Pr))
    Dd = -(A0 + Cc)
    _I1_CACHE[Re] = (om, Kn, lam, mu, A0, Cc, Dd)
    return _I1_CACHE[Re]


def _i1_fields(xp, X, t, Re):
    x, y, z = X
    c = _I1
    om, Kn, lam, mu, A0, Cc, Dd = _i1_coeffs(Re)
    shp = np.broadcast(x, y, z, t).shape
    r = np.sqrt(np.broadcast_to(x * x + y * y, shp)).ravel(); tt = np.broadcast_to(t, shp).ravel()
    K0 = 4.0 / Re; Gam = c["G0"] / (Re * c["Pr"])
    uz = (K0 * Re / 4.0) * (1.0 - r * r)
    Kt = K0 + 0.0 * tt
    phi = c["G0"] * (3.0 / 16.0 - r * r / 4.0 + r ** 4 / 16.0)
    for i0 in range(0, om.size, 32):
        sl = slice(i0, min(om.size, i0 + 32))
        e = np.exp(1j * om[sl][None, :] * tt[:, None])
        Il = _i0r(lam[sl][None, :], r[:, None]); Im = _i0r(mu[sl][None, :], r[:, None])
        uz = uz + np.real((Kn[sl] / (1j * om[sl]))[None, :] * (1.0 - Il) * e).sum(1)
        Kt = Kt + np.real(Kn[sl][None, :] * e).sum(1)
        phi = phi + np.real((A0[sl][None, :] + Cc[sl][None, :] * Il + Dd[sl][None, :] * Im) * e).sum(1)
    uz = uz.reshape(shp); Kt = Kt.reshape(shp); phi = phi.reshape(shp)
    zz = 0.0 * (x + y + z + t)
    return dict(u=zz, v=zz, w=uz + zz, p=-(z - 1.0) * Kt + zz, th=-Gam * (z - 1.0) + phi + zz)


register(_case(
    key="I1_surge_pipe_heat_3d",
    title="Aperiodic pressure surges in a circular pipe (Bessel) + heat transfer",
    dim=3, kind="exact", family="impulsive events", domain=[(-1.0, 1.0), (-1.0, 1.0), (0.0, 2.0)], T=40.0,
    re_list=re_grid(8.0, 2 ** 0.625), Pr=2.0, fields=_i1_fields, mask=lambda X: X[0] ** 2 + X[1] ** 2 <= 1.0,
    fd_hx=1e-4, fd_ht=4e-4,
    events=[(tj, 4 * w, "surge %+.1f" % A) for tj, w, A in _I1["surges"]],
    notes="P2's pipe, Re range and heat-transfer closed form, with 6 zero-net-impulse surge events (pulse pairs) in 3 "
          "clusters (one reversed), periodised with P=64>T."))


# =============================================================================
# I4 — I5's pulse set, evenly spaced in time (same total activity, uniform placement)
# =============================================================================
_I4_PULSES = [(60.0 * (j + 0.5) / 8.0, w, P, ms) for j, (_, w, P, ms) in enumerate(_I5["pulses"])]

register(_case(
    key="I4_pulsed_lattice_even_control_2d",
    title="Pulse-forced eigen-lattice with the 8 pulses of I5 evenly spaced in time",
    dim=2, kind="exact", family="impulsive events", domain=[(0.0, TWO_PI), (0.0, TWO_PI)], T=60.0,
    re_list=re_grid(150.0, 2 ** 0.5), Pr=1.0, fields=lambda xp, X, t, Re: _i5_fields(xp, X, t, Re, _I4_PULSES),
    forcing=lambda X, t, Re: _i5_forcing(X, t, Re, _I4_PULSES), fd_hx=5e-5, fd_ht=1e-5,
    events=[(tj, 4 * w, "pulse P=%+.2f modes %s" % (P, ms)) for tj, w, P, ms in _I4_PULSES],
    notes="Only difference from I5: pulse centres at 60(j+1/2)/8 (no clusters, no long calm)."))
