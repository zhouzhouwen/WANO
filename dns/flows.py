"""The 15 periodic-box DNS flows (DNS1 ... DNS15): parameters, horizons, analytic initial conditions and closed-form
forcing.

All flows: box [0, 2 pi)^2, periodic in x and y, e_up = e_y, Re = 100 * 2^(k/2), k = 0..8 (WANO's re_grid(100, sqrt 2)),
training Re k = 1, 3, 5, 7, test Re k = 0, 2, 4, 6, 8, Pr = 1. The temperature has zero domain mean (in a periodic box a
non-zero mean buoyancy would be a uniform vertical body force with no pressure to balance it).

  DNS1   an oscillating heat source in a stably stratified fluid at rest
  DNS2   a buoyant hot spot released from rest
  DNS3   decaying vortices mixing a passive temperature
  DNS4   a torque-and-heat pulse in a forced shear (Kolmogorov) flow, passive temperature
  DNS5   a pulsating, weakly stratified shear flow from rest, smooth heat release strongest on the shear lines
  DNS6   the same flow, heat released in four spots on the shear lines
  DNS7   the same flow, smooth heat release strongest between the lines of maximum shear and of maximum velocity
  DNS8   a shear flow driven by a systolic waveform, weakly stratified, heat released in four spots on the shear lines
  DNS9   the flow of DNS5, heat released in eight spots between the lines of maximum shear and of maximum velocity
  DNS10  a heating pattern travelling through a stably stratified fluid at rest
  DNS11  a temperature front carried around the box by a jet
  DNS12  a warm patch collapsing in a stably stratified fluid
  DNS13  a train of four heat pulses on the shear lines of a forced shear (Kolmogorov) flow
  DNS14  a warm and a cold pocket released side by side: a rising and a sinking thermal
  DNS15  counterflowing streams of a forced shear flow, one heated and one cooled, passive temperature

The initial conditions are Re-independent closed forms for u, v, th (WANO imposes them at t = 0 at all 26 physics Re).
The initial pressure solves lap p = -d_i d_j(u_i u_j) + Ri d_y th (+ div f) with zero mean; it is a rapidly convergent
Fourier series (finite for DNS3, Bessel-function coefficients for DNS2, DNS11, DNS12 and DNS14, zero for the others)
evaluated by simulate.ic_fields.

Forcing enters the solver as separable terms a(t) x (f_x(x), f_y(x), q(x)): ``forcing_terms`` (time profile and its
derivative; DNS1) or ``re_terms(Re)`` (time profile and its first and second derivatives, needed for the second time
derivatives of the fields with a momentum source; the terms may depend on Re). The only Re-dependent term is the body
force (U0 Re^-1 sin y, 0) that holds the Kolmogorov flow u = U0 sin y steady (DNS4, DNS11, DNS13, DNS15). ``forcing_np``
evaluates the same forcing in closed form at scattered points; it takes the Re of the points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ive

TWO_PI = 2.0 * np.pi
# exactly WANO's re_grid(100, 2 ** 0.5) floats (repeated powers of the ratio); they differ from 100 * 2^(k/2) by at
# most 4.4e-16 relative, which matters only for exact-float lookups (cache signatures, train/test Re matching)
RE_LIST = [float(100.0 * (2 ** 0.5) ** k) for k in range(9)]
TRAIN_K, TEST_K = (1, 3, 5, 7), (0, 2, 4, 6, 8)


def von_mises_bump(X, Y, x0, y0, kappa):
    """Periodic analytic bump exp(kappa (cos(x - x0) + cos(y - y0) - 2)); near its centre exp(-r^2 / (2 s^2)),
    s^2 = 1/kappa. Domain mean = (exp(-kappa) I0(kappa))^2. Fourier coefficients: e^{-2 kappa} I_m(kappa) I_n(kappa)
    e^{-i(m x0 + n y0)}."""
    return np.exp(kappa * (np.cos(X - x0) + np.cos(Y - y0) - 2.0))


def von_mises_mean(kappa):
    return float(ive(0, kappa)) ** 2


# ------------------------------------------------------------------ DNS1: oscillating heat release, stratified
OSC_HEAT = dict(kappa=4.0, x0=np.pi, y0=np.pi, Q=0.6, omega=0.6)    # s = 0.5


def osc_heat_ic(X, Y):
    z = np.zeros(np.broadcast(X, Y).shape)
    return dict(u=z, v=z.copy(), th=z.copy())


def osc_heat_shape(X, Y):
    c = OSC_HEAT
    return von_mises_bump(X, Y, c["x0"], c["y0"], c["kappa"]) - von_mises_mean(c["kappa"])


def osc_heat_forcing_np(X, t, Re=None):
    """Forcing at scattered points: dict(fx, fy, q) (closed form, Re-independent)."""
    x, y = X
    c = OSC_HEAT
    q = c["Q"] * osc_heat_shape(x, y) * np.cos(c["omega"] * np.asarray(t, np.float64))
    z = np.zeros(np.broadcast(x, y, t).shape)
    return dict(fx=z, fy=z.copy(), q=q + z)


def _osc_heat_terms():
    c = OSC_HEAT
    return [(lambda t: c["Q"] * np.cos(c["omega"] * t), lambda t: -c["Q"] * c["omega"] * np.sin(c["omega"] * t),
             None, None, osc_heat_shape)]


# ------------------------------------------------------------------ DNS2: buoyant hot-spot release
HOT_SPOT = dict(kappa=6.25, x0=np.pi, y0=0.5 * np.pi)               # s = 0.4


def hot_spot_ic(X, Y):
    c = HOT_SPOT
    th = von_mises_bump(X, Y, c["x0"], c["y0"], c["kappa"]) - von_mises_mean(c["kappa"])
    z = np.zeros(np.broadcast(X, Y).shape)
    return dict(u=z, v=z.copy(), th=th + z)


# ------------------------------------------------------------------ DNS3: decaying vortices, passive temperature
def vortex_modes():
    """12 analytic Fourier modes (|k_x|, |k_y| <= 4) drawn once with numpy's default_rng(7):
    omega += a |k| cos(k.x + ph1) / 3, th += b cos(k.x + ph2) / 3. Returns rows (kx, ky, A = a|k|/3, ph1, B = b/3,
    ph2)."""
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(12):
        kx, ky = rng.integers(-4, 5, 2)
        if kx == 0 and ky == 0:
            continue
        a, b, ph1, ph2 = rng.normal(), rng.normal(), rng.uniform(0, TWO_PI), rng.uniform(0, TWO_PI)
        k = float(np.hypot(kx, ky))
        rows.append((int(kx), int(ky), float(a * k / 3.0), float(ph1), float(b / 3.0), float(ph2)))
    return rows


VORTEX_MODES = vortex_modes()


def vortices_ic(X, Y):
    """u = psi_y, v = -psi_x with psi = sum A/|k|^2 cos(k.x + ph1) (so omega = sum A cos(k.x + ph1));
    th = sum B cos(k.x + ph2)."""
    u = np.zeros(np.broadcast(X, Y).shape)
    v = np.zeros_like(u)
    th = np.zeros_like(u)
    for kx, ky, A, ph1, B, ph2 in VORTEX_MODES:
        k2 = kx * kx + ky * ky
        s = np.sin(kx * X + ky * Y + ph1)
        u += -A * ky / k2 * s
        v += A * kx / k2 * s
        th += B * np.cos(kx * X + ky * Y + ph2)
    return dict(u=u, v=v, th=th)


def vortices_omega_rms0():
    """RMS initial vorticity, exact from the mode table (modes with equal or opposite wave vectors combined)."""
    acc = {}
    for kx, ky, A, ph1, B, ph2 in VORTEX_MODES:
        key = (kx, ky) if (kx > 0 or (kx == 0 and ky > 0)) else (-kx, -ky)
        sgn = 1.0 if key == (kx, ky) else -1.0
        acc[key] = acc.get(key, 0j) + 0.5 * A * np.exp(1j * sgn * ph1)    # A cos(k.x + ph) = Re(A e^{i ph} e^{i k.x})
    return float(np.sqrt(sum(2 * abs(c) ** 2 for c in acc.values())))


@dataclass
class DNSFlow:
    key: str
    label: str
    title: str
    analogue: str
    Ri: float
    N2: float
    Pr: float
    T: float
    T_rule: str
    ic: callable
    forcing_terms: list = field(default_factory=list)   # [(a(t), da(t), fx(X,Y)|None, fy(X,Y)|None, q(X,Y)|None)]
    forcing_np: callable = None
    re_list: list = field(default_factory=lambda: list(RE_LIST))
    L: float = TWO_PI
    params: dict = field(default_factory=dict)
    re_terms: callable = None       # Re -> [(a(t), da(t), d2a(t), fx(X,Y)|None, fy(X,Y)|None, q(X,Y)|None)]
    kind: str = ""                  # DNS4-DNS15: pulses, pulsating or components (their closed forms in wano/cases/dns.py)
    ic_text: str = "u, v, th closed forms in dns/flows.py (Re-independent); p(t=0) by dns/simulate.ic_fields"
    forcing_text: str = "none"      # the manifest's description of the forcing

    @property
    def domain(self):
        return [(0.0, self.L), (0.0, self.L)]

    @property
    def train_re(self):
        return [self.re_list[k] for k in TRAIN_K]


def horizons():
    """Horizon T of each flow from a stated physical rule (values from the flow parameters only)."""
    w0 = vortices_omega_rms0()
    dth = 1.0 - von_mises_mean(HOT_SPOT["kappa"])              # peak excess temperature of the hot spot
    s = 1.0 / np.sqrt(HOT_SPOT["kappa"])                        # hot-spot radius
    Ub = np.sqrt(1.0 * dth * s)                                 # buoyancy velocity sqrt(Ri dth s), Ri = 1
    P = TWO_PI / OSC_HEAT["omega"]                              # forcing period
    return {
        "DNS1_osc_heat": dict(
            T=8.0 * P, value=dict(omega=OSC_HEAT["omega"], period=P, n_periods=8, buoyancy_periods=8.0 * P / TWO_PI),
            rule="T = 8 forcing periods, 8 x 2 pi / omega (omega = 0.6; 13.3 buoyancy periods 2 pi / N, N = 1)"),
        "DNS2_hot_spot": dict(
            T=2.0 * TWO_PI / Ub, value=dict(U_b=Ub, s=s, dtheta=dth, L=TWO_PI, n_transits=2),
            rule=("T = 2 L / U_b, U_b = sqrt(Ri dtheta s) = %.4f (buoyancy velocity of the hot spot: radius s = 0.4, "
                  "excess temperature dtheta = %.4f), L = 2 pi: two box transits at the buoyancy velocity")
            % (Ub, dth)),
        "DNS3_vortices_passive": dict(
            T=40.0 / w0, value=dict(omega_rms0=w0, tau_omega=1.0 / w0, n_turnovers=40),
            rule="T = 40 tau_w, tau_w = 1/omega_rms(0) (initial vortex turnover time; omega_rms(0) = %.4f)" % w0),
    }


# =================================================================== DNS4-DNS15
# ------------------------------------------------------------------ shared pieces
KAPPA = 6.25                        # spot concentration: radius kappa^-1/2 = 0.4
X_A = 0.5 * np.pi                   # x position of the spot patterns
C_B = 1.2069003224378762            # int_{-1}^{1} exp(1 - 1/(1 - s^2)) ds (30 digits: 1.20690032243787617534)
OFFSET_Y0 = (0.25 * np.pi, 0.75 * np.pi, 1.25 * np.pi, 1.75 * np.pi)    # the lines y = pi/4 + j pi/2


def spot_pattern(x, y, kappa=KAPPA, x_a=X_A):
    """G and its gradient (G_x, G_y) at points: four signed von Mises spots on the lines of maximum shear of sin y,
    (x_a, 0) +, (x_a + pi, 0) -, (x_a, pi) -, (x_a + pi, pi) +, so G = 4 exp(-2 kappa) sinh(kappa cos(x - x_a))
    sinh(kappa cos y): only odd k_x and odd k_y (zero x-mean at every y, zero y-mean at every x, zero domain mean)."""
    G = np.zeros(np.broadcast(x, y).shape)
    Gx = np.zeros_like(G)
    Gy = np.zeros_like(G)
    for x0, y0, sgn in ((x_a, 0.0, 1.0), (x_a + np.pi, 0.0, -1.0), (x_a, np.pi, -1.0), (x_a + np.pi, np.pi, 1.0)):
        g = sgn * von_mises_bump(x, y, x0, y0, kappa)
        G += g
        Gx += -kappa * np.sin(x - x0) * g
        Gy += -kappa * np.sin(y - y0) * g
    return G, Gx, Gy


def offset_spot_pattern(x, y, kappa=KAPPA, x_a=X_A):
    """G and its gradient at points: eight signed von Mises spots (the bump and kappa of spot_pattern) at x0 in
    {x_a, x_a + pi}, y0 in OFFSET_Y0, midway between the lines of maximum shear (y = 0, pi) and of maximum velocity
    (y = pi/2, 3 pi/2) of sin y, with the sign of cos(x0 - x_a) sin(2 y0): G = 4 exp(-2 kappa) sinh(kappa cos(x - x_a))
    (cosh(kappa cos(y - pi/4)) - cosh(kappa cos(y - 3 pi/4)))."""
    G = np.zeros(np.broadcast(x, y).shape)
    Gx = np.zeros_like(G)
    Gy = np.zeros_like(G)
    for x0 in (x_a, x_a + np.pi):
        for y0 in OFFSET_Y0:
            sgn = float(np.sign(np.cos(x0 - x_a) * np.sin(2.0 * y0)))
            g = sgn * von_mises_bump(x, y, x0, y0, kappa)
            G += g
            Gx += -kappa * np.sin(x - x0) * g
            Gy += -kappa * np.sin(y - y0) * g
    return G, Gx, Gy


def mode_pattern(x, y, kappa=KAPPA, x_a=X_A):
    """G = cos(x - x_a) cos y and its gradient (one Fourier mode, largest on the lines of maximum shear; kappa unused)."""
    z = np.zeros(np.broadcast(x, y).shape)
    cx, sx, cy, sy = np.cos(x - x_a), np.sin(x - x_a), np.cos(y), np.sin(y)
    return cx * cy + z, -sx * cy + z, -cx * sy + z


def offset_mode_pattern(x, y, kappa=KAPPA, x_a=X_A):
    """G = cos(x - x_a) sin 2y and its gradient (one Fourier mode, largest midway between the lines of maximum shear and
    of maximum velocity; kappa unused)."""
    z = np.zeros(np.broadcast(x, y).shape)
    cx, sx, c2, s2 = np.cos(x - x_a), np.sin(x - x_a), np.cos(2.0 * y), np.sin(2.0 * y)
    return cx * s2 + z, -sx * s2 + z, 2.0 * cx * c2 + z


HEAT_PATTERNS = dict(spots=spot_pattern, offset_spots=offset_spot_pattern, mode=mode_pattern,
                     offset_mode=offset_mode_pattern)


def _one(t):
    return 1.0


def _zero(t):
    return 0.0


def kolmogorov_ic(X, Y):
    """The Kolmogorov flow u = sin y, v = 0, th = 0 (p = 0), held steady by the force (Re^-1 sin y, 0)."""
    z = np.zeros(np.broadcast(X, Y).shape)
    return dict(u=np.sin(Y) + z, v=z.copy(), th=z.copy())


def rest(X, Y):
    """Rest: u = v = th = 0 (p = 0)."""
    z = np.zeros(np.broadcast(X, Y).shape)
    return dict(u=z, v=z.copy(), th=z.copy())


# ------------------------------------------------------------------ DNS4, DNS13: pulses on a forced shear flow
def bump(s, order: int = 0):
    """b(s) = exp(1 - 1/(1 - s^2)) on |s| < 1 (0 outside) and its first / second derivative (order 1, 2): a
    C-infinity profile that vanishes with all its derivatives at |s| = 1. Scalar in -> float out; array in -> array."""
    scalar = np.ndim(s) == 0
    s = np.atleast_1d(np.asarray(s, np.float64))
    out = np.zeros(s.shape)
    m = np.abs(s) < 1.0
    if m.any():
        sm = s[m]
        r = 1.0 / ((1.0 - sm) * (1.0 + sm))                              # 1 / (1 - s^2)
        b = np.exp(1.0 - r)
        if order == 0:
            v = b
        elif order == 1:
            v = -2.0 * sm * r * r * b
        elif order == 2:
            v = (4.0 * sm * sm * r ** 4 - 2.0 * r * r - 8.0 * sm * sm * r ** 3) * b
        else:
            raise ValueError(order)
        out[m] = v
    return float(out[0]) if scalar else out


@dataclass(frozen=True)
class Pulse:
    """One pulse: the unit-integral time profile w(t) = b((t - t_c)/(tau/2)) / (C_B tau/2), exactly zero outside its
    forcing interval [t_c - tau/2, t_c + tau/2], with heat Theta (the temperature excess the pulse would give a spot
    centre without transport) and torque Omega (the vorticity excess it would give a spot centre)."""
    t_c: float
    tau: float
    theta: float = 0.0
    omega: float = 0.0

    @property
    def h(self) -> float:
        return 0.5 * self.tau

    @property
    def interval(self):
        return (self.t_c - self.h, self.t_c + self.h)

    def w(self, t):
        return bump((np.asarray(t, np.float64) - self.t_c) / self.h) / (C_B * self.h)

    def dw(self, t):
        return bump((np.asarray(t, np.float64) - self.t_c) / self.h, 1) / (C_B * self.h * self.h)

    def d2w(self, t):
        return bump((np.asarray(t, np.float64) - self.t_c) / self.h, 2) / (C_B * self.h ** 3)


def pulse_terms(pulses, kappa=KAPPA, x_a=X_A):
    """Solver terms of the Kolmogorov flow and its pulses at Re: the steady force (Re^-1 sin y, 0), then per pulse the
    heat w(t) Theta G and the torque w(t) (Omega / (2 kappa)) (G_y, -G_x) (-lap g = 2 kappa g at a spot centre)."""
    def terms(Re):
        Re = float(Re)
        out = [(_one, _zero, _zero, lambda X, Y: np.sin(Y) / Re, None, None)]
        for p in pulses:
            if not (p.theta or p.omega):
                continue
            q = (lambda X, Y, th=p.theta: th * spot_pattern(X, Y, kappa, x_a)[0]) if p.theta else None
            c = p.omega / (2.0 * kappa)
            fx = (lambda X, Y, c=c: c * spot_pattern(X, Y, kappa, x_a)[2]) if p.omega else None
            fy = (lambda X, Y, c=c: -c * spot_pattern(X, Y, kappa, x_a)[1]) if p.omega else None
            out.append((p.w, p.dw, p.d2w, fx, fy, q))
        return out
    return terms


def pulse_forcing(pulses, kappa=KAPPA, x_a=X_A):
    """The forcing of pulse_terms in closed form at scattered points: (X, t, Re) -> dict(fx, fy, q); Re (a scalar or
    one value per point) is required."""
    def f(X, t, Re=None):
        if Re is None:
            raise ValueError("the Kolmogorov force depends on Re: the forcing needs the Re of the points")
        x, y = (np.asarray(a, np.float64) for a in X)
        t = np.asarray(t, np.float64)
        z = np.zeros(np.broadcast(x, y, t, np.asarray(Re, np.float64)).shape)
        fx = np.sin(y) / np.asarray(Re, np.float64) + z
        fy = z.copy()
        q = z.copy()
        act = [p for p in pulses if p.theta or p.omega]
        if act:
            G, Gx, Gy = spot_pattern(x, y, kappa, x_a)
            for p in act:
                w = p.w(t)
                if p.theta:
                    q = q + w * (p.theta * G)
                if p.omega:
                    c = p.omega / (2.0 * kappa)
                    fx = fx + w * (c * Gy)
                    fy = fy + w * (-c * Gx)
        return dict(fx=fx, fy=fy, q=q)
    return f


VORTEX_PULSE = dict(tau=4.0, theta=0.01, omega_v=0.05, R=22.8)      # DNS4
PULSE_TRAIN = dict(tau=8.0, theta=0.01, n_pulses=4, T=48.6)          # DNS13: theta is the heat of the four pulses


PULSE_IC_TEXT = "the Kolmogorov flow u = sin y, v = 0, th = 0 (Re-independent); p(t=0) = 0"
PULSE_FORCING_TEXT = ("f = (Re^-1 sin y, 0) (the force that holds the Kolmogorov flow u = sin y; Re-dependent) + sum "
                      "over the pulses k of w_k(t) (Omega_k / (2 kappa)) (d_y G, -d_x G); q = sum_k w_k(t) Theta_k G; "
                      "G = 4 exp(-2 kappa) sinh(kappa cos(x - x_a)) sinh(kappa cos y); w_k(t) = b((t - t_c,k)/(tau/2)) / "
                      "(C_B tau/2), b(s) = exp(1 - 1/(1 - s^2)) on |s| < 1; parameters in parameters.case_params "
                      "(closed form: dns/flows.pulse_forcing)")


def pulse_params(pulses, **kw):
    return dict(U0=1.0, kappa=KAPPA, x_a=X_A, C_B=C_B, **kw,
                pulses=[dict(t_c=p.t_c, tau=p.tau, theta=p.theta, omega_v=p.omega) for p in pulses],
                pattern="G = 4 exp(-2 kappa) sinh(kappa cos(x - x_a)) sinh(kappa cos y) (four spots, signs + - - +)",
                profile="w(t) = b((t - t_c)/(tau/2)) / (C_B tau/2), b(s) = exp(1 - 1/(1 - s^2)) on |s| < 1")


def vortex_pulse_flow():
    c = VORTEX_PULSE
    T = 2.0 * c["R"] + c["tau"]                                       # 49.6
    pulses = [Pulse(t_c=0.5 * T, tau=c["tau"], theta=c["theta"], omega=c["omega_v"])]
    return DNSFlow(
        key="DNS4_vortex_heat_pulse", label="DNS4",
        title="torque-and-heat pulse in a forced shear (Kolmogorov) flow, passive temperature (Ri 0)",
        analogue="a transient injection of swirl and heat into a steady shear flow, sheared out and mixed by it",
        Ri=0.0, N2=0.0, Pr=1.0, T=T,
        T_rule=("T = 2 R + tau = 49.6: the pulse (tau = 4) is centred in the record, with R = 22.8 of steady flow "
                "before it and of recovery after it; R is the time after the pulse until the deviation of every "
                "sensed field group (velocity, pressure, temperature) from the base flow, RMS over the 32 training "
                "sensors, stays within 5% of its largest value, at all four training Re"),
        ic=kolmogorov_ic, re_terms=pulse_terms(pulses), forcing_np=pulse_forcing(pulses), kind="pulses",
        ic_text=PULSE_IC_TEXT, forcing_text=PULSE_FORCING_TEXT,
        params=dict(pulse_params(pulses, tau=c["tau"], theta=c["theta"], omega_v=c["omega_v"], R=c["R"],
                                 schedule="single"),
                    T_rule_values=dict(R=c["R"], tau=c["tau"], t_c=0.5 * T)))


def pulse_train_flow():
    c = PULSE_TRAIN
    T = c["T"]
    pulses = [Pulse(t_c=float((2 * k - 1) * T / 8.0), tau=c["tau"], theta=c["theta"] * 0.25, omega=0.0)
              for k in range(1, 5)]
    last = pulses[-1].interval[1]
    return DNSFlow(
        key="DNS13_heat_pulse_train", label="DNS13",
        title="train of four heat-release pulses on the shear lines of a forced shear (Kolmogorov) flow (Ri 1)",
        analogue="repeated short heat-release excursions in a steady sheared flow",
        Ri=1.0, N2=0.0, Pr=1.0, T=T,
        T_rule=("T = 48.6: four heat pulses of duration tau = 8, each carrying a quarter of the heat Theta = 0.01, "
                "centred at T/8, 3T/8, 5T/8 and 7T/8 (one in each quarter of the record); the record ends %.3f after "
                "the end of the last pulse" % (T - last)),
        ic=kolmogorov_ic, re_terms=pulse_terms(pulses), forcing_np=pulse_forcing(pulses), kind="pulses",
        ic_text=PULSE_IC_TEXT, forcing_text=PULSE_FORCING_TEXT,
        params=dict(pulse_params(pulses, tau=c["tau"], theta=c["theta"], n_pulses=c["n_pulses"], schedule="train4"),
                    T_rule_values=dict(tau=c["tau"], centres=[p.t_c for p in pulses], quiet_after_last=T - last)))


# ------------------------------------------------------------------ DNS5-DNS9: pulsating shear flows from rest
SYSTOLIC_N = 6                      # harmonics of the systolic waveform
SYSTOLIC_WIDTH = 0.35               # c_n = exp(-(SYSTOLIC_WIDTH n)^2 / 2)


def zeromean_norm():
    """(M, s*): M = max_s |f(s)|, f(s) = sin s - 2 sin 2s, attained at s* (cos s* = (1 - sqrt 129) / 16, M = 2.7358...).
    The largest |f| on the grid k pi / 4096 of [0, pi] brackets the maximum; bisection on the sign of d|f|/ds shrinks
    the bracket until it cannot shrink; M is the larger |f| at its two ends."""

    def f(s):
        return math.sin(s) - 2.0 * math.sin(2.0 * s)

    def df(s):
        return math.cos(s) - 4.0 * math.cos(2.0 * s)

    grid = np.linspace(0.0, np.pi, 4097)
    i = int(np.argmax(np.abs(np.sin(grid) - 2.0 * np.sin(2.0 * grid))))
    lo, hi = float(grid[i - 1]), float(grid[i + 1])
    sg = 1.0 if f(float(grid[i])) > 0.0 else -1.0
    while True:
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if sg * df(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    s = lo if abs(f(lo)) >= abs(f(hi)) else hi
    return abs(f(s)), s


ZEROMEAN_M, ZEROMEAN_S = zeromean_norm()


def systolic_coefficients(n=SYSTOLIC_N, width=SYSTOLIC_WIDTH):
    """c_n = exp(-(width n)^2 / 2), n = 1..N."""
    return np.exp(-(width * np.arange(1, n + 1, dtype=np.float64)) ** 2 / 2.0)


def systolic_zero(c):
    """phi_z, the smallest positive zero of g(phi) = sum_n c_n cos(n phi): bracketed on a grid of pi/4096 and refined
    by bisection until the bracket cannot shrink (the endpoint with the smaller |g|)."""
    nn = np.arange(1, c.size + 1, dtype=np.float64)

    def g(p):
        return float(np.sum(c * np.cos(nn * p)))

    grid = np.linspace(0.0, np.pi, 4097)
    vals = np.array([g(p) for p in grid])
    i = int(np.nonzero(vals <= 0.0)[0][0])
    lo, hi = float(grid[i - 1]), float(grid[i])
    while True:
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return lo if abs(g(lo)) <= abs(g(hi)) else hi


def waveform_harmonics(name, omega):
    """(b_j, Omega_j, beta_j) of a0(t) / U = sum_j b_j sin(Omega_j t + beta_j), and a description:
    zeromean  (sin(omega t) - 2 sin(2 omega t)) / M: zero mean, a0(0) = 0, and a fluid displacement
              int_0^t a0 = U (cos(2 omega t) - cos(omega t)) / (omega M) that oscillates about the start
    systolic  (1/S) sum_{n=1..6} c_n cos(n (omega t - phi_z)), S = sum_n c_n: zero mean, a0(0) = 0, one sharp peak
              a0 = U per period at t = phi_z / omega and a plateau of about -0.15 U between the peaks."""
    omega = float(omega)
    if name == "zeromean":
        M = ZEROMEAN_M
        return ((1.0 / M, omega, 0.0), (-2.0 / M, 2.0 * omega, 0.0)), dict(name=name, n_harmonics=2, M=M,
                                                                            s_at_max=ZEROMEAN_S)
    if name == "systolic":
        c = systolic_coefficients()
        S = float(np.sum(c))
        phz = systolic_zero(c)
        h = tuple((float(c[n - 1]) / S, n * omega, 0.5 * np.pi - n * phz) for n in range(1, c.size + 1))
        return h, dict(name=name, n_harmonics=int(c.size), width=SYSTOLIC_WIDTH, c=c.tolist(), S=S, phi_z=phz,
                       t_peak=phz / omega, t_peak_over_P=phz / TWO_PI)
    raise ValueError(f"unknown waveform {name!r}")


def pulsating_terms(U, Theta, harmonics, heat_pattern, kappa=KAPPA, x_a=X_A):
    """Solver terms (Re-independent): per harmonic the momentum source cos(Omega_j t + beta_j) (U b_j Omega_j sin y, 0)
    (= a0'(t) (sin y, 0)), then per harmonic the heat sin(Omega_j t + beta_j) Theta b_j G (= (Theta / U) a0(t) G)."""
    mom = tuple((U * b * Om, Om, be) for b, Om, be in harmonics)
    heat = tuple((Theta * b, Om, be) for b, Om, be in harmonics)
    gfun = HEAT_PATTERNS[heat_pattern]

    def terms(Re):
        out = []
        if U:
            for A, Om, be in mom:
                out.append((lambda t, Om=Om, be=be: np.cos(Om * t + be),
                            lambda t, Om=Om, be=be: -Om * np.sin(Om * t + be),
                            lambda t, Om=Om, be=be: -(Om * Om) * np.cos(Om * t + be),
                            lambda X, Y, A=A: A * np.sin(Y) + np.zeros(np.broadcast(X, Y).shape), None, None))
        if Theta:
            for B, Om, be in heat:
                out.append((lambda t, Om=Om, be=be: np.sin(Om * t + be),
                            lambda t, Om=Om, be=be: Om * np.cos(Om * t + be),
                            lambda t, Om=Om, be=be: -(Om * Om) * np.sin(Om * t + be),
                            None, None, lambda X, Y, B=B: B * gfun(X, Y, kappa, x_a)[0]))
        return out
    return terms


def pulsating_forcing(U, Theta, harmonics, heat_pattern, kappa=KAPPA, x_a=X_A):
    """The forcing of pulsating_terms in closed form at scattered points: (X, t, Re) -> dict(fx, fy, q) (Re unused)."""
    mom = tuple((U * b * Om, Om, be) for b, Om, be in harmonics)
    heat = tuple((Theta * b, Om, be) for b, Om, be in harmonics)
    gfun = HEAT_PATTERNS[heat_pattern]

    def f(X, t, Re=None):
        x, y = (np.asarray(a, np.float64) for a in X)
        t = np.asarray(t, np.float64)
        z = np.zeros(np.broadcast(x, y, t).shape)
        fx = z.copy()
        fy = z.copy()
        q = z.copy()
        if U:
            sy = np.sin(y)
            for A, Om, be in mom:
                a = np.cos(Om * t + be)
                fx = fx + a * (A * sy)
        if Theta:
            G = gfun(x, y, kappa, x_a)[0]
            for B, Om, be in heat:
                q = q + np.sin(Om * t + be) * (B * G)
        return dict(fx=fx, fy=fy, q=q)
    return f


PULSATING = dict(U=1.0, omega=0.6, Theta=0.04, Ri=1.0, N2=0.04, kappa=KAPPA, x_a=X_A)
_RECIPROCATING = ("a reciprocating flow (the fluid moves back and forth about a fixed position with no net "
                  "displacement, as in a regenerator or an oscillating-flow heat exchanger) ")
PULSATING_FLOWS = (   # key, label, waveform, heat pattern, T / P, title, analogue
    ("DNS5_pulsing_shear_mode", "DNS5", "zeromean", "mode", 4.5,
     "pulsating shear flow whose fluid displacement oscillates about the start, with a smooth heat release in phase "
     "with the flow, strongest on the lines of maximum shear, weakly stratified, from rest",
     _RECIPROCATING + "through a smoothly distributed heat source, strongest on its high-shear layers, that oscillates "
                      "with the flow"),
    ("DNS6_pulsing_shear_spots", "DNS6", "zeromean", "spots", 4.5,
     "pulsating shear flow whose fluid displacement oscillates about the start, with a heat release in phase with the "
     "flow in four spots on the lines of maximum shear, weakly stratified, from rest",
     _RECIPROCATING + "past localized heat sources on its high-shear layers that oscillate with the flow"),
    ("DNS7_pulsing_offset_mode", "DNS7", "zeromean", "offset_mode", 4.5,
     "pulsating shear flow whose fluid displacement oscillates about the start, with a smooth heat release in phase "
     "with the flow, strongest midway between the lines of maximum shear and of maximum velocity, weakly stratified, "
     "from rest",
     _RECIPROCATING + "through a smoothly distributed heat source, strongest between its high-shear layers and its "
                      "core, that oscillates with the flow"),
    ("DNS8_systolic_shear_spots", "DNS8", "systolic", "spots", 4.0,
     "shear flow driven by a systolic pulse waveform with a heat release in phase with the flow in four spots on the "
     "lines of maximum shear, weakly stratified, from rest",
     "a pulsatile flow with one sharp systolic pulse per cycle (a cardiac-like waveform) carrying an oscillating heat "
     "release"),
    ("DNS9_pulsing_offset_spots", "DNS9", "zeromean", "offset_spots", 4.5,
     "pulsating shear flow whose fluid displacement oscillates about the start, with a heat release in phase with the "
     "flow in eight spots midway between the lines of maximum shear and of maximum velocity, weakly stratified, from "
     "rest",
     _RECIPROCATING + "past localized heat sources set between its high-shear layers and its core that oscillate "
                      "with the flow"),
)
HEAT_PATTERN_TEXT = dict(
    spots="G = 4 exp(-2 kappa) sinh(kappa cos(x - x_a)) sinh(kappa cos y) (four spots on y = 0 and y = pi, signs + - - +)",
    offset_spots=("G = 4 exp(-2 kappa) sinh(kappa cos(x - x_a)) (cosh(kappa cos(y - pi/4)) - cosh(kappa cos(y - "
                  "3 pi/4))) (eight spots on the lines y = pi/4 + j pi/2, signs of cos(x - x_a) sin 2y)"),
    mode="G = cos(x - x_a) cos y (one Fourier mode, largest on the lines of maximum shear y = 0 and y = pi)",
    offset_mode="G = cos(x - x_a) sin 2y (one Fourier mode, largest on the lines y = pi/4 + j pi/2)")
WAVEFORM_TEXT = dict(
    zeromean="a0(t) = U (sin(omega t) - 2 sin(2 omega t)) / M, M = max_s |sin s - 2 sin 2s| = 2.7358",
    systolic=("a0(t) = (U / S) sum_{n=1..6} c_n cos(n (omega t - phi_z)), c_n = exp(-(0.35 n)^2 / 2), S = sum_n c_n, "
              "phi_z the smallest positive zero of sum_n c_n cos(n phi)"))


def pulsating_flow(key, label, waveform, heat_pattern, T_P, title, analogue):
    c = PULSATING
    harm, info = waveform_harmonics(waveform, c["omega"])
    P = TWO_PI / float(c["omega"])
    T = T_P * P
    n_text = {4.0: "four", 4.5: "four and a half"}[T_P]
    return DNSFlow(
        key=key, label=label, title=title, analogue=analogue, Ri=c["Ri"], N2=c["N2"], Pr=1.0, T=float(T),
        T_rule=("T = %g P = %.2f: %s forcing periods from rest (P = 2 pi / omega, omega = 0.6)" % (T_P, T, n_text)),
        ic=rest, re_terms=pulsating_terms(c["U"], c["Theta"], harm, heat_pattern),
        forcing_np=pulsating_forcing(c["U"], c["Theta"], harm, heat_pattern), kind="pulsating",
        ic_text="rest: u = v = th = 0 (Re-independent); p(t=0) = 0",
        forcing_text=("f = a0'(t) (sin y, 0), %s; q = (Theta / U) a0(t) G (heat released in phase with the forced "
                      "velocity), %s; U = 1, omega = 0.6, Theta = 0.04, kappa = 6.25, x_a = pi/2; harmonics in "
                      "parameters.case_params (closed form: dns/flows.pulsating_forcing; Re-independent). Without heat "
                      "the response from rest is u = a(t) sin y, v = p = th = 0, a' + a / Re = a0'(t), a(0) = 0"
                      % (WAVEFORM_TEXT[waveform], HEAT_PATTERN_TEXT[heat_pattern])),
        params=dict(c, T_P=T_P, period=P, waveform=waveform, heat_pattern=heat_pattern,
                    harmonics=[list(h) for h in harm], waveform_info=info,
                    momentum_source="f = a0'(t) (sin y, 0)", waveform_formula=WAVEFORM_TEXT[waveform],
                    heat_source="q = (Theta / U) a0(t) G (heat release in phase with the forced velocity)",
                    heat_pattern_formula=HEAT_PATTERN_TEXT[heat_pattern],
                    T_rule_values=dict(omega=c["omega"], period=P, T_P=T_P)))


# ------------------------------------------------------------------ DNS10-DNS12, DNS14, DNS15: components
def I0e(k):
    """exp(-k) I_0(k), the domain mean of exp(k (cos x - 1)) (1 for k = 0)."""
    return float(ive(0, float(k)))


def vm(x, y, x0, y0, kx, ky):
    """Anisotropic periodic von Mises bump exp(kx (cos(x - x0) - 1) + ky (cos(y - y0) - 1)) (radii kx^-1/2, ky^-1/2);
    domain mean I0e(kx) I0e(ky)."""
    return np.exp(kx * (np.cos(x - x0) - 1.0) + ky * (np.cos(y - y0) - 1.0))


def xprofile(xi, c0, s, c):
    """X(xi) = c0 + sum_j (s_j sin(j xi) + c_j cos(j xi)), j = 1..len(s)."""
    out = c0 + np.zeros(np.shape(xi))
    for j, (sj, cj) in enumerate(zip(s, c), start=1):
        if sj:
            out = out + sj * np.sin(j * xi)
        if cj:
            out = out + cj * np.cos(j * xi)
    return out


def shape_value(term, x, y, shift=0.0):
    """One temperature term at points, minus its exact domain mean: 'vm' amp vm(x, y; x0, y0, kx, ky); 'xvm'
    amp X(x - x0 - shift) exp(ky (cos(y - y0) - 1)) (shift = c t moves the x-profile of a travelling term)."""
    sh = term["shape"]
    a = term["amp"]
    z = np.zeros(np.broadcast(x, y).shape)
    if sh == "vm":
        return a * (vm(x, y, term["x0"], term["y0"], term["kx"], term["ky"]) - I0e(term["kx"]) * I0e(term["ky"])) + z
    if sh == "xvm":
        X = xprofile(x - term["x0"] - shift, term["c0"], term["s"], term["c"])
        Y = np.exp(term["ky"] * (np.cos(y - term["y0"]) - 1.0))
        return a * (X * Y - term["c0"] * I0e(term["ky"])) + z
    raise ValueError(f"unknown shape {sh!r}")


def components_ic(U0, theta0):
    """u = U0 sin y, v = 0, th = the sum of the initial temperature terms."""
    def ic(X, Y):
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64)
        z = np.zeros(np.broadcast(X, Y).shape)
        u, v, th = z.copy(), z.copy(), z.copy()
        if U0:
            u = u + U0 * np.sin(Y)
        for t in theta0:
            th = th + shape_value(t, X, Y)
        return dict(u=u, v=v, th=th)
    return ic


def _const(v):
    return lambda t, v=v: v


def components_terms(U0, heat):
    """Solver terms: the force (U0 Re^-1 sin y, 0) that holds u = U0 sin y steady (Re-dependent), then the heat
    sources: 'step' (on from t = 0) or 'travel' (an 'xvm' term whose x-profile moves at speed c, split exactly into
    cos(j c t) and sin(j c t) parts)."""
    def terms(Re):
        Re = float(Re)
        out = []
        if U0:
            out.append((_const(1.0), _const(0.0), _const(0.0),
                        lambda X, Y, U0=U0, Re=Re: U0 * np.sin(Y) / Re + np.zeros(np.broadcast(X, Y).shape),
                        None, None))
        for h in heat:
            if not h["amp"]:
                continue
            if h["profile"] == "travel":              # X(xi - c t) = sum_j [cos(j c t) X_j(xi) + sin(j c t) X~_j(xi)]
                cs = float(h["speed"])
                if h["c0"]:
                    hh = dict(h, s=[0.0] * len(h["s"]), c=[0.0] * len(h["c"]))
                    out.append((_const(1.0), _const(0.0), _const(0.0), None, None,
                                lambda X, Y, hh=hh: shape_value(hh, X, Y)))
                for j, (sj, cj) in enumerate(zip(h["s"], h["c"]), start=1):
                    if not (sj or cj):
                        continue
                    w = j * cs
                    base = dict(h, c0=0.0, s=[0.0] * len(h["s"]), c=[0.0] * len(h["c"]))
                    t1 = dict(base); t1["s"] = list(base["s"]); t1["c"] = list(base["c"])
                    t1["s"][j - 1], t1["c"][j - 1] = sj, cj                     # cos(w t) (s_j sin + c_j cos)
                    t2 = dict(base); t2["s"] = list(base["s"]); t2["c"] = list(base["c"])
                    t2["s"][j - 1], t2["c"][j - 1] = cj, -sj                    # sin(w t) (c_j sin - s_j cos)
                    out.append((lambda t, w=w: np.cos(w * t), lambda t, w=w: -w * np.sin(w * t),
                                lambda t, w=w: -(w * w) * np.cos(w * t), None, None,
                                lambda X, Y, t1=t1: shape_value(t1, X, Y)))
                    out.append((lambda t, w=w: np.sin(w * t), lambda t, w=w: w * np.cos(w * t),
                                lambda t, w=w: -(w * w) * np.sin(w * t), None, None,
                                lambda X, Y, t2=t2: shape_value(t2, X, Y)))
                continue
            if h["profile"] != "step":
                raise ValueError(h["profile"])
            out.append((_const(1.0), _const(0.0), _const(0.0), None, None, lambda X, Y, h=h: shape_value(h, X, Y)))
        return out
    return terms


def components_forcing(U0, heat):
    """The forcing of components_terms in closed form at scattered points: (X, t, Re) -> dict(fx, fy, q); Re is
    required where U0 is not zero."""
    def f(X, t, Re=None):
        x, y = (np.asarray(a, np.float64) for a in X)
        t = np.asarray(t, np.float64)
        if U0 and Re is None:
            raise ValueError("the Kolmogorov force depends on Re: the forcing needs the Re of the points")
        shp = np.broadcast(x, y, t, np.asarray(0.0 if Re is None else Re, np.float64)).shape
        z = np.zeros(shp)
        fx, fy, q = z.copy(), z.copy(), z.copy()
        if U0:
            fx = fx + U0 * np.sin(y) / np.asarray(Re, np.float64)
        for h in heat:
            if not h["amp"]:
                continue
            if h["profile"] == "travel":
                q = q + shape_value(h, x, y, shift=float(h["speed"]) * t)
            else:
                q = q + shape_value(h, x, y)
        return dict(fx=fx + z, fy=fy + z, q=q + z)
    return f


FRONT_NORM = 4.0 / (3.0 * math.sqrt(3.0))     # 1 / max(sin xi + sin(2 xi) / 2), attained at xi = pi / 3
PI = np.pi


def components_flows():
    """DNS10, DNS11, DNS12, DNS14 and DNS15: each a sum of closed-form components (base shear U0 sin y, initial
    temperature terms, heat sources); T from each flow's physical time unit."""
    pair_r, pair_theta = 0.5, 0.0078125
    U_b = math.sqrt(1.0 * pair_theta * pair_r)          # buoyancy velocity (Ri Theta r)^1/2 of a pocket
    specs = [
        dict(key="DNS10_travelling_heat", label="DNS10", Ri=1.0, N2=0.25, U0=0.0, theta0=[],
             heat=[dict(shape="xvm", x0=0.5 * PI, c0=0.0, s=[0.0], c=[1.0], y0=PI, ky=4.0, amp=0.01,
                        profile="travel", speed=0.3)],
             T=2.0 * TWO_PI / 0.3,
             ic_text="rest: u = v = th = 0 (Re-independent); p(t=0) = 0",
             forcing_text=("q = Q cos(x - pi/2 - c t) exp(4 (cos(y - pi) - 1)), Q = 0.01, c = 0.3: a heating-cooling "
                           "pattern, one wavelength across the box, in a band about y = pi, travelling in x from t = 0 "
                           "(closed form: dns/flows.components_forcing)"),
             T_rule="T = 2 P_s = 41.89, P_s = 2 pi / c the time in which the pattern passes a fixed point (c = 0.3)",
             T_rule_values=dict(c=0.3, P_s=TWO_PI / 0.3, n_passages=2),
             title="a heating-cooling pattern travelling through a stably stratified fluid (internal waves forced by "
                   "a moving heat load), from rest",
             analogue="a moving heat load (a heated body or a travelling heater) in a thermally stratified pool"),
        dict(key="DNS11_jet_front", label="DNS11", Ri=1.0, N2=0.0, U0=0.3,
             theta0=[dict(shape="xvm", x0=PI, c0=0.0, s=[1.0, 0.5], c=[0.0, 0.0], y0=0.5 * PI, ky=4.0,
                          amp=1.0 * FRONT_NORM * 0.002)],
             heat=[], T=2.0 * TWO_PI / 0.3,
             ic_text=("u = U0 sin y (U0 = 0.3, a jet with its core at y = pi/2), v = 0, th = Theta (4 / (3 sqrt 3)) "
                      "(sin xi + sin(2 xi) / 2) exp(4 (cos(y - pi/2) - 1)), xi = x - pi, Theta = 0.002: a temperature "
                      "front across the jet core, steepest at x = pi (Re-independent); p(t=0) by dns/simulate.ic_fields"),
             forcing_text=("f = (U0 Re^-1 sin y, 0), U0 = 0.3 (the force that holds the jet; Re-dependent) (closed "
                           "form: dns/flows.components_forcing)"),
             T_rule="T = 2 L / U0 = 41.89, two transits of the jet core around the box (L = 2 pi, U0 = 0.3)",
             T_rule_values=dict(U0=0.3, L=TWO_PI, n_transits=2),
             title="a temperature front carried around the periodic box by a jet (the core of a steady shear flow)",
             analogue="a thermal front (a hot-cold interface after a temperature step) carried around a loop by the "
                      "flow"),
        dict(key="DNS12_patch_collapse", label="DNS12", Ri=1.0, N2=0.25, U0=0.0,
             theta0=[dict(shape="vm", x0=PI, y0=PI, kx=4.0, ky=4.0, amp=0.03)], heat=[],
             T=3.0 * TWO_PI / math.sqrt(1.0 * 0.25),
             ic_text=("rest, th = Theta (g - mean g), g = exp(4 (cos(x - pi) - 1) + 4 (cos(y - pi) - 1)) (radius 0.5), "
                      "Theta = 0.03: a warm patch at the box centre (Re-independent); p(t=0) by dns/simulate.ic_fields"),
             T_rule="T = 3 (2 pi / N) = 37.70, three buoyancy periods (N = (Ri N2)^1/2 = 0.5)",
             T_rule_values=dict(N=0.5, buoyancy_period=TWO_PI / 0.5, n_periods=3),
             title="a warm patch released in a stably stratified fluid: buoyancy oscillation and internal-wave "
                   "radiation",
             analogue="the collapse of a warm region in a stratified pool after a transient (internal-wave "
                      "adjustment)"),
        dict(key="DNS14_thermal_pair", label="DNS14", Ri=1.0, N2=0.0, U0=0.0,
             theta0=[dict(shape="vm", x0=PI - 0.9, y0=PI, kx=4.0, ky=4.0, amp=pair_theta),
                     dict(shape="vm", x0=PI + 0.9, y0=PI, kx=4.0, ky=4.0, amp=-pair_theta)], heat=[],
             T=5.0 * pair_r / U_b,
             ic_text=("rest, th = Theta (g(pi - 0.9, pi) - g(pi + 0.9, pi)), g(x0, y0) = exp(4 (cos(x - x0) - 1) + "
                      "4 (cos(y - y0) - 1)) (radius 0.5), Theta = 1/128: a warm and a cold pocket 1.8 apart "
                      "(Re-independent); p(t=0) by dns/simulate.ic_fields"),
             T_rule=("T = 5 tau_b = 40, tau_b = r / U_b = 8, r = 0.5 the pocket radius and U_b = (Ri Theta r)^1/2 = "
                     "0.0625 the buoyancy velocity (Theta = 1/128)"),
             T_rule_values=dict(r=pair_r, U_b=U_b, tau_b=pair_r / U_b, n_buoyancy_times=5),
             title="a warm and a cold pocket released side by side: a rising and a sinking thermal passing each other",
             analogue="hot and cold slugs side by side (thermal striping at a mixing tee)"),
        dict(key="DNS15_counterflow_heat", label="DNS15", Ri=0.0, N2=0.0, U0=1.0, theta0=[],
             heat=[dict(shape="xvm", x0=PI, c0=1.0, s=[0.0], c=[1.0], y0=0.5 * PI, ky=4.0, amp=0.01, profile="step"),
                   dict(shape="xvm", x0=PI, c0=1.0, s=[0.0], c=[1.0], y0=1.5 * PI, ky=4.0, amp=-0.01,
                        profile="step")],
             T=6.0 * TWO_PI / 1.0,
             ic_text="u = U0 sin y (U0 = 1), v = 0, th = 0 (Re-independent); p(t=0) = 0",
             forcing_text=("f = (U0 Re^-1 sin y, 0), U0 = 1 (the force that holds the shear flow; Re-dependent); q = Q "
                           "(1 + cos(x - pi)) (exp(4 (cos(y - pi/2) - 1)) - exp(4 (cos(y - 3 pi/2) - 1))), Q = 0.01, on "
                           "from t = 0: heating of the stream at y = pi/2 (u = +1) and cooling of the counterflowing "
                           "stream at y = 3 pi/2 (closed form: dns/flows.components_forcing)"),
             T_rule="T = 6 L / U0 = 37.70, six transits of a stream through the box (L = 2 pi, U0 = 1)",
             T_rule_values=dict(U0=1.0, L=TWO_PI, n_transits=6),
             title="counterflowing streams of a steady shear flow, one heated and one cooled from t = 0, passive "
                   "temperature (Ri 0, forced convection)",
             analogue="a counter-flow heat exchanger switched on: a heated and a cooled stream flowing past each other"),
    ]
    out = []
    for c in specs:
        omega = max([abs(float(h.get("speed", 0.0))) for h in c["heat"] if h["profile"] == "travel"] + [0.0])
        out.append(DNSFlow(
            key=c["key"], label=c["label"], title=c["title"], analogue=c["analogue"], Ri=c["Ri"], N2=c["N2"], Pr=1.0,
            T=float(c["T"]), T_rule=c["T_rule"], ic=components_ic(c["U0"], c["theta0"]),
            re_terms=components_terms(c["U0"], c["heat"]), forcing_np=components_forcing(c["U0"], c["heat"]),
            kind="components", ic_text=c["ic_text"], forcing_text=c.get("forcing_text", "none"),
            params=dict(U0=c["U0"], theta0=c["theta0"], heat=c["heat"], omega=omega,
                        T_rule_values=c["T_rule_values"])))
    return out


def make_flows() -> dict[str, DNSFlow]:
    rules = horizons()
    flows = [
        DNSFlow(key="DNS1_osc_heat", label="DNS1",
                title="oscillating heat release in a stably stratified fluid, from rest",
                analogue="condensation oscillation (chugging) heat release in a stratified suppression pool", Ri=1.0,
                N2=1.0, Pr=1.0, T=0.0, T_rule="", ic=osc_heat_ic, forcing_terms=_osc_heat_terms(),
                forcing_np=osc_heat_forcing_np, params=dict(OSC_HEAT),
                forcing_text=("q = Q (g - mean g) cos(omega t), g = exp(kappa (cos(x - pi) + cos(y - pi) - 2)), Q 0.6, "
                              "omega 0.6, kappa 4 (closed form: dns/flows.osc_heat_forcing_np)")),
        DNSFlow(key="DNS2_hot_spot", label="DNS2",
                title="buoyant hot-spot release from rest (thermal plume start-up)",
                analogue="start-up of a thermal plume above a hot spot", Ri=1.0, N2=0.0, Pr=1.0, T=0.0, T_rule="",
                ic=hot_spot_ic, params=dict(HOT_SPOT)),
        DNSFlow(key="DNS3_vortices_passive", label="DNS3",
                title="decaying heated vortices, passive temperature (Ri 0, forced convection)",
                analogue="decay of thermal mixing by the residual vortices after a pump trip in a plenum or pool "
                         "(forced convection)", Ri=0.0, N2=0.0, Pr=1.0, T=0.0, T_rule="", ic=vortices_ic,
                params=dict(modes=VORTEX_MODES, rng_seed=7)),
    ]
    for f in flows:
        r = rules[f.key]
        f.T, f.T_rule = float(r["T"]), r["rule"]
        f.params["T_rule_values"] = r["value"]
    flows += [vortex_pulse_flow()] + [pulsating_flow(*spec) for spec in PULSATING_FLOWS] + components_flows()
    flows.append(pulse_train_flow())
    order = ["DNS%d" % i for i in range(1, 16)]
    flows.sort(key=lambda f: order.index(f.label))
    return {f.key: f for f in flows}


FLOWS = make_flows()
