"""The 15 DNS flows (DNS1 ... DNS15) as flows that WANO trains and evaluates on, served from the data that
dns/generate.py writes (or the packed copy of dns/deposit.py) in WANO_DATA_DIR/dns/<key>/.

A DNS flow is a ``Case`` whose ``fields`` reads the DNS data, never a closed form, through three routes:
  1  a training sensor (the 32 Sobol sensors of seed 4242) at a training Re (index 1, 3, 5, 7), at any time in
     [-dt, T] of the stored series: quintic Hermite interpolation in time of (q, dq/dt, d2q/dt2) (Re<k>/sensors.npz);
  2  t = 0 at any point and any Re: the analytic initial condition (u, v, th in closed form from the manifest's flow
     parameters; p(t = 0) as the exact sum of the stored Fourier coefficients of ic_p0.npz); it is Re-independent;
  3  an evaluation point (16384 Sobol points of seed 12345) at an evaluation time (linspace(0, T, 201)) at any of the
     9 Re: Re<k>/eval64.npy.
Any other query raises KeyError: the DNS gives no value on the box boundary, at random interior points or at a Re
outside the 9 runs, so the 22 physics Re levels between the training Re carry only the PDE residual and the pressure
gauge.

The forcing of the PDE residual is the closed form of dns/flows.py, evaluated here from the manifest's flow parameters
with the same arithmetic (dns/ is not imported): the heat source of DNS1; for DNS4 and DNS13 the force (Re^-1 sin y, 0)
that holds the Kolmogorov flow, which depends on Re, and the heat and torque pulses; for DNS5-DNS9 the pulsating
momentum source and the heat released in phase with it; for DNS10, DNS11, DNS12, DNS14 and DNS15 the force
(U0 Re^-1 sin y, 0) of a base shear and the heat sources (zero in DNS12 and DNS14); none for DNS2 and DNS3.
wano.exact.sources_np passes one Re per call (the trainer calls it per physics Re level), so every residual point gets
the force of its own Re.

The box is periodic in x and y. extra['periodic'] = (0, 1) makes chain.make_model round the spatial Fourier
frequencies to integer box wavenumbers (snap_periodic), so the network, the initial condition and every hand-off are
exactly periodic; extra['gauge'] = 'p_zero_mean' makes the trainer fill its boundary slot with the pressure gauge (zero
domain mean of p at each (t, Re)) instead of Dirichlet values. No closed-form flow has these keys.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from pathlib import Path

import numpy as np
from scipy.special import ive

from ..keys import DNS_FLOWS
from .base import Case, re_grid

REPO = Path(__file__).resolve().parents[2]

PERIODIC_AXES = (0, 1)
GAUGE = "p_zero_mean"
GAUGE_BLOCK = 16                              # a gauge block is a shifted 16 x 16 lattice (256 points) at one (t, Re)
TWO_PI = 2.0 * np.pi
RE_LIST = re_grid(100.0, 2 ** 0.5)
TRAIN_K = (1, 3, 5, 7)
NAMES = ("u", "v", "p", "th")
# the files WANO reads, 1.04 GB per flow; each is checked against the sha256 of its manifest when first opened
WANO_FILES = (("ic_p0.npz",) + tuple(f"Re{k}/sensors.npz" for k in TRAIN_K)
              + tuple(f"Re{k}/eval64.npy" for k in range(9)))
# data_digest of the DNS data of the paper: a run records whether it used them (a dataset regenerated with
# dns/generate.py on another machine may differ in the last bits and is accepted too)
PAPER_DATA_DIGEST = {
    "DNS1_osc_heat": "b141980ee53718e68a48d8174497cc3641493fd32efb87371c8eb042ca4f5c62",
    "DNS2_hot_spot": "133c88d3316fdc966852f906e4eab61d864c1d8dce6aa8326a33cc96aed5ac39",
    "DNS3_vortices_passive": "1fcc3a18c5cff41cfba3bbf724cbd17449c1235f7a3d435fa9af2dc4bf5c4e15",
    "DNS4_vortex_heat_pulse": "8cf9bc71b2aac09e99a8f10fa83b90947c334a12c64e4a9b78e475e5fef8571d",
    "DNS5_pulsing_shear_mode": "54c7bb8b459919d55117a5f986c76a63b37544c70264790f559c08a3b91d5851",
    "DNS6_pulsing_shear_spots": "422d10506d9d7575846b6034eb8571269b921ded7967dede0d29b260b18648b4",
    "DNS7_pulsing_offset_mode": "a6ce76b133eac2a2ec272e8714fe357a48d50ac4f971244982400741f6f015b1",
    "DNS8_systolic_shear_spots": "af6346e263b6e9a6e837139903f6b77ad3348222d4af1f7dd22aa9d232b6aa2a",
    "DNS9_pulsing_offset_spots": "05340030d42e8086a847c47f4d4a103d19541985cb01b1cb41df0f754f3940e5",
    "DNS10_travelling_heat": "fe1ca247616eab84135cc76080b69bb80e2f1c8d14474fde2db49de3213dda69",
    "DNS11_jet_front": "8b4a13ae801890dea24055b1c30f6282df44ba3663f165238e5ef63c264b960a",
    "DNS12_patch_collapse": "a9ae092c2f9b9ad78035889319967fe7dd33fac21001329b680fac99c9d6f3ff",
    "DNS13_heat_pulse_train": "0a93f875efe9079ec11e23cadcbb9f4e6bf76a1e211b91bb67b98fd9adc259e5",
    "DNS14_thermal_pair": "9168361412e877fc526270b0e005bd02a06f4a1b6ee78252a91aadb5391ef1b5",
    "DNS15_counterflow_heat": "2e24dd8b0acfa371c7a1b91c0ab3c38049933b13b15bf9c66a8be955a0a794c2",
}
# the families of closed forms of DNS4-DNS15 (dns/flows.py: DNSFlow.kind)
KIND = {"DNS4_vortex_heat_pulse": "pulses", "DNS13_heat_pulse_train": "pulses",
        **{k: "pulsating" for k in ("DNS5_pulsing_shear_mode", "DNS6_pulsing_shear_spots", "DNS7_pulsing_offset_mode",
                                    "DNS8_systolic_shear_spots", "DNS9_pulsing_offset_spots")},
        **{k: "components" for k in ("DNS10_travelling_heat", "DNS11_jet_front", "DNS12_patch_collapse",
                                     "DNS14_thermal_pair", "DNS15_counterflow_heat")}}


def data_dir() -> Path:
    """Root of the data: $WANO_DATA_DIR, default <repository>/data. The DNS data live in its dns/ folder."""
    return Path(os.environ.get("WANO_DATA_DIR", REPO / "data"))


def data_digest(files: dict) -> str | None:
    """sha256 of the lines '<path> <sha256>' of WANO_FILES in path order, from a manifest's file list (None if one is
    missing): one fingerprint of the data a flow is trained and evaluated on."""
    if any(rel not in files for rel in WANO_FILES):
        return None
    return hashlib.sha256("".join(f"{rel} {files[rel]['sha256']}\n" for rel in sorted(WANO_FILES)).encode()).hexdigest()


def _sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def hermite5(t, q, dq, d2q, tq):
    """Quintic Hermite interpolation in time from values and first and second derivatives at the increasing times t
    (the end intervals extrapolate): q, dq, d2q [n_t, ...] -> values at tq [m] -> [m, ...]."""
    tq = np.asarray(tq, np.float64)
    k = np.clip(np.searchsorted(t, tq, side="right") - 1, 0, t.size - 2)
    h = t[k + 1] - t[k]
    s = (tq - t[k]) / h
    sh = (slice(None),) + (None,) * (q.ndim - 1)
    s = s[sh]; hh = h[sh]
    s2, s3 = s * s, s * s * s
    hl0 = 1 - s3 * (10 - 15 * s + 6 * s2)                # basis of the left node: value, first, second derivative
    hl1 = s - s3 * (6 - 8 * s + 3 * s2)
    hl2 = 0.5 * (s2 - s3 * (3 - 3 * s + s2))
    hr0 = s3 * (10 - 15 * s + 6 * s2)                    # basis of the right node
    hr1 = -s3 * (4 - 7 * s + 3 * s2)
    hr2 = 0.5 * s3 * (1 - 2 * s + s2)
    return (hl0 * q[k] + hl1 * hh * dq[k] + hl2 * hh * hh * d2q[k]
            + hr0 * q[k + 1] + hr1 * hh * dq[k + 1] + hr2 * hh * hh * d2q[k + 1])


class FourierSum:
    """Exact sum of stored rfft2 coefficients (n0 grid, 2/3 band) at scattered points, over the index box that holds
    every coefficient above 1e-16 of the largest (the dropped terms are below 5e-16 of max |p0|)."""

    def __init__(self, path, rel=1e-16):
        z = np.load(path)
        n0, L, ph = int(z["n0"]), float(z["L"]), z["p0_hat"]
        mag = np.abs(ph)
        self.zero = not mag.max() > 0
        if self.zero:
            return
        keep = mag > rel * mag.max()
        ix = np.nonzero(keep.any(1))[0]; iy = np.nonzero(keep.any(0))[0]
        wy = np.full(n0 // 2 + 1, 2.0); wy[0] = 1.0; wy[-1] = 1.0
        self.C = ph[np.ix_(ix, iy)] * (wy[iy] / float(n0) ** 2)[None, :]
        self.kx = np.fft.fftfreq(n0, 1.0 / n0)[ix] * (TWO_PI / L)
        self.ky = np.arange(n0 // 2 + 1)[iy] * (TWO_PI / L)

    def __call__(self, x, y):
        x = np.asarray(x, np.float64).ravel(); y = np.asarray(y, np.float64).ravel()
        if self.zero:
            return np.zeros(x.size)
        return np.einsum("pk,pk->p", np.exp(1j * np.outer(x, self.kx)) @ self.C, np.exp(1j * np.outer(y, self.ky))).real


def _von_mises(x, y, x0, y0, kappa):
    """Periodic bump minus its domain mean (dns/flows.py: von_mises_bump - von_mises_mean)."""
    return np.exp(kappa * (np.cos(x - x0) + np.cos(y - y0) - 2.0)) - float(ive(0, kappa)) ** 2


def ic_uvth(key, P, x, y):
    """u, v, th at t = 0 from the manifest's flow parameters (the initial conditions of dns/flows.py)."""
    z = np.zeros(np.broadcast(x, y).shape)
    kind = KIND.get(key)
    if kind == "pulses":                                         # the Kolmogorov flow u = sin y
        return np.sin(y) + z, z.copy(), z.copy()
    if kind == "pulsating":                                      # rest
        return z, z.copy(), z.copy()
    if kind == "components":
        return components_ic(P, x, y)
    if key == "DNS3_vortices_passive":
        u, v, th = z.copy(), z.copy(), z.copy()
        for kx, ky, A, ph1, B, ph2 in P["modes"]:
            k2 = kx * kx + ky * ky
            s = np.sin(kx * x + ky * y + ph1)
            u += -A * ky / k2 * s
            v += A * kx / k2 * s
            th += B * np.cos(kx * x + ky * y + ph2)
        return u, v, th
    if key == "DNS2_hot_spot":
        return z, z.copy(), _von_mises(x, y, P["x0"], P["y0"], P["kappa"]) + z
    if key == "DNS1_osc_heat":
        return z, z.copy(), z.copy()
    raise KeyError(key)


def forcing_of(key, P):
    """Forcing (X, t, Re) -> dict(fx, fy, q) in closed form: the oscillating heat source of DNS1, the forcing of
    DNS4-DNS15 (pulse_forcing, pulsating_forcing, components_forcing; zero in DNS12 and DNS14, which have no
    sources), none for DNS2 and DNS3."""
    kind = KIND.get(key)
    if kind == "pulses":
        return pulse_forcing(key, P)
    if kind == "pulsating":
        return pulsating_forcing(P)
    if kind == "components":
        return components_forcing(key, P)
    if key != "DNS1_osc_heat":
        return None

    def f(X, t, Re=None):
        x, y = X
        q = P["Q"] * _von_mises(x, y, P["x0"], P["y0"], P["kappa"]) * np.cos(P["omega"] * np.asarray(t, np.float64))
        z = np.zeros(np.broadcast(x, y, t).shape)
        return dict(fx=z, fy=z.copy(), q=q + z)
    return f


# ───────────────────────── DNS4-DNS15: the closed forms of dns/flows.py, from the manifest's parameters ─────────────────
C_B = 1.2069003224378762            # int_{-1}^{1} exp(1 - 1/(1 - s^2)) ds (dns/flows.C_B)
OFFSET_Y0 = (0.25 * np.pi, 0.75 * np.pi, 1.25 * np.pi, 1.75 * np.pi)


def _bump(s):
    """b(s) = exp(1 - 1/(1 - s^2)) for |s| < 1, 0 otherwise (dns/flows.bump)."""
    scalar = np.ndim(s) == 0
    s = np.atleast_1d(np.asarray(s, np.float64))
    out = np.zeros(s.shape)
    m = np.abs(s) < 1.0
    if m.any():
        sm = s[m]
        r = 1.0 / ((1.0 - sm) * (1.0 + sm))                              # 1 / (1 - s^2)
        out[m] = np.exp(1.0 - r)
    return float(out[0]) if scalar else out


def _spots(x, y, kappa, x_a):
    """G and (G_x, G_y): four signed von Mises spots on y = 0 and y = pi (dns/flows.spot_pattern)."""
    G = np.zeros(np.broadcast(x, y).shape)
    Gx = np.zeros_like(G)
    Gy = np.zeros_like(G)
    for x0, y0, sgn in ((x_a, 0.0, 1.0), (x_a + np.pi, 0.0, -1.0), (x_a, np.pi, -1.0), (x_a + np.pi, np.pi, 1.0)):
        g = sgn * np.exp(kappa * (np.cos(x - x0) + np.cos(y - y0) - 2.0))
        G += g
        Gx += -kappa * np.sin(x - x0) * g
        Gy += -kappa * np.sin(y - y0) * g
    return G, Gx, Gy


def _offset_spots(x, y, kappa, x_a):
    """G and (G_x, G_y): eight signed von Mises spots on the lines y = pi/4 + j pi/2 (dns/flows.offset_spot_pattern)."""
    G = np.zeros(np.broadcast(x, y).shape)
    Gx = np.zeros_like(G)
    Gy = np.zeros_like(G)
    for x0 in (x_a, x_a + np.pi):
        for y0 in OFFSET_Y0:
            sgn = float(np.sign(np.cos(x0 - x_a) * np.sin(2.0 * y0)))
            g = sgn * np.exp(kappa * (np.cos(x - x0) + np.cos(y - y0) - 2.0))
            G += g
            Gx += -kappa * np.sin(x - x0) * g
            Gy += -kappa * np.sin(y - y0) * g
    return G, Gx, Gy


def _mode(x, y, kappa, x_a):
    """G = cos(x - x_a) cos y and its gradient (dns/flows.mode_pattern)."""
    z = np.zeros(np.broadcast(x, y).shape)
    cx, sx, cy, sy = np.cos(x - x_a), np.sin(x - x_a), np.cos(y), np.sin(y)
    return cx * cy + z, -sx * cy + z, -cx * sy + z


def _offset_mode(x, y, kappa, x_a):
    """G = cos(x - x_a) sin 2y and its gradient (dns/flows.offset_mode_pattern)."""
    z = np.zeros(np.broadcast(x, y).shape)
    cx, sx, c2, s2 = np.cos(x - x_a), np.sin(x - x_a), np.cos(2.0 * y), np.sin(2.0 * y)
    return cx * s2 + z, -sx * s2 + z, 2.0 * cx * c2 + z


HEAT_PATTERNS = dict(spots=_spots, offset_spots=_offset_spots, mode=_mode, offset_mode=_offset_mode)


def pulse_forcing(key, P):
    """DNS4, DNS13: the force (Re^-1 sin y, 0) that holds the Kolmogorov flow u = sin y, plus per pulse k the heat
    q = Theta_k w_k(t) G and the torque (Omega_k / (2 kappa)) w_k(t) (G_y, -G_x), w_k(t) = b((t - t_c,k) / (tau / 2)) /
    (C_B tau / 2) (dns/flows.pulse_forcing). Re is required (a scalar or one value per point)."""
    if float(P["C_B"]) != C_B:
        raise RuntimeError(f"{key}: the manifest's C_B {P['C_B']!r} differs from {C_B!r}")
    kappa, x_a = float(P["kappa"]), float(P["x_a"])
    pulses = [(float(p["t_c"]), 0.5 * float(p["tau"]), float(p["theta"]), float(p["omega_v"])) for p in P["pulses"]
              if p["theta"] or p["omega_v"]]

    def f(X, t, Re=None):
        if Re is None:
            raise ValueError(f"{key}: the Kolmogorov force depends on Re; the forcing needs the Re of every point")
        x, y = (np.asarray(a, np.float64) for a in X)
        t = np.asarray(t, np.float64)
        Re = np.asarray(Re, np.float64)
        if not (np.all(np.isfinite(Re)) and np.all(Re > 0.0)):
            raise ValueError(f"{key}: Re must be finite and positive")
        z = np.zeros(np.broadcast(x, y, t, Re).shape)
        fx = np.sin(y) / Re + z
        fy = z.copy()
        q = z.copy()
        if pulses:
            G, Gx, Gy = _spots(x, y, kappa, x_a)
            for t_c, h, theta, omega in pulses:
                w = _bump((t - t_c) / h) / (C_B * h)
                if theta:
                    q = q + w * (theta * G)
                if omega:
                    c = omega / (2.0 * kappa)
                    fx = fx + w * (c * Gy)
                    fy = fy + w * (-c * Gx)
        return dict(fx=fx, fy=fy, q=q)
    return f


def pulsating_forcing(P):
    """DNS5-DNS9: the momentum source a0'(t) (sin y, 0) = sum_j A_j cos(Omega_j t + beta_j) (sin y, 0), A_j = U b_j
    Omega_j, and the heat (Theta / U) a0(t) G = sum_j B_j sin(Omega_j t + beta_j) G, B_j = Theta b_j, from the
    manifest's harmonics (b_j, Omega_j, beta_j) of a0 / U (dns/flows.pulsating_forcing). Re-independent."""
    U, Theta, kappa, x_a = (float(P[k]) for k in ("U", "Theta", "kappa", "x_a"))
    harm = [tuple(float(a) for a in h) for h in P["harmonics"]]
    gfun = HEAT_PATTERNS[P["heat_pattern"]]
    mom = tuple((U * b * Om, Om, be) for b, Om, be in harm)
    heat = tuple((Theta * b, Om, be) for b, Om, be in harm)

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


def _I0e(k):
    return float(ive(0, float(k)))


def _vm(x, y, x0, y0, kx, ky):
    return np.exp(kx * (np.cos(x - x0) - 1.0) + ky * (np.cos(y - y0) - 1.0))


def _xprofile(xi, c0, s, c):
    out = c0 + np.zeros(np.shape(xi))
    for j, (sj, cj) in enumerate(zip(s, c), start=1):
        if sj:
            out = out + sj * np.sin(j * xi)
        if cj:
            out = out + cj * np.cos(j * xi)
    return out


def shape_value(term, x, y, shift=0.0):
    """One temperature term of a component flow minus its exact domain mean (dns/flows.shape_value): 'vm' (a von Mises
    bump) or 'xvm' (an x-profile times a von Mises band in y, moved by shift)."""
    sh = term["shape"]
    a = term["amp"]
    z = np.zeros(np.broadcast(x, y).shape)
    if sh == "vm":
        return a * (_vm(x, y, term["x0"], term["y0"], term["kx"], term["ky"])
                    - _I0e(term["kx"]) * _I0e(term["ky"])) + z
    if sh == "xvm":
        X = _xprofile(x - term["x0"] - shift, term["c0"], term["s"], term["c"])
        Y = np.exp(term["ky"] * (np.cos(y - term["y0"]) - 1.0))
        return a * (X * Y - term["c0"] * _I0e(term["ky"])) + z
    raise ValueError(f"unknown shape {sh!r}")


def components_ic(P, x, y):
    """DNS10, DNS11, DNS12, DNS14, DNS15 at t = 0: u = U0 sin y, v = 0, th = the initial temperature terms
    (dns/flows.components_ic)."""
    X = np.asarray(x, np.float64)
    Y = np.asarray(y, np.float64)
    z = np.zeros(np.broadcast(X, Y).shape)
    u, v, th = z.copy(), z.copy(), z.copy()
    if P["U0"]:
        u = u + P["U0"] * np.sin(Y)
    for t in P["theta0"]:
        th = th + shape_value(t, X, Y)
    return u, v, th


def components_forcing(key, P):
    """DNS10, DNS11, DNS12, DNS14, DNS15: the force (U0 Re^-1 sin y, 0) of a base shear (Re-dependent) and the heat
    sources, 'step' (on from t = 0) or 'travel' (moving at speed c) (dns/flows.components_forcing); zero without
    sources. Re is required where U0 != 0."""
    U0, heat = P["U0"], P["heat"]

    def f(X, t, Re=None):
        x, y = (np.asarray(a, np.float64) for a in X)
        t = np.asarray(t, np.float64)
        if U0:
            if Re is None:
                raise ValueError(f"{key}: the Kolmogorov force depends on Re; the forcing needs the Re of every point")
            if not (np.all(np.isfinite(np.asarray(Re, np.float64))) and np.all(np.asarray(Re, np.float64) > 0.0)):
                raise ValueError(f"{key}: Re must be finite and positive")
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
            elif h["profile"] == "step":
                q = q + shape_value(h, x, y)
            else:
                raise ValueError(f"{key}: unknown heat profile {h['profile']!r}")
        return dict(fx=fx + z, fy=fy + z, q=q + z)
    return f


class DNSData:
    """The routes of one DNS flow. Files are opened lazily (thread-safe: wano.exact.fields_np evaluates large point sets
    on a thread pool) and checked against the manifest's sha256 when first opened."""

    def __init__(self, key, root, manifest, base_case):
        from ..evaluate import eval_points          # deferred: wano.evaluate imports this package
        self.key, self.root, self.T = key, Path(root), float(base_case.T)
        self.files = manifest["files"]
        self.params = dict(manifest["parameters"].get("case_params") or {})
        self._lock = threading.Lock()
        self._sens, self._eval = {}, {}
        self.p0 = FourierSum(self._checked("ic_p0.npz"))
        self.eval_X, self.eval_t = eval_points(base_case)
        self._eo = np.argsort(self.eval_X[0]); self._exs = self.eval_X[0][self._eo]

    def _checked(self, rel):
        p = self.root / rel
        want = (self.files.get(rel) or {}).get("sha256")
        if want is None or _sha256(p) != want:
            raise RuntimeError(f"{self.key}: {rel} does not match its manifest sha256")
        return p

    def sensors(self, k):
        with self._lock:
            if k not in self._sens:
                z = np.load(self._checked(f"Re{k}/sensors.npz"))
                n = int(z["n_train_sensors"])
                X = z["X"][:, :n]
                o = np.argsort(X[0])
                self._sens[k] = dict(t=z["t"], X=X, q=z["q"][:, :n], dq=z["dq"][:, :n], d2q=z["d2q"][:, :n], o=o,
                                     xs=X[0][o])
            return self._sens[k]

    def eval64(self, k):
        with self._lock:
            if k not in self._eval:
                self._eval[k] = np.load(self._checked(f"Re{k}/eval64.npy"), mmap_mode="r")
            return self._eval[k]

    def ic(self, x, y):
        u, v, th = ic_uvth(self.key, self.params, x, y)
        return np.stack([u, v, self.p0(x, y).reshape(np.shape(u)), th], -1)

    @staticmethod
    def _lookup(xs, order, X0, X1, x, y):
        i = np.clip(np.searchsorted(xs, x), 0, xs.size - 1)
        j = order[i]
        return j, (X0[j] == x) & (X1[j] == y)

    @staticmethod
    def _time_index(grid, t, tol):
        it = np.clip(np.searchsorted(grid, t), 0, grid.size - 1)
        it2 = np.clip(it - 1, 0, grid.size - 1)
        it = np.where(np.abs(grid[it2] - t) < np.abs(grid[it] - t), it2, it)
        return it, np.abs(grid[it] - t) <= tol

    def fields(self, xp, X, t, Re):
        shape = np.asarray(X[0]).shape
        x, y = (np.asarray(a, np.float64).ravel() for a in X)
        t = np.broadcast_to(np.asarray(t, np.float64), shape).ravel()
        out = np.full((x.size, 4), np.nan)
        todo = np.ones(x.size, bool)
        k = next((i for i, R in enumerate(RE_LIST) if R == float(Re)), None)
        if k in TRAIN_K:                                                         # 1: training sensors
            S = self.sensors(k)
            j, ok = self._lookup(S["xs"], S["o"], S["X"][0], S["X"][1], x, y)
            ok &= (t >= S["t"][0] - (S["t"][1] - S["t"][0])) & (t <= S["t"][-1])
            for jj in np.unique(j[ok]):
                m = ok & (j == jj)
                out[m] = hermite5(S["t"], S["q"][:, jj, :], S["dq"][:, jj, :], S["d2q"][:, jj, :], t[m])
            todo &= ~ok
        z0 = todo & (t == 0.0)                                                   # 2: analytic initial condition
        if z0.any():
            out[z0] = self.ic(x[z0], y[z0])
            todo &= ~z0
        if todo.any() and k is not None:                                         # 3: evaluation set
            j, okp = self._lookup(self._exs, self._eo, self.eval_X[0], self.eval_X[1], x, y)
            it, okt = self._time_index(self.eval_t, t, 1e-12 * self.T)
            m = todo & okp & okt
            if m.any():
                out[m] = self.eval64(k)[it[m], j[m]]
                todo &= ~m
        if todo.any():
            raise KeyError(f"{self.key}: {int(todo.sum())} of {x.size} queries at Re={float(Re)!r} have no DNS data "
                           "(not a training sensor at a training Re, not t = 0, not an evaluation point)")
        out = out.reshape(shape + (4,))
        return {n: out[..., i] for i, n in enumerate(NAMES)}


def make_dns_case(key: str, root: Path | None = None) -> Case:
    """Build a DNS flow from root/<key>/manifest.json (root defaults to data_dir()/dns)."""
    if key not in DNS_FLOWS:
        raise KeyError(f"{key!r} is not a DNS flow")
    root = Path(root) if root is not None else data_dir() / "dns"
    mpath = root / key / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"{mpath} not found: generate the DNS data with dns/generate.py (data/README.md) and "
                                "point WANO_DATA_DIR to the folder that holds dns/")
    sha = _sha256(mpath)
    man = json.loads(mpath.read_text())
    paper = data_digest(man["files"]) == PAPER_DATA_DIGEST[key]
    if not paper:
        warnings.warn(f"{key}: the data files are not those of the paper's DNS data (regenerated data?)", stacklevel=2)
    P = man["parameters"]
    if [float(r) for r in P["re_list"]] != RE_LIST:
        raise RuntimeError(f"{key}: the manifest's Re list differs from re_grid(100, sqrt 2)")
    case = Case(key=key, title=man["title"], dim=2, kind="dns", family="DNS", domain=[(0.0, TWO_PI), (0.0, TWO_PI)],
                T=float(P["T"]), re_list=list(RE_LIST), Pr=float(P["Pr"]), fields=None, Ri=float(P["Ri"]),
                N2=float(P["N2"]), fd_hx=1e-4, fd_ht=1e-4, notes=P["T_rule"])
    data = DNSData(key, root / key, man, case)
    case.fields = data.fields
    case.forcing = forcing_of(key, data.params)
    case.extra = dict(periodic=PERIODIC_AXES, gauge=GAUGE,
                      grid=dict(key=key, label=man.get("label"), manifest_sha256=sha, paper_data=paper))
    return case


_CASES: dict[str, Case] = {}
_LOCK = threading.Lock()


def dns_case(key: str) -> Case:
    """The DNS flow of a key, built once per process."""
    with _LOCK:
        if key not in _CASES:
            _CASES[key] = make_dns_case(key)
        return _CASES[key]


def snap_periodic(model, axes):
    """Round the spatial Fourier frequencies of the periodic axes to integer multiples of pi. x_hat in [-1, 1] spans one
    period, so every feature cos/sin(B_x x_hat + B_y y_hat + B_t tau) is then periodic in x and y with all its
    derivatives; the trunk sees only these features, so the network output is periodic. Draws no random numbers."""
    import torch
    with torch.no_grad():
        for a in axes:
            B = model.trunk.ff.B[a]
            B.copy_(np.pi * torch.round(B / np.pi))
    return model


def check_periodic_model(model, axes):
    import torch
    for a in axes:
        B = model.trunk.ff.B[a]
        if not torch.equal(B, np.pi * torch.round(B / np.pi)):
            raise ValueError(f"spatial Fourier frequencies of axis {a} are not integer multiples of pi "
                             "(chain.make_model must call snap_periodic)")


def boundary_record(case, models) -> dict:
    """meta['grid'] of a run on a DNS flow: the data's key, label and manifest sha256, the periodic treatment, the
    pressure gauge and whether every trained network has integer spatial frequencies."""
    axes = tuple(case.extra.get("periodic", ()))
    ok = bool(axes)
    for m in models:
        try:
            check_periodic_model(m, axes)
        except ValueError:
            ok = False
    return dict(case.extra["grid"], periodic=list(axes), gauge=case.extra.get("gauge"),
                gauge_block_points=GAUGE_BLOCK ** 2, boundary_data=False, fourier_integer_pi_all_models=ok,
                n_models_checked=len(models))
