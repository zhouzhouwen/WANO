"""2D periodic Boussinesq DNS (Fourier pseudo-spectral): the solver behind the DNS flows.

Equations: WANO's non-dimensional system (wano/cases/base.py) on the periodic box [0, L) x [0, L), e_up = e_y:
    div u = 0
    u_t + (u.grad)u = -grad p + (1/Re) lap u + Ri th e_y + f
    th_t + u.grad th + N2 v = (1/(Re Pr)) lap th + q
Vorticity-streamfunction form, omega = v_x - u_y, u = psi_y, v = -psi_x, lap psi = -omega:
    omega_t = -(u.grad)omega + (1/Re) lap omega + Ri th_x + (f_y,x - f_x,y)
Pressure (zero mean): lap p = -d_i d_j(u_i u_j) + div(Ri th e_y + f); its time derivative from d/dt of the same source.

Numerics
* float64 state (rfft2 coefficients of omega and th).
* 2/3-rule truncation of the state, the initial condition, the forcing and every quadratic product (state, pressure,
  pressure rate), so every field is an exact trigonometric polynomial with |k_x|, |k_y| < n/3: point values anywhere in
  the box follow from the coefficients by an exact (non-uniform) Fourier sum (PointSet).
* Lawson integrating-factor RK4 (exact viscous / diffusive factors), 4th order in time.
* CFL-adaptive step that lands exactly on every requested stop: each interval between two stops is cut into m equal
  sub-steps, m = ceil(remaining / dt_cfl), re-evaluated after every sub-step; dt_cfl = cfl / (max|u|/dx + max|v|/dy),
  capped by dt_max.
* Time derivatives at a stop from the right-hand side of the semi-discrete (Galerkin) system, so (q, dq/dt) pairs are
  exact for cubic Hermite interpolation in time; the second time derivatives (quintic Hermite) differentiate that
  right-hand side once more, including the time derivatives of the forcing.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.fft as sfft

TWO_PI = 2.0 * np.pi


class Spectral:
    """Grid, wavenumbers, 2/3 mask and transforms for an n x n periodic box of side L (rfft along y = last axis)."""

    def __init__(self, n: int, L: float = TWO_PI, workers: int = 4):
        if n % 2:
            raise ValueError("n must be even")
        self.n, self.L, self.workers = int(n), float(L), int(workers)
        self.dx = self.L / self.n
        self.x = np.arange(self.n) * self.dx
        ix = np.fft.fftfreq(self.n, 1.0 / self.n)                      # integer mode numbers
        iy = np.arange(self.n // 2 + 1, dtype=float)
        self.ix, self.iy = ix, iy
        self.kx = ix * (TWO_PI / self.L)
        self.ky = iy * (TWO_PI / self.L)
        self.KX = np.repeat(self.kx[:, None], iy.size, 1)
        self.KY = np.repeat(self.ky[None, :], self.n, 0)
        self.Ksq = self.KX ** 2 + self.KY ** 2
        self.Ksq_inv = np.where(self.Ksq > 0, 1.0 / np.where(self.Ksq > 0, self.Ksq, 1.0), 0.0)
        self.mx = np.abs(ix) < self.n / 3.0
        self.my = iy < self.n / 3.0
        self.mask = (self.mx[:, None] & self.my[None, :]).astype(np.float64)
        w = np.full(iy.size, 2.0)
        w[0] = 1.0
        w[-1] = 1.0                                                       # Nyquist column (n even)
        self.wy = w                                                       # Hermitian weights of the half spectrum

    def grid(self):
        return np.meshgrid(self.x, self.x, indexing="ij")

    def fft(self, a):
        return sfft.rfft2(a, workers=self.workers)

    def ifft(self, ah):
        return sfft.irfft2(ah, s=(self.n, self.n), workers=self.workers)

    def mean2(self, ah, bh=None) -> float:
        """Domain mean <a b> (or <a^2>) of real fields from their rfft2 coefficients (Parseval)."""
        if bh is None:
            s = np.sum(self.wy * (ah.real ** 2 + ah.imag ** 2))
        else:
            s = np.sum(self.wy * (ah * np.conj(bh)).real)
        return float(s) / float(self.n) ** 4

    def project(self, a):
        """rfft2 of a physical field, truncated to the 2/3 band."""
        return self.fft(a) * self.mask


class PointSet:
    """Exact evaluation of band-limited fields at scattered points: f(x, y) = (1/n^2) Re sum_kx sum_ky w_ky c e^{i k.x},
    restricted to the retained (2/3) modes. One complex GEMM per call for any number of fields."""

    def __init__(self, sp: Spectral, x, y):
        x = np.ascontiguousarray(x, np.float64)
        y = np.ascontiguousarray(y, np.float64)
        self.sp, self.P = sp, x.size
        self.ixs = np.nonzero(sp.mx)[0]
        self.nky = int(sp.my.sum())                                       # retained ky are 0 .. nky-1
        self.Ex = np.exp(1j * np.outer(x, sp.kx[self.ixs]))               # [P, nkx]
        self.Ey = np.exp(1j * np.outer(y, sp.ky[: self.nky])) * (sp.wy[: self.nky] / float(sp.n) ** 2)

    def __call__(self, coeffs) -> np.ndarray:
        """coeffs: sequence of rfft2 arrays [n, n/2+1] -> values [P, n_fields] (float64)."""
        nf = len(coeffs)
        C = np.empty((self.ixs.size, self.nky, nf), np.complex128)
        for j, c in enumerate(coeffs):
            C[:, :, j] = c[self.ixs, : self.nky]
        A = (self.Ex @ C.reshape(self.ixs.size, -1)).reshape(self.P, self.nky, nf)
        return np.einsum("pk,pkf->pf", self.Ey, A).real


class ForcingTerm:
    """Separable forcing a(t) * (f_x(x), f_y(x), q(x)); spatial parts are rfft2 coefficients (2/3-truncated). a, da
    and d2a are the time profile and its first and second derivatives; d2a is needed for a momentum term (f_x or f_y)
    when the second time derivatives of the fields are requested."""

    def __init__(self, a, da, fxh=None, fyh=None, qh=None, d2a=None):
        self.a, self.da, self.fxh, self.fyh, self.qh, self.d2a = a, da, fxh, fyh, qh, d2a


class BQ2D:
    def __init__(self, sp: Spectral, Re: float, Pr: float, Ri: float = 0.0, N2: float = 0.0, forcing=()):
        self.sp = sp
        self.Re, self.Pr, self.Ri, self.N2 = float(Re), float(Pr), float(Ri), float(N2)
        self.nu, self.ka = 1.0 / self.Re, 1.0 / (self.Re * self.Pr)
        self.Uop = 1j * sp.KY * sp.Ksq_inv                                    # u_hat = Uop * omega_hat
        self.Vop = -1j * sp.KX * sp.Ksq_inv                                   # v_hat = Vop * omega_hat
        self.DX, self.DY = 1j * sp.KX, 1j * sp.KY
        self.Lw, self.Lt = -self.nu * sp.Ksq, -self.ka * sp.Ksq
        self.negmask = -sp.mask
        self.PKXX, self.PKXY, self.PKYY = sp.KX ** 2 * sp.mask, 2.0 * sp.KX * sp.KY * sp.mask, sp.KY ** 2 * sp.mask
        self.forcing = list(forcing)
        for f in self.forcing:
            f.curl = None
            if f.fxh is not None or f.fyh is not None:
                c = 0.0
                if f.fyh is not None:
                    c = c + self.DX * f.fyh
                if f.fxh is not None:
                    c = c - self.DY * f.fxh
                f.curl = c
        self._ifc = {}
        self.n_nonlin = 0

    # ------------------------------------------------------------------ right-hand side
    def nonlin(self, wh, th, t):
        """Non-stiff part of the right-hand side (everything except the viscous / diffusive terms).
        Returns (N_omega, N_th, u, v) with u, v the physical velocity (for the CFL estimate)."""
        sp = self.sp
        u = sp.ifft(self.Uop * wh)
        v = sp.ifft(self.Vop * wh)
        a = sp.ifft(self.DX * wh)
        a *= u
        a += v * sp.ifft(self.DY * wh)
        Nw = sp.fft(a)
        Nw *= self.negmask
        b = sp.ifft(self.DX * th)
        b *= u
        b += v * sp.ifft(self.DY * th)
        Nt = sp.fft(b)
        Nt *= self.negmask
        if self.Ri:
            Nw += self.Ri * (self.DX * th)
        if self.N2:
            Nt -= self.N2 * (self.Vop * wh)
        for f in self.forcing:
            at = f.a(t)
            if f.curl is not None:
                Nw += at * f.curl
            if f.qh is not None:
                Nt += at * f.qh
        self.n_nonlin += 1
        return Nw, Nt, u, v

    def _factors(self, h):
        key = round(h, 15)
        fac = self._ifc.get(key)
        if fac is None:
            if len(self._ifc) > 32:
                self._ifc.clear()
            Ksq = self.sp.Ksq
            fac = (np.exp(-self.nu * Ksq * h), np.exp(-0.5 * self.nu * Ksq * h),
                   np.exp(-self.ka * Ksq * h), np.exp(-0.5 * self.ka * Ksq * h))
            self._ifc[key] = fac
        return fac

    def step(self, wh, th, t, h, A):
        """One Lawson IF-RK4 step of size h from (wh, th) at t; A = nonlin(wh, th, t)."""
        Ew, Ew2, Et, Et2 = self._factors(h)
        aw, at = A[0], A[1]
        bw, bt, _, _ = self.nonlin(Ew2 * (wh + 0.5 * h * aw), Et2 * (th + 0.5 * h * at), t + 0.5 * h)
        cw, ct, _, _ = self.nonlin(Ew2 * wh + 0.5 * h * bw, Et2 * th + 0.5 * h * bt, t + 0.5 * h)
        dw, dt_, _, _ = self.nonlin(Ew * wh + h * (Ew2 * cw), Et * th + h * (Et2 * ct), t + h)
        wn = Ew * (wh + (h / 6.0) * aw) + (h / 3.0) * (Ew2 * (bw + cw)) + (h / 6.0) * dw
        tn = Et * (th + (h / 6.0) * at) + (h / 3.0) * (Et2 * (bt + ct)) + (h / 6.0) * dt_
        return wn, tn

    def dt_cfl(self, u, v, cfl, dt_max):
        rate = float(np.max(np.abs(u))) / self.sp.dx + float(np.max(np.abs(v))) / self.sp.dx
        return min(dt_max, cfl / rate) if rate > 0 else dt_max

    def advance(self, wh, th, t0, t1, A, cfl, dt_max):
        """Integrate from t0 to t1, landing exactly on t1. A = nonlin at (wh, th, t0).
        Returns (wh, th, A, info) with A = nonlin at (wh, th, t1)."""
        t, nsub, hmin, hmax, cmax = t0, 0, np.inf, 0.0, 0.0
        while True:
            rem = t1 - t
            dtc = self.dt_cfl(A[2], A[3], cfl, dt_max)
            m = max(1, int(math.ceil(rem / dtc - 1e-9)))
            h = rem / m
            rate = float(np.max(np.abs(A[2])) + np.max(np.abs(A[3]))) / self.sp.dx
            cmax = max(cmax, rate * h)
            wh, th = self.step(wh, th, t, h, A)
            t = t1 if m == 1 else t + h
            A = self.nonlin(wh, th, t)
            nsub += 1
            hmin, hmax = min(hmin, h), max(hmax, h)
            if not np.isfinite(A[2][0, 0]) or not np.isfinite(wh[1, 1]):
                raise FloatingPointError(f"non-finite state at t={t}")
            if m == 1:
                break
        return wh, th, A, dict(nsub=nsub, hmin=hmin, hmax=hmax, cfl_max=cmax)

    # ------------------------------------------------------------------ fields at a stop
    def forcing_hat(self, t, deriv=False):
        fx = fy = q = None
        for f in self.forcing:
            a = f.da(t) if deriv else f.a(t)
            if f.fxh is not None:
                fx = a * f.fxh if fx is None else fx + a * f.fxh
            if f.fyh is not None:
                fy = a * f.fyh if fy is None else fy + a * f.fyh
            if f.qh is not None:
                q = a * f.qh if q is None else q + a * f.qh
        return fx, fy, q

    def fields(self, wh, th, t, A, second=False):
        """Spectral coefficients of u, v, p, th and of their time derivatives at a stop (A = nonlin at the stop).
        second=True adds the second time derivatives d2u, d2v, d2p, d2th, obtained by differentiating the
        semi-discrete right-hand side once more (d/dt of the truncated advection is the truncated product rule),
        for quintic Hermite interpolation in time."""
        sp = self.sp
        Nw, Nt, u, v = A
        dwh = Nw + self.Lw * wh
        dth = Nt + self.Lt * th
        uh, vh = self.Uop * wh, self.Vop * wh
        duh, dvh = self.Uop * dwh, self.Vop * dwh
        du, dv = sp.ifft(duh), sp.ifft(dvh)
        fx, fy, _ = self.forcing_hat(t)
        dfx, dfy, dq = self.forcing_hat(t, deriv=True)
        byh = self.Ri * th
        dbyh = self.Ri * dth
        if fy is not None:
            byh = byh + fy
            dbyh = dbyh + dfy
        S = self.PKXX * sp.fft(u * u) + self.PKXY * sp.fft(u * v) + self.PKYY * sp.fft(v * v)
        S += 1j * sp.KY * byh
        dS = (self.PKXX * sp.fft(2.0 * u * du) + self.PKXY * sp.fft(du * v + u * dv)
              + self.PKYY * sp.fft(2.0 * v * dv))
        dS += 1j * sp.KY * dbyh
        if fx is not None:
            S += 1j * sp.KX * fx
            dS += 1j * sp.KX * dfx
        ph = -S * sp.Ksq_inv
        dph = -dS * sp.Ksq_inv
        out = dict(u=uh, v=vh, p=ph, th=th, du=duh, dv=dvh, dp=dph, dth=dth, w=wh, dw=dwh)
        if not second:
            return out
        mom = fx is not None or fy is not None       # momentum forcing: every momentum term carries d2a
        wx, wy = sp.ifft(self.DX * wh), sp.ifft(self.DY * wh)
        tx, ty = sp.ifft(self.DX * th), sp.ifft(self.DY * th)
        a = du * wx
        a += dv * wy
        a += u * sp.ifft(self.DX * dwh)
        a += v * sp.ifft(self.DY * dwh)
        d2wh = sp.fft(a)
        d2wh *= self.negmask
        b = du * tx
        b += dv * ty
        b += u * sp.ifft(self.DX * dth)
        b += v * sp.ifft(self.DY * dth)
        d2th = sp.fft(b)
        d2th *= self.negmask
        if self.Ri:
            d2wh += self.Ri * (self.DX * dth)
        if self.N2:
            d2th -= self.N2 * dvh
        if dq is not None:
            d2th += dq
        if mom:                                      # d/dt of the forcing's curl in the vorticity equation
            for f in self.forcing:
                if f.curl is not None:
                    d2wh += f.da(t) * f.curl
        d2wh += self.Lw * dwh
        d2th += self.Lt * dth
        d2uh, d2vh = self.Uop * d2wh, self.Vop * d2wh
        d2u, d2v = sp.ifft(d2uh), sp.ifft(d2vh)
        S2 = (self.PKXX * sp.fft(2.0 * (u * d2u + du * du)) + self.PKXY * sp.fft(d2u * v + 2.0 * du * dv + u * d2v)
              + self.PKYY * sp.fft(2.0 * (v * d2v + dv * dv)))
        S2 += 1j * sp.KY * (self.Ri * d2th)
        if mom:                                      # d2/dt2 of div f in the pressure source
            d2fx, d2fy = self.forcing_hat2(t)
            if d2fy is not None:
                S2 += 1j * sp.KY * d2fy
            if d2fx is not None:
                S2 += 1j * sp.KX * d2fx
        out.update(d2u=d2uh, d2v=d2vh, d2p=-S2 * sp.Ksq_inv, d2th=d2th)
        return out

    def forcing_hat2(self, t):
        """Second time derivative (f_x, f_y) of the momentum forcing at t (every momentum term must carry d2a)."""
        fx = fy = None
        for f in self.forcing:
            if f.fxh is None and f.fyh is None:
                continue
            if f.d2a is None:
                raise NotImplementedError("second time derivatives with momentum forcing need the term's d2a")
            a = f.d2a(t)
            if f.fxh is not None:
                fx = a * f.fxh if fx is None else fx + a * f.fxh
            if f.fyh is not None:
                fy = a * f.fyh if fy is None else fy + a * f.fyh
        return fx, fy

    def budget(self, F, t):
        """Energy budgets from the spectral fields of a stop (domain means).
        Kinetic: dEk/dt = -nu <omega^2> + Ri <v th> + <u.f>; thermal: dEth/dt = -ka <|grad th|^2> - N2 <v th> + <q th>.
        The left-hand sides are evaluated from the right-hand-side time derivatives, so the instantaneous identity
        checks that the truncated advection conserves both energies (Galerkin property)."""
        sp = self.sp
        fx, fy, q = self.forcing_hat(t)
        Ek = 0.5 * (sp.mean2(F["u"]) + sp.mean2(F["v"]))
        Eth = 0.5 * sp.mean2(F["th"])
        Z = sp.mean2(F["w"])
        G = float(np.sum(sp.wy * sp.Ksq * (F["th"].real ** 2 + F["th"].imag ** 2))) / float(sp.n) ** 4
        vth = sp.mean2(F["v"], F["th"])
        uf = 0.0
        if fx is not None:
            uf += sp.mean2(F["u"], fx)
        if fy is not None:
            uf += sp.mean2(F["v"], fy)
        qth = sp.mean2(q, F["th"]) if q is not None else 0.0
        dEk = sp.mean2(F["u"], F["du"]) + sp.mean2(F["v"], F["dv"])
        dEth = sp.mean2(F["th"], F["dth"])
        return dict(Ek=Ek, Eth=Eth, eps_k=self.nu * Z, chi=self.ka * G, buoy=self.Ri * vth, strat=-self.N2 * vth,
                    work=uf, src=qth, dEk=dEk, dEth=dEth, Z=Z)

    def tail(self, F):
        """Resolution indicator: share of enstrophy and of th-gradient variance in the outer 20% of the retained band
        (max(|ix|, |iy|) >= 0.8 n/3)."""
        sp = self.sp
        kk = np.maximum(np.abs(sp.ix)[:, None], sp.iy[None, :])
        outer = (kk >= 0.8 * sp.n / 3.0) & (sp.mask > 0)
        out = {}
        for name, c, wgt in (("omega", F["w"], 1.0), ("grad_th", F["th"], sp.Ksq)):
            e = sp.wy * wgt * (c.real ** 2 + c.imag ** 2)
            tot = float(np.sum(e))
            out[name] = float(np.sum(e[outer]) / tot) if tot > 0 else 0.0
        return out
