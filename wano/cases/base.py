"""The flow container, the numpy / torch backends of the closed forms and the registry of benchmark flows.

Every flow solves the non-dimensional incompressible Navier-Stokes equations with a temperature equation

    div u = 0
    u_t + (u.grad)u = -grad p + (1/Re) lap u + Ri*th*e_up + f
    th_t + u.grad th + N2*(u.e_up) = (1/(Re*Pr)) lap th + q

with nu = 1/Re, kappa = 1/(Re*Pr) and e_up the last axis. ``Case.kind`` says how the reference is obtained:

  exact        f = q = 0, or a closed-form forcing (a uniform body force from a Galilean sweep, a torque, a pulse)
  exact-u/mms  velocity and pressure exact; temperature manufactured (q from autograd)
  mms          manufactured: f and q from torch autograd of the closed form
  dns          direct numerical simulation data (wano.cases.dns)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.special as sps
import torch

PI = float(np.pi)
TWO_PI = 2.0 * PI


class _NP:
    name = "np"
    sin = staticmethod(np.sin); cos = staticmethod(np.cos); exp = staticmethod(np.exp)
    expm1 = staticmethod(np.expm1); tanh = staticmethod(np.tanh); cosh = staticmethod(np.cosh)
    sinh = staticmethod(np.sinh); sqrt = staticmethod(np.sqrt); log = staticmethod(np.log)
    arctan = staticmethod(np.arctan); erf = staticmethod(sps.erf); erfc = staticmethod(sps.erfc)
    erfcx = staticmethod(sps.erfcx)
    abs = staticmethod(np.abs); where = staticmethod(np.where)

    @staticmethod
    def logcosh(a):
        return np.logaddexp(a, -a) - np.log(2.0)

    @staticmethod
    def sech2(a):
        return 1.0 / np.cosh(a) ** 2

    @staticmethod
    def clamp_min(a, m):
        return np.maximum(a, m)

    @staticmethod
    def e1diff(r):
        r = np.maximum(r, 1e-300)
        return sps.exp1(r) - sps.exp1(2.0 * r)


_GL_U, _GL_W = np.polynomial.legendre.leggauss(64)
_GL_U = 1.5 + 0.5 * _GL_U          # nodes on [1, 2]
_GL_W = 0.5 * _GL_W


class _TH:
    name = "torch"
    sin = staticmethod(torch.sin); cos = staticmethod(torch.cos); exp = staticmethod(torch.exp)
    expm1 = staticmethod(torch.expm1); tanh = staticmethod(torch.tanh); cosh = staticmethod(torch.cosh)
    sinh = staticmethod(torch.sinh); sqrt = staticmethod(torch.sqrt); log = staticmethod(torch.log)
    arctan = staticmethod(torch.atan); erf = staticmethod(torch.special.erf)
    erfc = staticmethod(torch.special.erfc); erfcx = staticmethod(torch.special.erfcx)
    abs = staticmethod(torch.abs)
    where = staticmethod(torch.where)

    @staticmethod
    def logcosh(a):
        return torch.logaddexp(a, -a) - float(np.log(2.0))

    @staticmethod
    def sech2(a):
        return 1.0 / torch.cosh(a) ** 2

    @staticmethod
    def clamp_min(a, m):
        return torch.clamp(a, min=m)

    @staticmethod
    def e1diff(r):
        # E_1(r) - E_1(2r) = int_1^2 exp(-r u)/u du ; negligible beyond r = 36
        u = torch.as_tensor(_GL_U, dtype=r.dtype, device=r.device)
        w = torch.as_tensor(_GL_W, dtype=r.dtype, device=r.device)
        rc = torch.clamp(r, max=36.0)[..., None]
        val = (w * torch.exp(-rc * u) / u).sum(-1)
        return torch.where(r < 36.0, val, torch.zeros_like(val))


NPX, THX = _NP(), _TH()


def re_grid(re_min: float, ratio: float, n: int = 9) -> list[float]:
    """The 9 Reynolds numbers of a flow: re_min * ratio**i (training indices 1, 3, 5, 7; test 0, 2, 4, 6, 8)."""
    return [float(re_min * ratio ** i) for i in range(n)]


@dataclass
class Case:
    key: str
    title: str
    dim: int
    kind: str                       # exact | exact-u/mms | mms | dns
    family: str
    domain: list[tuple[float, float]]
    T: float
    re_list: list[float]
    Pr: float
    fields: Callable                # (xp, X, t, Re) -> dict
    forcing: Callable | None = None # numpy closed form (xp=np) -> dict
    Ri: float = 0.0
    N2: float = 0.0
    mask: Callable | None = None    # (X) -> bool array (pipe)
    fd_hx: float = 1e-4
    fd_ht: float = 1e-4
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def mms(self) -> bool:
        return self.kind in ("mms", "exact-u/mms")

    @property
    def field_names(self) -> list[str]:
        return (["u", "v", "p", "th"] if self.dim == 2 else ["u", "v", "w", "p", "th"])

    @property
    def L(self) -> float:
        return float(max(b - a for a, b in self.domain))


CASES: dict[str, Case] = {}


def register(c: Case) -> Case:
    CASES[c.key] = c
    return c
