"""Torch residual of the non-dimensional incompressible Navier-Stokes equations with a temperature equation.

    ∇·u = 0
    ∂_t u + (u·∇)u = −∇p + (1/Re) ∇²u + Ri θ e_up + f
    ∂_t θ + u·∇θ + N² (u·e_up) = (1/(Re Pr)) ∇²θ + q

Inputs are the assembled field and its physical derivatives (background + phi s N), so the same function serves a
single network, the first window of a chain (analytic initial condition) and every later window.
"""
from __future__ import annotations

import torch

from .cases.base import Case


def residual_sq(case: Case, q, gq, lapq, dtq, src, Re, norms: dict) -> torch.Tensor:
    """Per-point squared, normalised residual ``[n]``.

    q [n,F]  gq [n,F,d]  lapq [n,F]  dtq [n,F]  src [n,d+1] (f_x, f_y, [f_z], q_src)  Re [n]."""
    d = case.dim; up = d - 1
    nu = (1.0 / Re)[:, None]; ka = 1.0 / (Re * case.Pr)
    u = q[:, :d]; th = q[:, d + 1]
    div = sum(gq[:, i, i] for i in range(d))
    conv = torch.einsum("nj,nij->ni", u, gq[:, :d, :])
    R_m = dtq[:, :d] + conv + gq[:, d, :] - nu * lapq[:, :d] - src[:, :d]
    if case.Ri:
        R_m = R_m.clone(); R_m[:, up] = R_m[:, up] - case.Ri * th
    R_e = dtq[:, d + 1] + torch.einsum("nj,nj->n", u, gq[:, d + 1, :]) - ka * lapq[:, d + 1] - src[:, d]
    if case.N2:
        R_e = R_e + case.N2 * u[:, up]
    return (div / norms["cont"]) ** 2 + ((R_m / norms["mom"]) ** 2).sum(1) + (R_e / norms["energy"]) ** 2
