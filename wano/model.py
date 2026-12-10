"""PI-DeepONet: branch(mu) . trunk(x_hat, tau) per output field, with multi-scale Fourier features and a
PirateNet-style trunk, plus the Taylor-mode derivatives the physics loss needs.

The network returns the raw increment ``N(mu_hat, x_hat, tau)`` of shape ``[n, F]``. The physical field is assembled
outside (``q = A + phi(tau) s_f N``, see trainer.py and fields.py), so the same module serves a single network over
[0, T] and every window of a chain.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """Multi-scale random Fourier features with a per-axis bandwidth.

    Half of the frequencies are drawn at ``sigma_j`` and half at ``sigma_j / 4`` so that both
    the dominant wavenumber and the smooth background are represented (Wang et al. 2021)."""

    def __init__(self, sigmas: list[float], n_feat: int = 128, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(len(sigmas), n_feat, generator=g)
        scale = torch.ones(1, n_feat); scale[:, n_feat // 2:] = 0.25
        B = B * torch.tensor(sigmas, dtype=torch.float32)[:, None] * scale
        self.register_buffer("B", B)
        self.out_dim = 2 * n_feat

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        proj = z @ self.B
        return torch.cat([torch.cos(proj), torch.sin(proj)], -1)


class PirateBlock(nn.Module):
    """Adaptive residual block with the modified-MLP gating (Wang et al., JMLR 2024)."""

    def __init__(self, width: int):
        super().__init__()
        self.l1 = nn.Linear(width, width); self.l2 = nn.Linear(width, width); self.l3 = nn.Linear(width, width)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, h, U, V):
        f = torch.tanh(self.l1(h)); z1 = f * U + (1 - f) * V
        g = torch.tanh(self.l2(z1)); z2 = g * U + (1 - g) * V
        out = torch.tanh(self.l3(z2))
        return self.alpha * out + (1 - self.alpha) * h


class Trunk(nn.Module):
    def __init__(self, in_dim: int, sigmas, width=256, n_blocks=3, n_feat=128, out_dim=640, seed=0):
        super().__init__()
        self.ff = FourierFeatures(sigmas, n_feat, seed)
        self.inp = nn.Linear(self.ff.out_dim, width)
        self.U = nn.Linear(self.ff.out_dim, width); self.V = nn.Linear(self.ff.out_dim, width)
        self.blocks = nn.ModuleList([PirateBlock(width) for _ in range(n_blocks)])
        self.out = nn.Linear(width, out_dim)

    def forward(self, z):
        phi = self.ff(z)
        U = torch.tanh(self.U(phi)); V = torch.tanh(self.V(phi))
        h = torch.tanh(self.inp(phi))
        for b in self.blocks:
            h = b(h, U, V)
        return self.out(h)


class Branch(nn.Module):
    def __init__(self, out_dim: int, width: int = 64, depth: int = 3):
        super().__init__()
        layers = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, mu):
        return self.net(mu)


class OperatorNet(nn.Module):
    """``N(μ̂, x̂, τ)[f] = (1/sqrt(p)) Σ_i b_{f,i}(μ̂) τ_{f,i}(x̂, τ) + c_f``."""

    def __init__(self, dim: int, n_fields: int, sigmas_x: list[float], sigma_t: float, latent: int = 128,
                 width: int = 192, n_blocks: int = 2, n_feat: int = 128, branch_width: int = 64, seed: int = 0,
                 out_init_scale: float = 0.01):
        super().__init__()
        self.dim, self.n_fields, self.latent = dim, n_fields, latent
        self.trunk = Trunk(dim + 1, list(sigmas_x) + [float(sigma_t)], width, n_blocks, n_feat,
                           n_fields * latent, seed)
        self.branch = Branch(n_fields * latent, branch_width)
        self.bias = nn.Parameter(torch.zeros(n_fields))
        self.sigmas = dict(x=list(map(float, sigmas_x)), t=float(sigma_t))
        self.apply(_init_linear)
        with torch.no_grad():                      # start close to q = A (the background)
            self.trunk.out.weight.mul_(out_init_scale); self.trunk.out.bias.zero_()

    def forward(self, mu_hat: torch.Tensor, x_hat: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x_hat, tau], -1)
        tr = self.trunk(z).view(-1, self.n_fields, self.latent)
        br = self.branch(mu_hat).view(-1, self.n_fields, self.latent)
        return (tr * br).sum(-1) / math.sqrt(self.latent) + self.bias

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _init_linear(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)


# -- Taylor-mode derivatives --------------------------------------------------------------
# A *jet* stacks a tensor with its directional derivatives along the input axes:
#   S[0]            value                                        [n, w]
#   S[1 : d+2]      first derivatives along x̂_1..x̂_d and τ      [d+1, n, w]
#   S[d+2 : 2d+2]   pure second derivatives along x̂_1..x̂_d      [d, n, w]   (absent if second=False)
# Linear maps act slice-wise (the bias only on the value); tanh and products follow the chain and
# product rules.  One pass gives every derivative the physics loss needs, with one large matmul
# per layer instead of 2d+1 separate (partly nested) jvp passes that each recompute the value.

def _jet_linear(S, layer):
    Y = S @ layer.weight.T
    Y[0] += layer.bias
    return Y


def _jet_tanh(S, d, second):
    a = torch.tanh(S[0]); da = 1 - a * a                                     # tanh' = 1 - tanh²
    out = [a[None], da * S[1:d + 2]]
    if second:                                                               # tanh'' = -2 tanh tanh'
        out.append(da * (S[d + 2:] - 2 * a * S[1:d + 1] ** 2))
    return torch.cat(out, 0)


def _jet_mul(A, B, d, second):
    a, b = A[0], B[0]
    out = [(a * b)[None], A[1:d + 2] * b + a * B[1:d + 2]]
    if second:
        out.append(A[d + 2:] * b + 2 * A[1:d + 1] * B[1:d + 1] + a * B[d + 2:])
    return torch.cat(out, 0)


def _jet_fourier(ff: FourierFeatures, z, d, second):
    proj = z @ ff.B
    c, s = torch.cos(proj), torch.sin(proj)
    phi = torch.cat([c, s], -1)
    BB = torch.cat([ff.B, ff.B], -1)                                         # ∂proj/∂z_j for the cos | sin halves
    out = [phi[None], torch.cat([-s, c], -1)[None] * BB[:, None, :]]
    if second:
        out.append(-phi[None] * BB[:d, None, :] ** 2)
    return torch.cat(out, 0)


def _trunk_jet(trunk: Trunk, z, d, second):
    P = _jet_fourier(trunk.ff, z, d, second)
    U = _jet_tanh(_jet_linear(P, trunk.U), d, second); V = _jet_tanh(_jet_linear(P, trunk.V), d, second)
    D = U - V                                                                # f U + (1 - f) V = V + f (U - V)
    H = _jet_tanh(_jet_linear(P, trunk.inp), d, second)
    for b in trunk.blocks:
        f = _jet_tanh(_jet_linear(H, b.l1), d, second); Z = V + _jet_mul(f, D, d, second)
        g = _jet_tanh(_jet_linear(Z, b.l2), d, second); Z = V + _jet_mul(g, D, d, second)
        out = _jet_tanh(_jet_linear(Z, b.l3), d, second)
        H = b.alpha * out + (1 - b.alpha) * H
    return _jet_linear(H, trunk.out)


def forward_with_derivs(model: OperatorNet, mu_hat, x_hat, tau, second: bool = True):
    """Values and derivatives of every field with respect to the normalised inputs, from one Taylor-mode pass.

    Returns ``val [n,F]``, ``g_x [n,F,d]`` (dN/dx_hat_j), ``g_t [n,F]`` (dN/dtau) and ``lap_x [n,F,d]``
    (d2N/dx_hat_j^2; None if ``second`` is False). Parameter gradients flow through every output."""
    n, d = x_hat.shape; F, L = model.n_fields, model.latent
    T = _trunk_jet(model.trunk, torch.cat([x_hat, tau], -1), d, second)       # [K, n, F L]
    br = model.branch(mu_hat).view(1, n, F, L)
    O = (T.view(-1, n, F, L) * br).sum(-1) / math.sqrt(L)                    # [K, n, F]
    lap = O[d + 2:].permute(1, 2, 0) if second else None
    return O[0] + model.bias, O[1:d + 1].permute(1, 2, 0), O[d + 1], lap
