"""The PI-DeepONet: output shapes, parameter counts, Taylor-mode derivatives against autograd, the bandwidth rule, the
periodic Fourier features of the DNS flows, and the shapes and gradients of the three loss terms."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from wano.cases import CASES
from wano.cases.dns import snap_periodic
from wano.chain import make_model
from wano.exact import field_names
from wano.fields import ExactIC
from wano.model import OperatorNet, forward_with_derivs
from wano.scales import load_scales
from wano.trainer import TrainConfig, WindowTrainer

SMALL = dict(pool_data=2048, pool_pde=2048, pool_bc=1024, n_data=256, n_pde=256, n_bc=256)


def autograd_derivs(model, mu_hat, x_hat, tau):
    """Reference derivatives by reverse-mode autograd: the batch is tiled F times and field f is read from copy f, so
    one grad call returns all per-field gradients; the pure second derivatives come from one more call per axis."""
    n, d = x_hat.shape; F = model.n_fields
    z = torch.cat([x_hat, tau], -1).repeat(F, 1).detach().requires_grad_(True)
    out = model(mu_hat.repeat(F, 1), z[:, :d], z[:, d:])
    sel = out[torch.arange(F * n), torch.arange(F).repeat_interleave(n)]
    G = torch.autograd.grad(sel.sum(), z, create_graph=True)[0]
    g = G.view(F, n, d + 1).permute(1, 0, 2)
    lap = torch.stack([torch.autograd.grad(G[:, j].sum(), z, retain_graph=True)[0][:, j].view(F, n).T
                       for j in range(d)], -1)
    return sel.view(F, n).T, g[..., :d], g[..., d], lap


@pytest.mark.parametrize("dim,F,n_params", [(2, 4, 510_918), (3, 5, 543_943)])
def test_forward_shapes_and_parameter_count(dim, F, n_params):
    net = OperatorNet(dim, F, [2.0] * dim, 3.0)
    assert net.n_params() == n_params                  # one network of the paper (width 192)
    r = np.random.default_rng(0)
    x = torch.tensor(r.uniform(-1, 1, (64, dim)), dtype=torch.float32)
    out = net(torch.zeros(64, 1), x, torch.zeros(64, 1))
    assert out.shape == (64, F)


@pytest.mark.parametrize("dim", [2, 3])
def test_taylor_mode_equals_autograd(dim):
    torch.manual_seed(0)
    net = OperatorNet(dim, dim + 2, [3.0] * dim, 2.0).double()
    with torch.no_grad():
        net.trunk.out.weight.mul_(100.0)                # O(1) outputs, so the comparison is meaningful
    r = np.random.default_rng(1)
    mu, x, tau = (torch.tensor(r.uniform(-1, 1, (32, k)), dtype=torch.float64) for k in (1, dim, 1))
    for a, b in zip(forward_with_derivs(net, mu, x, tau), autograd_derivs(net, mu, x, tau)):
        assert a.shape == b.shape
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-11)


def test_bandwidths_and_seeds():
    case = CASES["T4_tg_uniform_sweep"]
    sc = load_scales(case)
    chain, single = make_model(case, sc, 20, seed=0), make_model(case, sc, 1, seed=0)
    assert chain.sigmas["x"] == [float(np.clip(1.5 * k, 1, 48)) for k in sc["kappa_x_hat"]]
    assert chain.sigmas["t"] == float(np.clip(1.5 * sc["kappa_t_hat"] / 20, 1, 48))
    assert single.sigmas["t"] == float(np.clip(1.5 * sc["kappa_t_hat"], 1, 48))
    a, b = make_model(case, sc, 20, seed=0), make_model(case, sc, 20, seed=1000003)
    assert all(torch.equal(x, y) for x, y in zip(chain.state_dict().values(), a.state_dict().values()))
    assert not torch.equal(a.trunk.ff.B, b.trunk.ff.B)


def test_time_cap():
    """time_cap=False removes the cap of 48 on the time bandwidth of a single network: where 1.5 kappa_t_hat > 48 (T1)
    only the time row of the Fourier matrix changes (by the ratio of the two bandwidths); where it does not bind (T4)
    the networks are the same; a window of a chain is never capped."""
    case = CASES["T1_lamb_oseen_shuttle"]
    sc = load_scales(case)
    capped, free = make_model(case, sc, 1, seed=0), make_model(case, sc, 1, seed=0, time_cap=False)
    assert capped.sigmas["t"] == 48.0 and free.sigmas["t"] == 1.5 * sc["kappa_t_hat"] > 48.0
    assert free.sigmas["x"] == capped.sigmas["x"]
    a, b = capped.state_dict(), free.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a if k != "trunk.ff.B")
    Bc, Bf = a["trunk.ff.B"], b["trunk.ff.B"]
    assert torch.equal(Bc[:-1], Bf[:-1])
    assert torch.allclose(Bf[-1], Bc[-1] * (free.sigmas["t"] / 48.0), rtol=1e-6)
    n = 17                                                    # T1's window count
    assert make_model(case, sc, n, time_cap=False).sigmas["t"] == make_model(case, sc, n).sigmas["t"] < 48.0
    slow = CASES["T4_tg_uniform_sweep"]
    sc = load_scales(slow)
    x, y = make_model(slow, sc, 1, seed=0), make_model(slow, sc, 1, seed=0, time_cap=False)
    assert all(torch.equal(u, v) for u, v in zip(x.state_dict().values(), y.state_dict().values()))


def test_periodic_fourier_features():
    net = snap_periodic(OperatorNet(2, 4, [3.7, 2.2], 5.0), (0, 1))
    B = net.trunk.ff.B
    assert torch.equal(B[:2], np.pi * torch.round(B[:2] / np.pi))
    x = torch.tensor([[-1.0, 0.3], [1.0, 0.3]])         # x_hat = -1 and +1 are the same periodic point
    out = net(torch.zeros(2, 1), x, torch.zeros(2, 1))
    assert torch.allclose(out[0], out[1], atol=1e-5)


@pytest.mark.parametrize("key", ["P4_stokes_beats", "T6_abc_chirp_sweep_3d"])
def test_loss_terms(key, tmp_path):
    case = CASES[key]
    sc = load_scales(case)
    net = make_model(case, sc, 10, seed=0)
    tr = WindowTrainer(case, sc, TrainConfig(**SMALL), 0.0, 0.1 * case.T, [ExactIC(case)], net, torch.device("cpu"),
                       tmp_path / "log.csv")
    tr.redraw()
    assert tr.inc_scales.shape == (len(field_names(case.dim)),) and np.all(tr.inc_scales > 0)
    idx = [torch.randint(0, p["xh"].shape[0], (128,)) for p in tr._tp]
    Ld, Lb, Lp, wmin = tr._losses(*tr._tp, *idx, torch.tensor(1e-2))
    for L in (Ld, Lb, Lp):
        assert L.shape == () and torch.isfinite(L) and L > 0
        g = torch.autograd.grad(L, list(tr.model.parameters()), retain_graph=True, allow_unused=True)
        assert any(x is not None and torch.any(x != 0) for x in g)
    assert 0.0 < float(wmin) <= 1.0
