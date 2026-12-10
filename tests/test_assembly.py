"""Assembly of the physical field from background and network:

1. the residual assembled by the trainer (background + phi s N) vanishes when the background is the exact solution
   and N = 0 (2D, 3D, buoyancy, stratification, a pipe, manufactured sources);
2. WindowField.with_derivs matches finite differences of WindowField.values (with and without a free pressure);
3. the hard initial condition holds across a chain, q_k(x, t_k) = q_{k-1}(x, t_k), while the pressure after a hand-off
   is free;
4. the identity-keyed cache of FrozenAt keys on every coordinate.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from wano.cases import CASES
from wano.exact import fd_derivs, field_names, fields_np
from wano.fields import ExactIC, FrozenAt, WindowField, _by_re
from wano.model import OperatorNet
from wano.scales import compute_scales
from wano.trainer import TrainConfig, WindowTrainer

CPU = torch.device("cpu")


class ExactField:
    """The exact solution as a background term (Re scalar or per point)."""

    def __init__(self, case):
        self.case = case

    def _grouped(self, X, t, Re, fn):           # t rides along as an extra coordinate when grouping by Re
        return _by_re(list(X) + [np.broadcast_to(t, X[0].shape)], Re, lambda Z, R: fn(Z[:-1], Z[-1], R))

    def values(self, X, t, Re):
        return self._grouped(X, t, Re, lambda Xs, ts, R: fields_np(self.case, Xs, ts, R))

    def with_derivs(self, X, t, Re):
        def fn(Xs, ts, R):
            b, g, s2, dt = fd_derivs(self.case, Xs, ts, R)
            return b, g, s2.sum(-1), dt
        return self._grouped(X, t, Re, fn)


def _points(case, rng, n, margin=0.1):
    X = [rng.uniform(lo + margin * (hi - lo), hi - margin * (hi - lo), n) for lo, hi in case.domain]
    if case.mask is not None:                   # inside the pipe
        X = [a * 0.6 for a in X[:2]] + [X[2]]
    return X


@pytest.mark.parametrize("key", ["S6_couette_filaments", "T2_eigen_lattice_jerks", "P3_internal_gravity_wave",
                                 "O5_mms_rb_onset", "P2_womersley_pipe_heat_3d", "T6_abc_chirp_sweep_3d",
                                 "P4_stokes_beats"])
def test_exact_solution_has_zero_residual(key, tmp_path):
    case = CASES[key]
    F = len(field_names(case.dim))
    scales = compute_scales(case, n_space=512, n_time=6)
    net = OperatorNet(case.dim, F, [2.0] * case.dim, 2.0)
    with torch.no_grad():
        net.trunk.out.weight.zero_(); net.trunk.out.bias.zero_(); net.bias.zero_()
    cfg = TrainConfig(pool_pde=2048, pool_data=512, pool_bc=256)
    tr = WindowTrainer(case, scales, cfg, 0.0, case.T, [ExactField(case)], net, CPU, tmp_path / "log.csv")
    tr.inc_scales = np.ones(F)
    tr.redraw()
    Lp, _ = tr.loss_pde(tr._tp[2], torch.tensor(0.0))          # eps = 0: no causal weighting
    assert float(Lp.detach()) < 1e-5


def _fd_check(wf, case, rng, t0, t1):
    X = _points(case, rng, 256)
    t = rng.uniform(t0 + 0.05 * (t1 - t0), t1 - 0.05 * (t1 - t0), 256)
    Re = case.re_list[3]          # not the midpoint of the Re range, where mu_hat = 0 and an untrained branch outputs 0
    q, g, lap, dt = wf.with_derivs(X, t, Re)
    hx = 1e-3 * max(b - a for a, b in case.domain); ht = 1e-3 * (t1 - t0)
    gfd = np.zeros_like(g); lapfd = np.zeros_like(lap)
    for j in range(case.dim):
        Xp = list(X); Xp[j] = X[j] + hx; Xm = list(X); Xm[j] = X[j] - hx
        fp, fm = wf.values(Xp, t, Re), wf.values(Xm, t, Re)
        gfd[:, :, j] = (fp - fm) / (2 * hx); lapfd += (fp - 2 * q + fm) / hx ** 2
    dtfd = (wf.values(X, t + ht, Re) - wf.values(X, t - ht, Re)) / (2 * ht)
    rel = lambda a, b: float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
    return max(rel(g, gfd), rel(lap, lapfd), rel(dt, dtfd))


def _chain(case):
    """Three windows with large random networks: the exact initial condition, then two frozen hand-offs with the
    pressure free."""
    F = len(field_names(case.dim)); free = np.zeros(F, bool); free[case.dim] = True
    edges = np.linspace(0, case.T, 4); prev = None; wins = []
    for k in range(3):
        m = OperatorNet(case.dim, F, [2.0] * case.dim, 2.0, seed=k)
        with torch.no_grad():
            m.trunk.out.weight.mul_(100.0)
        bg = [ExactIC(case)] if k == 0 else [FrozenAt(prev, edges[k])]
        wf = WindowField(case, m, np.ones(F), edges[k], edges[k + 1], bg, CPU, free=free if k > 0 else None)
        wins.append(wf); prev = wf
    return wins, edges, free


@pytest.mark.parametrize("key", ["S6_couette_filaments", "P3_internal_gravity_wave", "P2_womersley_pipe_heat_3d",
                                 "P4_stokes_beats"])
@pytest.mark.parametrize("free_pressure", [False, True])
def test_window_derivatives_match_finite_differences(key, free_pressure):
    case = CASES[key]
    F = len(field_names(case.dim))
    torch.manual_seed(1)
    m = OperatorNet(case.dim, F, [3.0] * case.dim, 3.0)
    with torch.no_grad():
        m.trunk.out.weight.mul_(100.0)          # N of order 1, so the check is meaningful
    free = np.zeros(F, bool); free[case.dim] = free_pressure
    t0, t1 = 0.2 * case.T, 0.6 * case.T
    wf = WindowField(case, m, np.linspace(0.5, 1.5, F), t0, t1, [ExactIC(case)], CPU, free=free)
    assert _fd_check(wf, case, np.random.default_rng(0), t0, t1) < 5e-3


@pytest.mark.parametrize("key", ["T2_eigen_lattice_jerks", "P2_womersley_pipe_heat_3d", "S3_kelvin_orr_burst"])
def test_hard_hand_off_and_free_pressure(key):
    case = CASES[key]
    wins, edges, free = _chain(case)
    rng = np.random.default_rng(3)
    X = _points(case, rng, 300, margin=0.0)
    Re = case.re_list[2]
    ic = wins[0].values(X, np.zeros(300), Re) - fields_np(case, X, np.zeros(300), Re)
    assert np.abs(ic).max() < 1e-5
    for k in (1, 2):
        a = wins[k].values(X, np.full(300, edges[k]), Re); b = wins[k - 1].values(X, np.full(300, edges[k]), Re)
        hard = ~free
        assert np.abs(a - b)[:, hard].max() / (np.abs(b[:, hard]).max() + 1e-12) < 1e-5     # velocity, th handed over
        assert np.abs(a - b)[:, free].max() / (np.abs(b[:, free]).max() + 1e-12) > 1e-3     # pressure free


def test_frozen_at_cache_keys_on_every_coordinate():
    class Linear:
        def values(self, X, t, Re):
            return (X[0] + 10 * X[1])[:, None]

        def with_derivs(self, X, t, Re):
            A = self.values(X, t, Re)
            return A, np.zeros(A.shape + (2,)), A * 0, A * 0
    fz = FrozenAt(Linear(), 1.0); X = [np.zeros(4), np.zeros(4)]
    a = fz.values(X, None, 1.0); Xp = list(X); Xp[1] = X[1] + 1.0
    assert np.allclose(fz.values(Xp, None, 1.0) - a, 10.0)
