"""The 15 DNS flows of dns/flows.py and the DNS solver, without the DNS data (except the opt-in full-horizon test):

1. the flows: the keys, ids and order of wano.keys.DNS_FLOWS, and the parameters and horizons of the paper's data
   (T and its physical rule, Ri, N_B^2, the pulses, the waveform harmonics, the temperature terms);
2. the solver's forcing terms on the grid equal the closed-form forcing (forcing_np) at the grid points, and WANO's
   adapter (wano/cases/dns.py), which reads the parameters from the manifest, evaluates the same initial conditions
   and forcing bit for bit;
3. the leading part of the horizon: the solver at Re index 7 (Re 1131.4) on the production grid reproduces the paper's
   sensor records at the 32 training sensors (tests/data/dns_leading_sensors.json) at t = T/20 (DNS4: t = T/2,
   inside its pulse) to 1e-10 of the field RMS (bit for bit on the machine that made the data); about 50 seconds;
4. with WANO_SLOW_TESTS=1 and the DNS data in WANO_DATA_DIR: the whole horizon at Re index 7 (light mode) reproduces
   the stored sensor records (with their first and second time derivatives) and the evaluation set of DNS4-DNS15
   (about 7 minutes per flow on one core).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

from conftest import REPO, dns_data_present

sys.path.insert(0, str(REPO / "dns"))
from flows import FLOWS, PULSATING  # noqa: E402

from wano.keys import DNS_FLOWS  # noqa: E402

NEW = [k for k in DNS_FLOWS[3:]]
LEADING = json.loads((REPO / "tests" / "data" / "dns_leading_sensors.json").read_text())


def test_flows_and_ids():
    assert list(FLOWS) == list(DNS_FLOWS) and len(FLOWS) == 15
    assert [f.label for f in FLOWS.values()] == [f"DNS{i}" for i in range(1, 16)]
    assert all(k.startswith(f.label + "_") for k, f in FLOWS.items())
    kinds = [f.kind for f in FLOWS.values()]
    assert kinds == [""] * 3 + ["pulses"] + ["pulsating"] * 5 + ["components"] * 3 + ["pulses"] + ["components"] * 2


def test_parameters_and_horizons():
    """The horizons follow the stated rules and equal the floats of the paper's data."""
    F = FLOWS
    P = 2 * math.pi / 0.6
    want = {"DNS4_vortex_heat_pulse": 49.6, "DNS5_pulsing_shear_mode": 4.5 * P, "DNS6_pulsing_shear_spots": 4.5 * P,
            "DNS7_pulsing_offset_mode": 4.5 * P, "DNS8_systolic_shear_spots": 4.0 * P,
            "DNS9_pulsing_offset_spots": 4.5 * P, "DNS10_travelling_heat": 2 * 2 * math.pi / 0.3,
            "DNS11_jet_front": 2 * 2 * math.pi / 0.3, "DNS12_patch_collapse": 3 * 2 * math.pi / 0.5,
            "DNS13_heat_pulse_train": 48.6, "DNS14_thermal_pair": 40.0, "DNS15_counterflow_heat": 6 * 2 * math.pi}
    data_T = {"DNS4_vortex_heat_pulse": 49.6, "DNS5_pulsing_shear_mode": 47.1238898038469,
              "DNS8_systolic_shear_spots": 41.88790204786391, "DNS10_travelling_heat": 41.88790204786391,
              "DNS12_patch_collapse": 37.69911184307752, "DNS13_heat_pulse_train": 48.6, "DNS14_thermal_pair": 40.0}
    for k, T in want.items():
        assert F[k].T == pytest.approx(T, rel=1e-15)
    for k, T in data_T.items():
        assert F[k].T == T
    ri_n2 = {k: (f.Ri, f.N2) for k, f in F.items()}
    assert [ri_n2[k] for k in NEW] == [(0.0, 0.0)] + [(1.0, 0.04)] * 5 + [(1.0, 0.25), (1.0, 0.0), (1.0, 0.25),
                                                                       (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)]
    assert all(f.Pr == 1.0 and len(f.re_list) == 9 for f in F.values())
    # DNS4: one torque-and-heat pulse centred at T/2; DNS13: four heat pulses at (2k - 1) T/8 with a quarter of the heat
    p4 = F["DNS4_vortex_heat_pulse"].params["pulses"]
    assert p4 == [dict(t_c=24.8, tau=4.0, theta=0.01, omega_v=0.05)]
    p13 = F["DNS13_heat_pulse_train"].params["pulses"]
    assert [p["t_c"] for p in p13] == [6.075, 18.225, 30.375, 42.525]
    assert all(p["tau"] == 8.0 and p["theta"] == 0.0025 and p["omega_v"] == 0.0 for p in p13)
    # DNS5-DNS9: the waveforms (zero mean, a0(0) = 0, max |a0| = U) and the heat amplitude
    for k in ("DNS5_pulsing_shear_mode", "DNS8_systolic_shear_spots"):
        h = F[k].params["harmonics"]
        t = np.linspace(0.0, 2 * math.pi / PULSATING["omega"], 20001)
        a0 = sum(b * np.sin(Om * t + be) for b, Om, be in h)
        assert abs(a0[0]) < 1e-15 and abs(a0.mean()) < 1e-4 and a0.max() == pytest.approx(1.0, abs=1e-6)
    assert F["DNS5_pulsing_shear_mode"].params["harmonics"] == [[0.3655217775917821, 0.6, 0.0],
                                                                [-0.7310435551835642, 1.2, 0.0]]
    assert F["DNS8_systolic_shear_spots"].params["harmonics"][0] == [0.3133884898527726, 0.6, 0.885583122108446]
    # the component flows
    assert F["DNS11_jet_front"].params["U0"] == 0.3 and F["DNS15_counterflow_heat"].params["U0"] == 1.0
    assert F["DNS11_jet_front"].params["theta0"][0]["amp"] == 0.0015396007178390021
    assert [t["amp"] for t in F["DNS14_thermal_pair"].params["theta0"]] == [0.0078125, -0.0078125]


@pytest.mark.parametrize("key", NEW)
def test_terms_equal_closed_form(key):
    """The solver's forcing terms, summed on the grid at several times (before the 2/3 projection), equal the closed
    form; the travelling heat source is split into cos(c t) and sin(c t) parts, so it agrees to rounding."""
    from solver import Spectral
    f = FLOWS[key]
    sp = Spectral(48, f.L, workers=1)
    X, Y = sp.grid()
    Re = f.re_list[3]
    terms = f.re_terms(Re)
    for t in np.linspace(0.0, f.T, 7):
        got = dict(fx=np.zeros_like(X), fy=np.zeros_like(X), q=np.zeros_like(X))
        for a, da, d2a, fx, fy, q in terms:
            for name, fun in (("fx", fx), ("fy", fy), ("q", q)):
                if fun is not None:
                    got[name] += a(t) * fun(X, Y)
        ref = f.forcing_np((X, Y), np.full(X.shape, t), Re)
        for name in ("fx", "fy", "q"):
            scale = max(np.abs(ref[name]).max(), 1e-300)
            assert np.abs(got[name] - ref[name]).max() <= 1e-13 * scale, (key, name, t)


@pytest.mark.parametrize("key", NEW)
def test_adapter_equals_flows(key):
    """wano/cases/dns.py, fed with the flow's parameters as a manifest carries them, gives the initial condition and
    the forcing of dns/flows.py bit for bit (one Re for all points, and one Re per point)."""
    from wano.cases import dns as A
    f = FLOWS[key]
    P = json.loads(json.dumps({k: v for k, v in f.params.items() if k != "T_rule_values"}))
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 2 * np.pi, (2, 2000))
    t = rng.uniform(0.0, f.T, 2000)
    u, v, th = A.ic_uvth(key, P, x, y)
    ic = f.ic(x, y)
    assert np.array_equal(u, ic["u"]) and np.array_equal(v, ic["v"]) and np.array_equal(th, ic["th"])
    F = A.forcing_of(key, P)
    for Re in (f.re_list[0], f.re_list[8]):
        ref = f.forcing_np((x, y), t, Re)
        for got in (F((x, y), t, Re), F((x, y), t, np.full(x.size, Re))):
            assert all(np.array_equal(got[q], ref[q]) for q in ("fx", "fy", "q"))


@pytest.mark.parametrize("key", NEW)
def test_leading_part_reproduces_paper_data(key):
    """The solver from t = 0 to the stored time, with the stops of dns/run_case.py (the output grid and the check
    times), against the paper's sensor records at that time."""
    from run_case import F12, stop_plan
    from simulate import simulate
    from solver import PointSet
    from wano_points import point_sets
    f = FLOWS[key]
    ref = LEADING["flows"][key]
    k = ref["k"]
    P = point_sets(f)
    Xs = [np.concatenate([a, b]) for a, b in zip(P["sensors"], P["val_sensors"])]
    tg, tc, stops, kind, idx = stop_plan(f.T)
    assert tg[k] == ref["t"]
    sel = stops <= tg[k]
    kd, ix = kind[sel], idx[sel]
    out, ps = {}, {}

    def on_stop(i, t, s, wh, th, A, info):
        if not ps:
            ps["s"] = PointSet(s.sp, *Xs)
        if kd[i] == 0 and ix[i] == k:
            F = s.fields(wh, th, t, A, second=True)
            out["q"] = ps["s"]([F[n] for n in F12])[:32, :4]

    simulate(f, f.re_list[LEADING["re_index"]], LEADING["n"], stops[sel], on_stop, workers=1)
    q, rms = np.asarray(ref["q"]), np.asarray(ref["rms"])
    assert np.all(np.abs(out["q"] - q) <= 1e-10 * rms[None, :] + 1e-9 * np.abs(q))


@pytest.mark.skipif(not (os.environ.get("WANO_SLOW_TESTS") and dns_data_present()),
                    reason="about 7 minutes per flow and the DNS data; set WANO_SLOW_TESTS=1 and WANO_DATA_DIR")
@pytest.mark.parametrize("key", NEW)
def test_full_horizon_reproduces_paper_data(key, tmp_path):
    """dns/run_case.py (light mode) at Re index 7 against the deposited sensors.npz and eval64.npy of the flow."""
    import run_case
    from wano.cases.dns import data_dir
    run_case.main([key, "7", "256", "--out", str(tmp_path), "--light", "--workers", "1"])
    new, old = tmp_path / key / "Re7", data_dir() / "dns" / key / "Re7"
    a, b = np.load(new / "sensors.npz"), np.load(old / "sensors.npz")
    for name in ("t", "X", "q", "dq", "d2q"):
        scale = np.sqrt((b[name][:4801] ** 2).mean((0, 1))) if b[name].ndim == 3 else 1.0
        assert np.all(np.abs(a[name] - b[name]) <= 1e-8 * np.maximum(scale, 1e-300)), name
    e, ref = np.load(new / "eval64.npy"), np.load(old / "eval64.npy", mmap_mode="r")
    rms = np.sqrt((np.asarray(ref) ** 2).mean((0, 1)))
    assert np.all(np.abs(e - ref).max((0, 1)) <= 1e-8 * np.maximum(rms, 1e-300))
