"""The 15 DNS flows as WANO sees them (skipped unless the DNS data are present in WANO_DATA_DIR/dns): parameters, the
three data routes (training sensors, initial condition, evaluation set), the refusal of any other query, the closed-form
forcing of the residual; and the fingerprint that tells the paper's DNS data from other data."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import dns_data_present

PARAMS = {"DNS1_osc_heat": (83.77580409572782, 1.0, 1.0), "DNS2_hot_spot": (20.138920973796445, 1.0, 0.0),
          "DNS3_vortices_passive": (19.17993850718938, 0.0, 0.0), "DNS4_vortex_heat_pulse": (49.6, 0.0, 0.0),
          "DNS5_pulsing_shear_mode": (47.1238898038469, 1.0, 0.04),
          "DNS6_pulsing_shear_spots": (47.1238898038469, 1.0, 0.04),
          "DNS7_pulsing_offset_mode": (47.1238898038469, 1.0, 0.04),
          "DNS8_systolic_shear_spots": (41.88790204786391, 1.0, 0.04),
          "DNS9_pulsing_offset_spots": (47.1238898038469, 1.0, 0.04),
          "DNS10_travelling_heat": (41.88790204786391, 1.0, 0.25), "DNS11_jet_front": (41.88790204786391, 1.0, 0.0),
          "DNS12_patch_collapse": (37.69911184307752, 1.0, 0.25), "DNS13_heat_pulse_train": (48.6, 1.0, 0.0),
          "DNS14_thermal_pair": (40.0, 1.0, 0.0), "DNS15_counterflow_heat": (37.69911184307752, 0.0, 0.0)}


def test_params_cover_the_dns_flows():
    from wano.keys import DNS_FLOWS
    assert list(PARAMS) == list(DNS_FLOWS) and len(PARAMS) == 15


def test_data_digest():
    """The fingerprint covers the 14 files WANO reads per flow, in any order of the manifest, and nothing else."""
    from wano.cases.dns import WANO_FILES, data_digest
    files = {rel: dict(sha256=f"{i:064x}", bytes=i) for i, rel in enumerate(WANO_FILES)}
    d = data_digest(files)
    assert len(WANO_FILES) == 14 and len(d) == 64
    assert data_digest(dict(reversed(list(files.items())))) == d
    assert data_digest(dict(files, **{"Re2/snapshots.h5": dict(sha256="0" * 64, bytes=1)})) == d
    assert data_digest(dict(files, **{"Re0/eval64.npy": dict(sha256="f" * 64, bytes=1)})) != d
    assert data_digest({k: v for k, v in files.items() if k != "ic_p0.npz"}) is None


@pytest.mark.skipif(not dns_data_present(), reason="DNS data not present (set WANO_DATA_DIR)")
@pytest.mark.parametrize("key", sorted(PARAMS))
def test_dns_routes(key):
    from wano.cases import lookup
    from wano.exact import fields_np
    from wano.sensors import sensor_points
    case = lookup(key)
    assert (case.T, case.Ri, case.N2, case.Pr, case.dim) == PARAMS[key] + (1.0, 2)
    assert case.extra["periodic"] == (0, 1) and case.extra["gauge"] == "p_zero_mean"
    data = case.fields.__self__
    # route 1: the training sensors at a training Re, at stored times, reproduce the stored series exactly
    S = data.sensors(3)
    X = sensor_points(case)
    t = S["t"][[5, 999, 2400]]
    got = fields_np(case, [np.repeat(a, t.size) for a in X], np.tile(t, X[0].size), case.re_list[3])
    got = got.reshape(-1, t.size, 4)
    order = [int(np.flatnonzero((S["X"][0] == x) & (S["X"][1] == y))[0]) for x, y in zip(*X)]
    assert np.array_equal(got, np.transpose(S["q"][[5, 999, 2400]][:, order], (1, 0, 2)))
    # route 3: the evaluation points at an evaluation time, at a test Re, are the stored values
    E = data.eval64(8)
    v = fields_np(case, data.eval_X, np.full(data.eval_X[0].size, data.eval_t[100]), case.re_list[8])
    assert np.array_equal(v, E[100])
    # route 2: t = 0 is the analytic initial condition, equal to the stored DNS state
    v0 = fields_np(case, data.eval_X, np.zeros(data.eval_X[0].size), case.re_list[0])
    rms = np.sqrt((np.asarray(data.eval64(0)) ** 2).mean((0, 1)))
    assert np.all(np.abs(v0 - data.eval64(0)[0]).max(0) <= 1e-10 * np.maximum(rms, 1e-30))
    # anything else has no DNS value
    with pytest.raises(KeyError):
        fields_np(case, [np.array([1.0]), np.array([2.0])], np.array([1.0]), case.re_list[3])
    # the data are those of the paper, and the forcing of the residual is the flow's closed form
    assert case.extra["grid"]["paper_data"] and case.extra["grid"]["label"] == key.split("_")[0]
    flows = _dns_flows()
    if flows[key].forcing_np is not None:
        x, y = data.eval_X[0][:500], data.eval_X[1][:500]
        t = np.linspace(0.0, case.T, 500)
        for Re in (case.re_list[1], case.re_list[8]):
            a, b = case.forcing((x, y), t, Re), flows[key].forcing_np((x, y), t, Re)
            assert all(np.array_equal(a[q], b[q]) for q in ("fx", "fy", "q"))


def _dns_flows():
    import sys
    from conftest import REPO
    sys.path.insert(0, str(REPO / "dns"))
    from flows import FLOWS
    return FLOWS
