"""The planner reproduces the plans of the paper (data/paper_plans.json) for the 29 benchmark flows and, when their data
are present, the 15 DNS flows; the flow names follow the families and the order of sigma1; sigma1, the window count and
the cuts behave as specified; the shipped scales equal a recomputation from the closed form (exactly on the machine
that wrote them, to rounding elsewhere)."""
from __future__ import annotations

import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from conftest import REPO, dns_data_present
from wano.keys import DNS_FLOWS, FAMILIES, FLOWS, by_family, family, short
from wano.partition import equal_edges, planned_edges
from wano.sigma import sigma1, window_count

PAPER = json.loads((REPO / "data" / "paper_plans.json").read_text())["flows"]


def _plan(key):
    """Worker: one flow's plan (a fresh process, so the flows plan in parallel)."""
    sys.path.insert(0, str(REPO))
    import torch
    torch.set_num_threads(1)
    from wano.cases import lookup
    from wano.planner import make_plan
    return make_plan(lookup(key)).summary()


@pytest.fixture(scope="module")
def plans():
    keys = list(FLOWS) + (list(DNS_FLOWS) if dns_data_present() else [])
    keys.sort(key=lambda k: k not in ("I1_surge_pipe_heat_3d", "I2_couette_startstop_heat_2d"))   # slowest first
    with ProcessPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        return dict(zip(keys, ex.map(_plan, keys)))


@pytest.mark.parametrize("key", FLOWS + DNS_FLOWS)
def test_plan_matches_paper(plans, key):
    if key not in plans:
        pytest.skip("DNS data not present (set WANO_DATA_DIR)")
    p, ref = plans[key], PAPER[key]
    assert p["N"] == ref["N"]
    assert p["one_network"] == ref["one_network"] == (ref["sigma1"] < 0.8)
    assert p["sigma1"] == pytest.approx(ref["sigma1"], rel=1e-9)
    for a, b in ((p["edges"], ref["edges"]), (p["equal_edges"], ref["equal_edges"])):
        assert len(a) == len(b) == p["N"] + 1
        assert np.allclose(a, b, rtol=0.0, atol=1e-9 * p["T"])


def test_paper_plans_summary():
    """8 flows with sigma1 < 0.8 train a single network; the other 21 split into 9 to 20 windows, 320 in all."""
    bench = {k: PAPER[k] for k in FLOWS}
    one = sorted(short(k) for k, v in bench.items() if v["one_network"])
    assert one == ["I1", "I2", "I3", "P1", "P2", "S1", "S2", "S3"]
    split = [v["N"] for v in bench.values() if not v["one_network"]]
    assert (len(split), min(split), max(split), sum(split)) == (21, 9, 20, 320)
    assert all(v["edges"][1] <= v["edges"][-1] / 8 + 1e-9 for v in PAPER.values())      # first window <= T/8
    bands = [sum(lo <= v["sigma1"] < hi for v in bench.values()) for lo, hi in ((0, 0.8), (0.8, 1.2), (1.2, np.inf))]
    assert bands == [8, 8, 13]


def test_flow_names():
    """A benchmark flow is named by the letter of its family and its rank by sigma1 within the family, from the
    lowest: 29 flows in five families, 20 in 2D and 9 in 3D. The DNS flows are DNS1 to DNS15."""
    from wano.cases import CASES, flow_table
    table = flow_table()
    assert [r["key"] for r in table] == by_family() and sorted(by_family()) == sorted(FLOWS)
    assert [sum(r["letter"] == f for r in table) for f in FAMILIES] == [5, 7, 6, 6, 5]
    assert [sum(r["dim"] == d for r in table) for d in (2, 3)] == [20, 9]
    for letter, name in FAMILIES.items():
        rows = [r for r in table if r["letter"] == letter]
        assert [r["name"] for r in rows] == [f"{letter}{i}" for i in range(1, len(rows) + 1)]
        assert all(r["family"] == name == family(r["key"]) == CASES[r["key"]].family for r in rows)
        s1 = [PAPER[r["key"]]["sigma1"] for r in rows]
        assert s1 == sorted(s1)
    assert [short(k) for k in DNS_FLOWS] == [f"DNS{i}" for i in range(1, 16)] and family(DNS_FLOWS[0]) is None


def test_window_count():
    assert [window_count(s) for s in (0.11, 0.46, 0.79, 1.03, 1.25, 1.35, 4.61)] == [4, 5, 8, 10, 12, 14, 20]


def test_sigma1_of_canonical_signals():
    """sigma1 of a periodic signal is about 1; it is unchanged when the amplitude is rescaled."""
    T, n_t = 10.0, 2401
    t = np.linspace(0.0, T, n_t)
    q = np.zeros((4, n_t, 3, 4))
    for f in range(4):
        q[:, :, :, f] = np.sin(2 * np.pi * 10 * t / T + f)[None, :, None]
    s = sigma1(q, T)
    assert s == pytest.approx(1.0, abs=0.05)
    assert sigma1(7.5 * q, T) == pytest.approx(s, rel=1e-12)


def test_cuts_cap_and_equal_edges():
    """A burst near t = 0 pulls the first equal-load window below T/8 or the cap makes it exactly T/8; windows stay
    within [0.25, 3] T/N."""
    t = np.linspace(0.0, 40.0, 241)
    M = 1.0 + 30.0 * np.exp(-((t - 25.0) / 0.5) ** 2)
    e = planned_edges(t, M, 10)
    assert e[0] == 0.0 and e[-1] == 40.0 and len(e) == 11
    assert e[1] <= 40.0 / 8 + 1e-9
    L = np.diff(e)
    assert L.min() >= 0.25 * 4.0 - 1e-9 and L.max() <= 3 * 40.0 / 9 + 1e-9
    assert np.array_equal(equal_edges(40.0, 4), [0.0, 10.0, 20.0, 30.0, 40.0])


def _skeleton(v):
    """The structure of a JSON value with every number replaced by 0 (strings and booleans kept)."""
    if isinstance(v, dict):
        return {k: _skeleton(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_skeleton(x) for x in v]
    return v if isinstance(v, (bool, str)) else 0


def _numbers(v):
    if isinstance(v, dict):
        return [x for k in sorted(v) for x in _numbers(v[k])]
    if isinstance(v, list):
        return [x for e in v for x in _numbers(e)]
    return [] if isinstance(v, (bool, str)) else [float(v)]


@pytest.mark.parametrize("key", ["P4_stokes_beats", "T4_tg_uniform_sweep"])
def test_shipped_scales_equal_recomputation(key):
    """Every entry to a relative 1e-12, with an absolute floor of 1e-9 of the entry's largest magnitude: terms that a
    flow satisfies exactly (the divergence, P4's advection) come out as finite-difference round-off of about 1e-13,
    which differs between CPUs and numpy builds."""
    from wano.cases import CASES
    from wano.scales import compute_scales
    shipped = json.loads((REPO / "data" / "scales" / f"{key}.json").read_text())
    got = json.loads(json.dumps(compute_scales(CASES[key])))
    assert _skeleton(got) == _skeleton(shipped)
    for k in shipped:
        a, b = np.asarray(_numbers(got[k])), np.asarray(_numbers(shipped[k]))
        if b.size:
            assert np.allclose(a, b, rtol=1e-12, atol=1e-9 * np.abs(b).max()), k
