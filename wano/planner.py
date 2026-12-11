"""The plan of a flow, made before any training from the training sensors alone: sigma1, the window count N, whether
WANO trains a single network (sigma1 < 0.8), WANO's cuts and the equal-window cuts of the same N."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .cases.base import Case
from .partition import equal_edges, planned_edges
from .scales import load_scales
from .sensors import SENSOR_SEED, sensor_points, sensor_scales, sensor_series
from .sigma import ONE_NETWORK_BELOW, sigma1, window_count


@dataclass
class Plan:
    flow: str
    T: float
    sigma1: float
    N: int
    one_network: bool              # sigma1 < 0.8: WANO trains a single network over [0, T]
    edges: list                    # WANO's N + 1 window edges (the split chain)
    equal_edges: list              # N equal windows
    monitor_t: list
    monitor: list
    timing: dict = field(default_factory=dict)
    scales: dict = field(default_factory=dict, repr=False)   # the scales a run trains with (sensor version)

    def summary(self) -> dict:
        return dict(flow=self.flow, T=self.T, sigma1=self.sigma1, N=self.N, one_network=self.one_network,
                    edges=self.edges, equal_edges=self.equal_edges)


def make_plan(case: Case, n_sensors: int = 0, sensor_seed: int = SENSOR_SEED, cache_dir=None) -> Plan:
    """Plan a flow. ``timing`` separates reading the sensor data (closed-form evaluations or DNS interpolation at the
    sensors) from the planning arithmetic itself (sigma1, and the cuts by dynamic programming)."""
    t0 = time.perf_counter()
    X = sensor_points(case, n_sensors, sensor_seed)
    scales = sensor_scales(case, load_scales(case, cache_dir), X)
    q = sensor_series(case, X)
    t1 = time.perf_counter()
    s1 = sigma1(q, case.T)
    N = window_count(s1)
    t2 = time.perf_counter()
    t, M = np.asarray(scales["monitor_t"]), np.asarray(scales["monitor"])
    edges = planned_edges(t, M, N)
    equal = equal_edges(float(t[-1]), N)
    t3 = time.perf_counter()
    return Plan(flow=case.key, T=float(case.T), sigma1=s1, N=N, one_network=s1 < ONE_NETWORK_BELOW,
                edges=[float(e) for e in edges], equal_edges=[float(e) for e in equal], monitor_t=t.tolist(),
                monitor=M.tolist(), timing=dict(sensor_data_s=t1 - t0, sigma1_s=t2 - t1, cuts_s=t3 - t2),
                scales=scales)
