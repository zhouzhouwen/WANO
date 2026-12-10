"""The 29 benchmark flows (closed forms) and the 15 DNS flows of the paper.

``CASES`` holds the closed-form flows, added to it when this package is imported: the 29 of the paper and any flow
that a module imported below adds with ``register(Case(...))``. The DNS flows are built on first use from their
data (``wano.cases.dns``), so ``lookup`` is the one entry point for any flow key. ``flow_table`` lists the benchmark
flows by family.
"""
from __future__ import annotations

from ..keys import ALL_FLOWS, DNS_FLOWS, FAMILIES, FLOWS, by_family, family, short  # noqa: F401
from .base import CASES, NPX, THX, Case, re_grid, register  # noqa: F401
from . import closed_form, closed_form_events  # noqa: E402,F401  (each import registers its flows into CASES)

assert set(FLOWS) <= set(CASES), "the closed-form modules must register the 29 flows of the paper"
assert all(CASES[k].family == family(k) for k in FLOWS), "the letter of a flow key must name the flow's family"


def lookup(key: str) -> Case:
    """The flow of a key: a closed-form flow of CASES, or a DNS flow built from the data in WANO_DATA_DIR/dns."""
    if key in CASES:
        return CASES[key]
    if key in DNS_FLOWS:
        from .dns import dns_case
        return dns_case(key)
    raise KeyError(f"unknown flow {key!r}; known: {', '.join(list(CASES) + list(DNS_FLOWS))}")


def flow_table() -> list[dict]:
    """The benchmark flows by family, then by number: name, key, family letter and name, dimension and title."""
    return [dict(name=short(k), key=k, letter=k[0], family=CASES[k].family, dim=CASES[k].dim, title=CASES[k].title)
            for k in by_family()]
