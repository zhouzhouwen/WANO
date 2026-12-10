"""Shared settings of the test suite: the repository on sys.path, the CPU (the tests never use a GPU) and the thread
count of the closed-form evaluations of the paper's runs (the tests compare with stored values)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["WANO_EXACT_THREADS"] = "6"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def dns_data_present() -> bool:
    """Whether the DNS data of all 15 flows are found in WANO_DATA_DIR/dns (default ./data/dns)."""
    from wano.cases.dns import data_dir
    from wano.keys import DNS_FLOWS
    return all((data_dir() / "dns" / k / "manifest.json").exists() for k in DNS_FLOWS)
