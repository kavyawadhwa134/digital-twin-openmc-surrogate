"""Put every component folder on ``sys.path`` so scripts can import each other by module name.

The study is one pipeline split into component folders (pin cell -> assembly -> core, plus SFR,
HUX and the digital twin), and later stages reuse earlier ones (e.g. the SFR sweep reuses the
assembly Latin-hypercube sampler). Each entry-point script adds ``common/`` to the path and
imports this module; flat module names are kept so previously pickled surrogate bundles still load.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

COMPONENT_DIRS = [
    "common",
    "01_lwr_pincell",
    "02_assembly",
    "03_core_closure",
    "04_sfr_gen_iv",
    "05_hux_xs_lookup",
    "05_hux_xs_lookup/rejected_value_mlp",
    "06_digital_twin",
    "deliverables",  # local only (git-ignored); harmless if absent
]

for _d in reversed(COMPONENT_DIRS):
    _p = str(PROJECT_ROOT / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
