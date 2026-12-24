import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)


def need_data(what):
    """Skip a test whose stored result is absent; with REPRO_STRICT=1 (package check) fail instead."""
    msg = f"{what} not found: unpack the data archive first (REPRODUCE.md)"
    if os.environ.get("REPRO_STRICT") == "1":
        pytest.fail(msg)
    pytest.skip(msg)
