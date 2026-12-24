"""One finished item of run_replication.py must not touch the run folders of items that are still running."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("openmc")
import run_core_campaign as rc  # noqa: E402
import run_replication as rr  # noqa: E402


def test_a_finished_item_removes_only_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(rr, "OUT", tmp_path / "out")
    monkeypatch.setattr(rr, "openmc", SimpleNamespace(config={"cross_sections": "lib/cross_sections.xml"}, __version__="test"))
    monkeypatch.setattr(rc, "RUNS_DIR", tmp_path / "runs")

    def lattice(cfg, t, mc, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "statepoint.h5").write_text("x")
        return {"k_inf": 1.0}

    def core(cfg):
        folder = rc.RUNS_DIR / "core_campaign" / f"cfg_{cfg['id']:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "statepoint.h5").write_text("x")
        return {"cfg": cfg}

    monkeypatch.setattr(rc, "run_reference_type", lattice)
    monkeypatch.setattr(rc, "run_config", core)
    others = [tmp_path / "runs/replication/hs/hs_003_001", tmp_path / "runs/replication/core/core_campaign/cfg_006"]
    for o in others:
        o.mkdir(parents=True)
    rr.run("hs", ["3", "0"])
    rr.run("core", ["3"])
    assert all(o.exists() for o in others)
    assert not (tmp_path / "runs/replication/hs/hs_003_000").exists() and not (tmp_path / "runs/replication/core/core_campaign/cfg_003").exists()
    d = json.loads((tmp_path / "out/runs/hs_003_000.json").read_text())
    assert d["seed"] == 4_000_000 + rr.configs()[3]["seed"] + 1 and d["library"] == "lib"
