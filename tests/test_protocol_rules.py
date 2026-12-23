"""Static checks that enforce the conventions the project depends on."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ["common", "01_lwr_pincell", "02_assembly", "03_core_closure", "04_sfr_gen_iv",
             "05_hux_xs_lookup", "06_digital_twin"]


def _all_scripts():
    for d in CODE_DIRS:
        yield from (ROOT / d).rglob("*.py")


def _scripts_building_openmc_settings():
    for p in _all_scripts():
        src = p.read_text()
        if "openmc.Settings()" in src:
            yield p, src


def _multigroup_only(src):
    """Every Settings object in the script is multi-group (no temperature-dependent nuclide data to interpolate)."""
    return src.count('"multi-group"') >= src.count("openmc.Settings()")


def test_every_openmc_model_enables_temperature_interpolation():
    missing = [p.name for p, s in _scripts_building_openmc_settings()
               if not _multigroup_only(s) and '"method": "interpolation"' not in s and "'method': 'interpolation'" not in s]
    assert not missing, f"missing settings.temperature interpolation: {missing}"


def test_every_openmc_model_fixes_the_random_seed():
    missing = [p.name for p, s in _scripts_building_openmc_settings() if ".seed" not in s]
    assert not missing, f"scripts without a fixed seed: {missing}"


def test_core_scripts_import_cleanly():
    for p in ("common/diffusion2g.py", "02_assembly/surrogate_uq.py", "03_core_closure/analyze_core_campaign.py",
              "03_core_closure/run_core_campaign.py"):
        ast.parse((ROOT / p).read_text())


def test_every_script_parses():
    for p in _all_scripts():
        ast.parse(p.read_text(), filename=str(p))
