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


def test_gaussian_process_fits_do_not_depend_on_the_global_random_state():
    """The optimiser restarts once had no seed, so a refit could stop at another solution."""
    import numpy as np
    from train_assembly_surrogate import SubsampledGPR
    rng = np.random.default_rng(0)
    X, y = rng.uniform(size=(40, 3)), rng.normal(size=40)                 # noise only: several local optima
    np.random.seed(1)
    a = SubsampledGPR(random_state=0).fit(X, y)._gpr
    np.random.seed(2)
    b = SubsampledGPR(random_state=0).fit(X, y)._gpr
    assert a.random_state == 0 and np.array_equal(a.kernel_.theta, b.kernel_.theta)


def test_every_gaussian_process_has_a_seed():
    for p in _all_scripts():
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "GaussianProcessRegressor":
                assert "random_state" in {k.arg for k in node.keywords}, f"{p.name}:{node.lineno}"
