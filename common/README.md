# common/

Shared code used by every component.

| File | Purpose |
|---|---|
| `project_config.py` | Paths (`data/`, `models/`, `figures/`, `runs/`, nuclear-data library) and `ensure_project_dirs()`. |
| `repo_paths.py` | Adds every component folder to `sys.path`; each script imports it so modules can be shared by name across folders. |
| `diffusion2g.py` | Vectorised two-group finite-difference diffusion solver (LWR cores). |
| `diffusion_mg.py` | G-group solver for the fast-reactor pilot. Never use the two-group solver on the SFR. |
