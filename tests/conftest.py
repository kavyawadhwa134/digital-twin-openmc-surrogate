import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import repo_paths  # noqa: E402,F401  (puts every component folder on sys.path)
