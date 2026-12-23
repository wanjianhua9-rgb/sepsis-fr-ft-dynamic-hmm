"""Portable path configuration (zero hardcoded local machine paths)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("ICU_DATA_ROOT", REPO_ROOT / "data"))
DERIVED_DIR = Path(os.environ.get("DERIVED_DIR", REPO_ROOT / "derived"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("FIGURES_DIR", REPO_ROOT / "figures"))

for _d in (DERIVED_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
