"""Where the raw datasets and the derived caches live. Every location can be moved with an environment variable."""
import os
from pathlib import Path


def _env_path(var, default):
    return Path(os.environ.get(var, default)).expanduser()


PN2021_DIR = _env_path("PN2021_DIR", "~/data/physionet-challenge-2021")
CACHE_DIR = _env_path("FLPART_CACHE", "~/data/fed-ecg-unseen-hospital-cache")
PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results"
