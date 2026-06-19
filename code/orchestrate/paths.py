"""Path resolution that works regardless of the caller's working directory.

Everything is derived from ``__file__`` so the tool can be launched from any cwd.
Dataset and output locations can be overridden by callers (CLI args).
"""
from __future__ import annotations

from pathlib import Path

# orchestrate/paths.py -> orchestrate/ -> code/ -> repo root
PACKAGE_DIR = Path(__file__).resolve().parent
CODE_DIR = PACKAGE_DIR.parent
REPO_ROOT = CODE_DIR.parent

DATASET_DIR = REPO_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"

SAMPLE_CLAIMS = DATASET_DIR / "sample_claims.csv"
TEST_CLAIMS = DATASET_DIR / "claims.csv"
USER_HISTORY = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS = DATASET_DIR / "evidence_requirements.csv"

# Default final-prediction output lives at the repo root (per the challenge contract).
DEFAULT_OUTPUT = REPO_ROOT / "output.csv"

# Caches / telemetry / eval artifacts live under code/ and are excluded from code.zip.
CACHE_DIR = CODE_DIR / ".cache"
TELEMETRY_DIR = CODE_DIR / ".telemetry"
ARTIFACTS_DIR = CODE_DIR / "evaluation" / "artifacts"


def resolve_image_path(image_path: str, dataset_dir: Path | None = None) -> Path:
    """Resolve an ``image_paths`` entry (e.g. ``images/test/case_001/img_1.jpg``).

    Paths in the CSV are relative to the dataset directory. The resolved path is
    confined to the dataset directory: any value that escapes it (``../`` traversal
    or an absolute path outside it) raises ``ValueError``. Untrusted CSV values must
    not be able to read arbitrary files.
    """
    base = (dataset_dir or DATASET_DIR).resolve()
    candidate = (base / image_path).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"image path escapes dataset directory: {image_path!r}")
    return candidate


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
