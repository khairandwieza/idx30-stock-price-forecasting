"""Paths shared by the report figure scripts."""
from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES = REPO_ROOT / "results" / "tables"
artifact_path = Path(os.environ.get("IDX30_ARTIFACT_ROOT", REPO_ROOT / "local")).expanduser()
ARTIFACT_ROOT = (REPO_ROOT / artifact_path).resolve()
OUTPUT_DIR = ARTIFACT_ROOT / "rendered_figures"
