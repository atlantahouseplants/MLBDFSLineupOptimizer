"""Configuration and strict local CORS settings for MLB Command Center (:8766)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class UIConfig:
    repo_root: Path = REPO_ROOT
    output_dir: Path = REPO_ROOT / "output"
    exports_dir: Path = REPO_ROOT / "exports"
    data_dir: Path = REPO_ROOT / "data"
    db_path: Path = REPO_ROOT / "data" / "slates.db"
    frontend_dist_dir: Path = REPO_ROOT / "ui" / "frontend" / "dist"
    port: int = 8766
    # Strict local CORS origins ONLY — never wildcard "*"
    cors_origins: Tuple[str, ...] = (
        "http://127.0.0.1:8766",
        "http://localhost:8766",
    )


def get_ui_config() -> UIConfig:
    out = Path(os.environ.get("MLB_UI_OUTPUT_DIR", str(REPO_ROOT / "output")))
    exp = Path(os.environ.get("MLB_UI_EXPORTS_DIR", str(REPO_ROOT / "exports")))
    db = Path(os.environ.get("MLB_UI_DB_PATH", str(REPO_ROOT / "data" / "slates.db")))
    return UIConfig(
        repo_root=REPO_ROOT,
        output_dir=out,
        exports_dir=exp,
        data_dir=REPO_ROOT / "data",
        db_path=db,
        frontend_dist_dir=REPO_ROOT / "ui" / "frontend" / "dist",
    )
