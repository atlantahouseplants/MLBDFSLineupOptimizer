"""Configuration and strict local CORS settings for MLB Command Center (:8766)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]


def build_cors_origins(
    host: str = "127.0.0.1",
    port: int = 8766,
    extra_origins: str = "",
) -> Tuple[str, ...]:
    """Derive explicit CORS origins dynamically from --host/--port (NEVER wildcard '*')."""
    p = int(port)
    origins: list[str] = [
        f"http://127.0.0.1:{p}",
        f"http://localhost:{p}",
    ]
    h = str(host or "").strip()
    if h and h not in ("127.0.0.1", "localhost", "0.0.0.0", "::"):
        origins.append(f"http://{h}:{p}")
    for raw in str(extra_origins or "").split(","):
        cand = raw.strip().rstrip("/")
        if cand and cand != "*" and (cand.startswith("http://") or cand.startswith("https://")):
            origins.append(cand)
    return tuple(dict.fromkeys(origins))


@dataclass(frozen=True)
class UIConfig:
    repo_root: Path = REPO_ROOT
    output_dir: Path = REPO_ROOT / "output"
    exports_dir: Path = REPO_ROOT / "exports"
    data_dir: Path = REPO_ROOT / "data"
    db_path: Path = REPO_ROOT / "data" / "slates.db"
    frontend_dist_dir: Path = REPO_ROOT / "ui" / "frontend" / "dist"
    host: str = "127.0.0.1"
    port: int = 8766
    # Strict explicit CORS origins ONLY — never wildcard "*"
    cors_origins: Tuple[str, ...] = (
        "http://127.0.0.1:8766",
        "http://localhost:8766",
    )


def get_ui_config() -> UIConfig:
    out = Path(os.environ.get("MLB_UI_OUTPUT_DIR", str(REPO_ROOT / "output")))
    exp = Path(os.environ.get("MLB_UI_EXPORTS_DIR", str(REPO_ROOT / "exports")))
    db = Path(os.environ.get("MLB_UI_DB_PATH", str(REPO_ROOT / "data" / "slates.db")))
    host = os.environ.get("MLB_UI_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.environ.get("MLB_UI_PORT", "8766"))
    except ValueError:
        port = 8766
    extra = os.environ.get("MLB_UI_CORS_ORIGINS", "")
    origins = build_cors_origins(host=host, port=port, extra_origins=extra)
    return UIConfig(
        repo_root=REPO_ROOT,
        output_dir=out,
        exports_dir=exp,
        data_dir=REPO_ROOT / "data",
        db_path=db,
        frontend_dist_dir=REPO_ROOT / "ui" / "frontend" / "dist",
        host=host,
        port=port,
        cors_origins=origins,
    )
