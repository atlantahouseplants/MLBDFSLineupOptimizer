"""Utilities for loading BallparkPal Excel outputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import pandas as pd

_BPP_FILE_STEMS = {
    "batters": "BallparkPal_Batters",
    "pitchers": "BallparkPal_Pitchers",
    "games": "BallparkPal_Games",
    "teams": "BallparkPal_Teams",
}


@dataclass(frozen=True)
class BallparkPalPaths:
    """Concrete file paths for a single BallparkPal export bundle."""

    batters: Path
    pitchers: Path
    games: Path
    teams: Path


def _normalize_column(name: str) -> str:
    """Convert BallparkPal column names to snake_case."""
    cleaned = name.strip().replace("%", "pct").replace("#", "num")
    buffer = []
    for char in cleaned:
        if char in " /()-":
            buffer.append("_")
        elif char == "\n":
            buffer.append("_")
        elif char.isupper() and buffer and buffer[-1].isalnum() and buffer[-1].islower():
            buffer.append("_" + char.lower())
        else:
            buffer.append(char.lower())
    normalized = "".join(buffer)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def _standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    standardized = df.copy()
    standardized.columns = [_normalize_column(col) for col in standardized.columns]
    return standardized


@dataclass
class BallparkPalBundle:
    """In-memory representation of the BallparkPal worksheets."""

    batters: pd.DataFrame
    pitchers: pd.DataFrame
    games: pd.DataFrame
    teams: pd.DataFrame

    def frames(self) -> Dict[str, pd.DataFrame]:
        return {
            "batters": self.batters,
            "pitchers": self.pitchers,
            "games": self.games,
            "teams": self.teams,
        }

    def summary(self) -> Dict[str, int]:
        return {name: len(frame) for name, frame in self.frames().items()}


class BallparkPalLoader:
    """Loads and normalizes BallparkPal Excel exports."""

    def __init__(self, source_dir: Path):
        self.source_dir = Path(source_dir).expanduser().resolve()
        if not self.source_dir.exists():
            raise FileNotFoundError(f"Source directory {self.source_dir} does not exist")

    def _latest_file(self, stem: str) -> Path:
        candidates = sorted(
            self.source_dir.glob(f"{stem}*.xlsx"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"No Excel files matching '{stem}*.xlsx' found in {self.source_dir}"
            )
        return candidates[0]

    def resolve_paths(self, overrides: Optional[Mapping[str, Path]] = None) -> BallparkPalPaths:
        overrides = overrides or {}
        resolved: Dict[str, Path] = {}
        for key, stem in _BPP_FILE_STEMS.items():
            if key in overrides and overrides[key] is not None:
                resolved[key] = Path(overrides[key]).expanduser().resolve()
            else:
                resolved[key] = self._latest_file(stem)
        return BallparkPalPaths(**resolved)

    def load_bundle(self, overrides: Optional[Mapping[str, Path]] = None) -> BallparkPalBundle:
        paths = self.resolve_paths(overrides)
        batters = _standardize_dataframe(pd.read_excel(paths.batters))
        pitchers = _standardize_dataframe(pd.read_excel(paths.pitchers))
        games = _standardize_dataframe(pd.read_excel(paths.games))
        teams = _standardize_dataframe(pd.read_excel(paths.teams))
        return BallparkPalBundle(batters=batters, pitchers=pitchers, games=games, teams=teams)

    def load_date_pinned_bundle(self, slate_date: str) -> BallparkPalBundle:
        """Load strictly date-pinned BallparkPal CSVs (or date-pinned Excels) for ``slate_date``.

        Never falls back to newest ``st_mtime`` Excel files so stale exports from a
        prior day can never silently contaminate a live slate run.
        """
        ds = str(slate_date).strip()
        if not ds:
            raise ValueError("slate_date must be a non-empty YYYY-MM-DD string.")

        csv_paths = {
            key: self.source_dir / f"bpp_{key}_{ds}.csv"
            for key in ("batters", "pitchers", "games", "teams")
        }
        if csv_paths["batters"].exists() and csv_paths["pitchers"].exists():
            batters = _standardize_dataframe(pd.read_csv(csv_paths["batters"]))
            pitchers = _standardize_dataframe(pd.read_csv(csv_paths["pitchers"]))
            games = (
                _standardize_dataframe(pd.read_csv(csv_paths["games"]))
                if csv_paths["games"].exists()
                else pd.DataFrame()
            )
            teams = (
                _standardize_dataframe(pd.read_csv(csv_paths["teams"]))
                if csv_paths["teams"].exists()
                else pd.DataFrame()
            )
            return BallparkPalBundle(batters=batters, pitchers=pitchers, games=games, teams=teams)

        # Fallback only to Excel files whose filename explicitly carries slate_date
        pinned_xlsx: Dict[str, Path] = {}
        missing_keys: list[str] = []
        for key, stem in _BPP_FILE_STEMS.items():
            matches = sorted(self.source_dir.glob(f"{stem}*{ds}*.xlsx"))
            if matches:
                pinned_xlsx[key] = matches[-1]
            else:
                missing_keys.append(f"bpp_{key}_{ds}.csv / {stem}*{ds}*.xlsx")

        if missing_keys:
            raise FileNotFoundError(
                f"Date-pinned BallparkPal files for {ds} not found in {self.source_dir} "
                f"(refusing newest-mtime fallback). Missing: {', '.join(missing_keys)}"
            )

        return self.load_bundle(overrides=pinned_xlsx)
