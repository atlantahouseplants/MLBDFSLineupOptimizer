"""Join real 2026 FanDuel MLB salary/position CSVs onto the 24-slate backtest dataset."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from slate_optimizer.ingestion.aliases import load_alias_map
from slate_optimizer.ingestion.text_utils import canonicalize_series, canonicalize_string

DEFAULT_PLAYER_GAMES_PATH = Path(__file__).resolve().parents[3] / "data" / "backtest" / "player_games.csv.gz"
DEFAULT_SALARIES_DIR = Path(__file__).resolve().parents[3] / "data" / "backtest" / "fd_salaries"
DEFAULT_JOINED_OUT_PATH = Path(__file__).resolve().parents[3] / "data" / "backtest" / "player_games_with_salaries.csv.gz"
DEFAULT_AUDIT_OUT_PATH = Path(__file__).resolve().parents[3] / "data" / "backtest" / "salary_join_audit.csv"
DEFAULT_ALIAS_PATH = Path(__file__).resolve().parents[3] / "config" / "player_aliases.json"

# Canonical BPP-name -> FanDuel-name overrides verified on the Jul 19 - Aug 11, 2026 slates.
_BUILTIN_BACKTEST_ALIASES: Dict[str, str] = {
    "christian enstrand": "christian encarnacionstrand",
    "enrique hernandez": "kike hernandez",
    "kike hernandez": "enrique hernandez",
}

_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\b")
_VERSION_SUFFIX_RE = re.compile(r"-v(\d+)\.csv$", re.IGNORECASE)


@dataclass
class SalaryJoinResult:
    """Output of joining real FanDuel salaries onto backtest player-games."""

    joined: pd.DataFrame
    audit: pd.DataFrame
    selected_files: Dict[str, Path]

    @property
    def total_in_slate_starters(self) -> int:
        return int(self.audit["in_slate_starters"].sum()) if not self.audit.empty else 0

    @property
    def total_matched_starters(self) -> int:
        return int(self.audit["matched_starters"].sum()) if not self.audit.empty else 0

    @property
    def overall_match_rate(self) -> float:
        denom = self.total_in_slate_starters
        return float(self.total_matched_starters / denom) if denom > 0 else 0.0


def _version_rank(path: Path) -> int:
    match = _VERSION_SUFFIX_RE.search(path.name)
    return int(match.group(1)) if match else 0


def discover_canonical_salary_files(salaries_dir: Path | str = DEFAULT_SALARIES_DIR) -> Dict[str, Path]:
    """Select one canonical main-slate FanDuel players-list CSV per date.

    When multiple CSVs exist for a date (e.g., main + early slate, or ``-v1`` / ``-v2``
    refreshes), deterministically prefer the largest game count (main slate), then highest
    version suffix, then largest player count, then lexicographically latest filename.
    """
    root = Path(salaries_dir)
    if not root.exists():
        raise FileNotFoundError(f"FanDuel salary directory not found: {root}")

    grouped: Dict[str, List[Path]] = {}
    for csv_path in sorted(root.glob("*.csv")):
        m = _DATE_PREFIX_RE.match(csv_path.name)
        if not m:
            continue
        grouped.setdefault(m.group(1), []).append(csv_path)

    selected: Dict[str, Path] = {}
    for slate_date, paths in sorted(grouped.items()):
        if len(paths) == 1:
            selected[slate_date] = paths[0]
            continue
        scored: List[Tuple[int, int, int, str, Path]] = []
        for p in paths:
            df = pd.read_csv(p, usecols=lambda c: c in {"Game", "Id"})
            n_games = int(df["Game"].dropna().nunique()) if "Game" in df.columns else 0
            scored.append((n_games, _version_rank(p), len(df), p.name, p))
        scored.sort(reverse=True)
        selected[slate_date] = scored[0][4]
    return selected


def _build_alias_lookup(alias_path: Optional[Path] = None) -> Dict[str, str]:
    lookup = dict(_BUILTIN_BACKTEST_ALIASES)
    candidate = alias_path if alias_path is not None else DEFAULT_ALIAS_PATH
    if candidate and Path(candidate).exists():
        try:
            raw = load_alias_map(Path(candidate))
            for src, dst in raw.items():
                c_src = canonicalize_string(src)
                c_dst = canonicalize_string(dst)
                if c_src and c_dst:
                    lookup[c_src] = c_dst
        except Exception:
            pass
    return lookup


def _load_fd_salary_table(csv_path: Path) -> pd.DataFrame:
    fd = pd.read_csv(csv_path)
    full_fallback = (
        fd.get("First Name", pd.Series("", index=fd.index)).fillna("").astype(str).str.strip()
        + " "
        + fd.get("Last Name", pd.Series("", index=fd.index)).fillna("").astype(str).str.strip()
    ).str.strip()
    display_name = fd.get("Nickname", full_fallback).fillna(full_fallback).astype(str).str.strip()
    position = fd.get("Position", "").fillna("").astype(str).str.upper().str.strip()
    roster_pos = fd.get("Roster Position", position).fillna(position).astype(str).str.upper().str.strip()
    role = position.map(lambda p: "pitcher" if p == "P" else "batter")

    out = pd.DataFrame(
        {
            "fd_player_id_real": fd["Id"].astype(str).str.strip(),
            "fd_name": display_name,
            "fd_canonical_name": canonicalize_series(display_name),
            "fd_team": fd["Team"].fillna("").astype(str).str.upper().str.strip(),
            "fd_opponent": fd.get("Opponent", "").fillna("").astype(str).str.upper().str.strip(),
            "fd_role": role,
            "fd_position": position,
            "fd_roster_position": roster_pos,
            "fd_salary": pd.to_numeric(fd["Salary"], errors="coerce").fillna(0).astype(int),
            "fd_game": fd.get("Game", "").fillna("").astype(str).str.strip(),
            "fd_fppg": pd.to_numeric(fd.get("FPPG"), errors="coerce").fillna(0.0),
            "fd_injury_indicator": fd.get("Injury Indicator", "").fillna("").astype(str).str.strip(),
            "fd_probable_pitcher": fd.get("Probable Pitcher", "").fillna("").astype(str).str.strip(),
        }
    )
    out["fd_last_name"] = out["fd_canonical_name"].str.split().str[-1].fillna("")
    out["fd_first_initial"] = out["fd_canonical_name"].str[:1].fillna("")
    return out


def join_backtest_salaries(
    player_games: pd.DataFrame,
    salaries_dir: Path | str = DEFAULT_SALARIES_DIR,
    alias_path: Optional[Path] = None,
) -> SalaryJoinResult:
    """Attach real FanDuel MLB salaries, IDs, and roster positions onto ``player_games``."""
    selected_files = discover_canonical_salary_files(salaries_dir)
    aliases = _build_alias_lookup(alias_path)

    df = player_games.copy()
    df["synthetic_player_id"] = df["fd_player_id"].astype(str)
    df["_team_u"] = df["team_code"].fillna("").astype(str).str.upper().str.strip()
    df["_role_u"] = df["player_type"].fillna("").astype(str).str.lower().str.strip()
    df["_cname"] = canonicalize_series(df["full_name"])

    # Initialize joined output columns
    df["in_fd_slate"] = False
    df["salary_matched"] = False
    df["roster_position"] = ""
    df["fd_position"] = ""
    df["fd_game"] = ""
    df["fd_fppg"] = 0.0
    df["injury_indicator"] = ""
    df["probable_pitcher"] = ""
    df["fd_salary_file"] = ""

    audit_rows: List[Dict[str, object]] = []

    for slate_date, csv_path in sorted(selected_files.items()):
        date_mask = df["date"].astype(str) == slate_date
        if not date_mask.any():
            continue

        fd = _load_fd_salary_table(csv_path)
        fd_teams = set(fd["fd_team"].unique())
        n_fd_games = int(fd["fd_game"].replace("", pd.NA).dropna().nunique())

        # Primary lookup: (team, role, canonical_name) -> row dict (prefer highest salary on edge dupes)
        fd_sorted = fd.sort_values("fd_salary", ascending=False)
        primary_lookup: Dict[Tuple[str, str, str], Dict[str, object]] = {}
        for rec in fd_sorted.to_dict("records"):
            key = (str(rec["fd_team"]), str(rec["fd_role"]), str(rec["fd_canonical_name"]))
            primary_lookup.setdefault(key, rec)

        # Unambiguous secondary lookup: (team, role, last_name, first_initial)
        last_buckets: Dict[Tuple[str, str, str, str], List[Dict[str, object]]] = {}
        for rec in fd_sorted.to_dict("records"):
            lkey = (
                str(rec["fd_team"]),
                str(rec["fd_role"]),
                str(rec["fd_last_name"]),
                str(rec["fd_first_initial"]),
            )
            last_buckets.setdefault(lkey, []).append(rec)
        unique_last_lookup = {k: v[0] for k, v in last_buckets.items() if len(v) == 1}

        in_slate_starters = 0
        matched_starters = 0
        unmatched_names: List[str] = []

        slate_indices = df.index[date_mask]
        for idx in slate_indices:
            team = str(df.at[idx, "_team_u"])
            if team not in fd_teams:
                continue
            df.at[idx, "in_fd_slate"] = True
            df.at[idx, "fd_salary_file"] = csv_path.name

            role = str(df.at[idx, "_role_u"])
            cname = str(df.at[idx, "_cname"])
            started = bool(df.at[idx, "actual_started"])
            if started:
                in_slate_starters += 1

            match = primary_lookup.get((team, role, cname))
            if match is None and cname in aliases:
                match = primary_lookup.get((team, role, aliases[cname]))
            if match is None and cname:
                parts = cname.split()
                if parts:
                    match = unique_last_lookup.get((team, role, parts[-1], cname[:1]))

            if match is not None and int(match["fd_salary"]) > 0:
                df.at[idx, "salary_matched"] = True
                df.at[idx, "fd_player_id"] = str(match["fd_player_id_real"])
                df.at[idx, "salary"] = int(match["fd_salary"])
                df.at[idx, "position"] = str(match["fd_position"])
                df.at[idx, "fd_position"] = str(match["fd_position"])
                df.at[idx, "roster_position"] = str(match["fd_roster_position"])
                df.at[idx, "fd_game"] = str(match["fd_game"])
                df.at[idx, "fd_fppg"] = float(match["fd_fppg"])
                df.at[idx, "injury_indicator"] = str(match["fd_injury_indicator"])
                df.at[idx, "probable_pitcher"] = str(match["fd_probable_pitcher"])
                if started:
                    matched_starters += 1
            elif started:
                unmatched_names.append(f"{df.at[idx, 'full_name']} ({team}/{role[0].upper()})")

        audit_rows.append(
            {
                "date": slate_date,
                "salary_file": csv_path.name,
                "fd_games": n_fd_games,
                "in_slate_starters": in_slate_starters,
                "matched_starters": matched_starters,
                "match_rate": round(matched_starters / in_slate_starters, 4) if in_slate_starters else 0.0,
                "unmatched_count": len(unmatched_names),
                "unmatched_names": "; ".join(unmatched_names),
            }
        )

    df = df.drop(columns=["_team_u", "_role_u", "_cname"])
    audit_df = pd.DataFrame(audit_rows)
    return SalaryJoinResult(joined=df, audit=audit_df, selected_files=selected_files)


def build_and_save_salary_dataset(
    player_games_path: Path | str = DEFAULT_PLAYER_GAMES_PATH,
    salaries_dir: Path | str = DEFAULT_SALARIES_DIR,
    out_path: Path | str = DEFAULT_JOINED_OUT_PATH,
    audit_path: Path | str = DEFAULT_AUDIT_OUT_PATH,
) -> SalaryJoinResult:
    """Join FanDuel salaries onto ``player_games.csv.gz`` and write outputs to disk."""
    pg = pd.read_csv(player_games_path, low_memory=False)
    result = join_backtest_salaries(pg, salaries_dir=salaries_dir)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.joined.to_csv(out, index=False, compression="gzip")

    audit_out = Path(audit_path)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    result.audit.to_csv(audit_out, index=False)
    return result


__all__ = [
    "DEFAULT_AUDIT_OUT_PATH",
    "DEFAULT_JOINED_OUT_PATH",
    "DEFAULT_PLAYER_GAMES_PATH",
    "DEFAULT_SALARIES_DIR",
    "SalaryJoinResult",
    "build_and_save_salary_dataset",
    "discover_canonical_salary_files",
    "join_backtest_salaries",
]
