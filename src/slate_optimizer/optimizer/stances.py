"""Stances (stances_YYYY-MM-DD.csv) and Weather Flags (weather_flags_YYYY-MM-DD.csv) contracts.

Strict CSV contracts (matching the 2026 NFL workflow and docs/2027-upgrade-plan.md):
  - ``stances_YYYY-MM-DD.csv``: ``Name,MinPct,MaxPct,Reason[,Team][,Pos]``
      * ``MaxPct == 0`` -> hard ban enforced at candidate pool generation time.
      * ``MinPct > 0``  -> portfolio exposure floor enforced in selector.
      * ``MaxPct < 1``  -> portfolio exposure cap enforced in selector.
      * Optional ``Team`` and ``Pos`` columns disambiguate same-name players.
  - ``weather_flags_YYYY-MM-DD.csv``: ``Game,Flag,Reason``
      * ``GREEN``        -> normal play (zero wind/temp double-counting).
      * ``YELLOW_DELAY`` -> protect Starting Pitchers (hard-exclude SPs in that game);
                            hitters remain eligible with a QC warning tag.
      * ``RED_PPD``      -> hard-exclude ALL players in that game.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from slate_optimizer.ingestion.aliases import CanonicalMap, apply_aliases, load_alias_map
from slate_optimizer.ingestion.text_utils import (
    VALID_MLB_TEAMS,
    canonicalize_series,
    canonicalize_string,
    normalize_mlb_team,
    normalize_mlb_team_series,
)

VALID_WEATHER_FLAGS = frozenset({"GREEN", "YELLOW_DELAY", "RED_PPD"})
DEFAULT_ALIASES_PATH = Path(__file__).resolve().parents[3] / "config" / "player_aliases.json"


def _resolve_alias_map(alias_map: Optional[CanonicalMap]) -> CanonicalMap:
    if alias_map is not None:
        return alias_map
    if DEFAULT_ALIASES_PATH.exists():
        try:
            return load_alias_map(DEFAULT_ALIASES_PATH)
        except Exception:
            return {}
    return {}


@dataclass(frozen=True)
class StanceRule:
    name: str
    canonical_name: str
    min_pct: float
    max_pct: float
    reason: str = ""
    team: str = ""
    pos: str = ""

    @property
    def is_ban(self) -> bool:
        return self.max_pct <= 1e-9


@dataclass(frozen=True)
class WeatherFlagRule:
    game: str
    teams: Tuple[str, ...]
    flag: str
    reason: str = ""


def _parse_pct(raw: object, default: float) -> float:
    raw_text = str(raw if raw is not None else "").strip()
    has_pct = "%" in raw_text
    text = raw_text.replace("%", "").strip()
    if text == "" or text.lower() in ("nan", "none"):
        return default
    val = float(text)
    if has_pct or val > 1.0:
        val = val / 100.0
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"Percentage out of [0, 1] bounds: {raw!r}")
    return val


def load_stances_csv(
    path: Path | str | None,
    *,
    alias_map: Optional[CanonicalMap] = None,
) -> List[StanceRule]:
    """Load ``stances_YYYY-MM-DD.csv`` with schema ``Name,MinPct,MaxPct,Reason[,Team][,Pos]``."""
    if path is None:
        return []
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Stances CSV not found: {target}")

    aliases = _resolve_alias_map(alias_map)
    rules: List[StanceRule] = []
    with open(target, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
        name_k = norm_fields.get("name") or norm_fields.get("player") or norm_fields.get("player_name")
        min_k = norm_fields.get("minpct") or norm_fields.get("min_pct") or norm_fields.get("min")
        max_k = norm_fields.get("maxpct") or norm_fields.get("max_pct") or norm_fields.get("max")
        reason_k = norm_fields.get("reason") or norm_fields.get("notes")
        team_k = norm_fields.get("team") or norm_fields.get("team_code") or norm_fields.get("tm")
        pos_k = norm_fields.get("pos") or norm_fields.get("position") or norm_fields.get("role")
        if not name_k or (not min_k and not max_k):
            raise ValueError(
                f"Stances CSV {target.name} must contain Name,MinPct,MaxPct,Reason columns "
                f"(found {list(reader.fieldnames)})"
            )
        for row_num, row in enumerate(reader, start=2):
            raw_name = str(row.get(name_k, "") or "").strip()
            if not raw_name or raw_name.startswith("#"):
                continue
            cname = canonicalize_string(raw_name)
            if not cname:
                continue
            cname = aliases.get(cname, cname)
            min_p = _parse_pct(row.get(min_k), 0.0) if min_k else 0.0
            max_p = _parse_pct(row.get(max_k), 1.0) if max_k else 1.0
            if min_p > max_p + 1e-9:
                raise ValueError(
                    f"Stances CSV {target.name} row {row_num} ({raw_name}): MinPct {min_p:.2%} > MaxPct {max_p:.2%}"
                )
            reason = str(row.get(reason_k, "") or "").strip() if reason_k else ""
            team_val = normalize_mlb_team(row.get(team_k, "")) if team_k else ""
            pos_val = str(row.get(pos_k, "") or "").strip().upper() if pos_k else ""
            rules.append(
                StanceRule(
                    name=raw_name,
                    canonical_name=cname,
                    min_pct=min_p,
                    max_pct=max_p,
                    reason=reason,
                    team=team_val,
                    pos=pos_val,
                )
            )
    return rules


def _pos_matches(row_pos: str, row_rpos: str, row_role: str, rule_pos: str) -> bool:
    if not rule_pos:
        return True
    req_tokens = {t.strip().upper() for t in rule_pos.replace("-", "/").split("/") if t.strip()}
    if not req_tokens:
        return True
    role_l = str(row_role or "").strip().lower()
    if req_tokens & {"P", "SP", "RP", "PITCHER"}:
        return role_l == "pitcher"
    if req_tokens & {"BATTER", "HITTER", "H"}:
        return role_l != "pitcher"
    eff = f"{row_pos}/{row_rpos}".upper().replace("-", "/")
    avail = {t.strip() for t in eff.split("/") if t.strip() and t.strip() not in ("NAN", "NONE")}
    return bool(avail & req_tokens)


def apply_stances_to_dataset(
    dataset: pd.DataFrame,
    stances: Sequence[StanceRule],
    *,
    alias_map: Optional[CanonicalMap] = None,
) -> Tuple[pd.DataFrame, Dict[str, StanceRule], List[str]]:
    """Apply stance bans/caps/floors to a player dataset.

    Returns ``(updated_df, matched_by_fd_id, unmatched_names)``.
    Adds/updates columns: ``stance_min_exposure``, ``stance_max_exposure``,
    ``stance_banned``, and ``stance_reason``.
    """
    df = dataset.copy()
    if "stance_min_exposure" not in df.columns:
        df["stance_min_exposure"] = 0.0
    if "stance_max_exposure" not in df.columns:
        df["stance_max_exposure"] = 1.0
    if "stance_banned" not in df.columns:
        df["stance_banned"] = False
    if "stance_reason" not in df.columns:
        df["stance_reason"] = ""

    if not stances:
        return df, {}, []

    aliases = _resolve_alias_map(alias_map)
    cnames = canonicalize_series(df.get("full_name", pd.Series("", index=df.index)))
    if aliases:
        cnames = apply_aliases(cnames, aliases)
    teams_norm = normalize_mlb_team_series(
        df.get("team_code", df.get("team", pd.Series("", index=df.index)))
    )
    roles = df.get("player_type", pd.Series("batter", index=df.index)).fillna("batter").astype(str)
    pos_col = df.get("position", pd.Series("", index=df.index)).fillna("").astype(str)
    rpos_col = df.get("roster_position", pd.Series("", index=df.index)).fillna("").astype(str)

    matched: Dict[str, StanceRule] = {}
    unmatched: List[str] = []

    for rule in stances:
        rule_cname = aliases.get(rule.canonical_name, rule.canonical_name)
        mask = cnames == rule_cname
        if rule.team:
            mask &= teams_norm == normalize_mlb_team(rule.team)
        hits = list(df.index[mask])
        if rule.pos and hits:
            hits = [
                idx
                for idx in hits
                if _pos_matches(
                    str(pos_col.at[idx]),
                    str(rpos_col.at[idx]),
                    str(roles.at[idx]),
                    rule.pos,
                )
            ]
        if len(hits) == 0:
            label = rule.name
            if rule.team or rule.pos:
                extra = "/".join(x for x in (rule.team, rule.pos) if x)
                label = f"{rule.name} ({extra})"
            unmatched.append(label)
            continue
        for idx in hits:
            pid = str(df.at[idx, "fd_player_id"])
            matched[pid] = rule
            df.at[idx, "stance_min_exposure"] = float(rule.min_pct)
            df.at[idx, "stance_max_exposure"] = float(rule.max_pct)
            df.at[idx, "stance_banned"] = bool(rule.is_ban)
            df.at[idx, "stance_reason"] = rule.reason
            if "min_exposure" in df.columns:
                df.at[idx, "min_exposure"] = max(float(df.at[idx, "min_exposure"] or 0.0), float(rule.min_pct))
            if "max_exposure" in df.columns:
                cur_max = pd.to_numeric(df.at[idx, "max_exposure"], errors="coerce")
                cur_val = 1.0 if pd.isna(cur_max) else float(cur_max)
                df.at[idx, "max_exposure"] = min(cur_val, float(rule.max_pct))

    return df, matched, unmatched


def _parse_game_teams(game_text: str) -> Tuple[str, ...]:
    cleaned = re.sub(r"\bVS\.?\b", "@", str(game_text or "").strip().upper())
    tokens = [normalize_mlb_team(t) for t in re.split(r"[@/_\-\s]+", cleaned) if t.strip()]
    tokens = [t for t in tokens if t]
    return tuple(dict.fromkeys(tokens))


def load_weather_flags_csv(path: Path | str | None) -> List[WeatherFlagRule]:
    """Load ``weather_flags_YYYY-MM-DD.csv`` with schema ``Game,Flag,Reason``."""
    if path is None:
        return []
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Weather flags CSV not found: {target}")

    rules: List[WeatherFlagRule] = []
    with open(target, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
        game_k = norm_fields.get("game") or norm_fields.get("matchup") or norm_fields.get("team")
        flag_k = norm_fields.get("flag") or norm_fields.get("status") or norm_fields.get("risk")
        reason_k = norm_fields.get("reason") or norm_fields.get("notes")
        if not game_k or not flag_k:
            raise ValueError(
                f"Weather flags CSV {target.name} must contain Game,Flag,Reason columns "
                f"(found {list(reader.fieldnames)})"
            )
        for row_num, row in enumerate(reader, start=2):
            raw_game = str(row.get(game_k, "") or "").strip()
            if not raw_game or raw_game.startswith("#"):
                continue
            flag = str(row.get(flag_k, "") or "").strip().upper().replace(" ", "_")
            if flag in ("YELLOW", "DELAY"):
                flag = "YELLOW_DELAY"
            elif flag in ("RED", "PPD", "POSTPONED"):
                flag = "RED_PPD"
            if flag not in VALID_WEATHER_FLAGS:
                raise ValueError(
                    f"Weather flags CSV {target.name} row {row_num}: invalid flag {flag!r} "
                    f"(expected one of {sorted(VALID_WEATHER_FLAGS)})"
                )
            teams = _parse_game_teams(raw_game)
            if not teams:
                continue
            reason = str(row.get(reason_k, "") or "").strip() if reason_k else ""
            rules.append(WeatherFlagRule(game=raw_game, teams=teams, flag=flag, reason=reason))
    return rules


def apply_weather_flags_to_dataset(
    dataset: pd.DataFrame,
    flags: Sequence[WeatherFlagRule],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply GREEN / YELLOW_DELAY / RED_PPD weather flags to a player dataset.

    Rules:
      - ``RED_PPD``      -> hard-exclude ALL players in that game (``weather_excluded=True``).
      - ``YELLOW_DELAY`` -> hard-exclude Starting Pitchers in that game (protect SP IP/QS),
                            hitters stay eligible tagged ``weather_flag="YELLOW_DELAY"``.
      - ``GREEN``        -> no action.

    Raises ``ValueError`` on unknown/unrecognized team codes or partial matchup mismatches
    (never silently falls back to excluding only 1 of 2 teams).
    """
    df = dataset.copy()
    if "weather_flag" not in df.columns:
        df["weather_flag"] = "GREEN"
    if "weather_excluded" not in df.columns:
        df["weather_excluded"] = False
    if "weather_reason" not in df.columns:
        df["weather_reason"] = ""

    summary = {"red_ppd_excluded": 0, "yellow_delay_sp_excluded": 0, "yellow_delay_hitters": 0}
    if not flags:
        return df, summary

    teams = normalize_mlb_team_series(
        df.get("team_code", df.get("team", pd.Series("", index=df.index)))
    )
    opps = normalize_mlb_team_series(
        df.get("opponent_code", df.get("opponent", pd.Series("", index=df.index)))
    )
    roles = df.get("player_type", pd.Series("batter", index=df.index)).fillna("batter").astype(str).str.lower().str.strip()
    slate_teams = {t for t in teams if t} | {o for o in opps if o}

    for rule in flags:
        norm_rule_teams = tuple(dict.fromkeys(normalize_mlb_team(t) for t in rule.teams if normalize_mlb_team(t)))
        tset = set(norm_rule_teams)
        if not tset:
            raise ValueError(f"Weather flag rule {rule.game!r} has no valid team codes.")

        unknown = sorted(t for t in tset if t not in slate_teams and t not in VALID_MLB_TEAMS)
        if unknown:
            raise ValueError(
                f"Weather flag {rule.game!r} contains unrecognized/unmatched team code(s): {unknown}"
            )

        if len(tset) >= 2:
            in_game = teams.isin(tset) & opps.isin(tset)
            if not in_game.any():
                # Partial slate match (one or more teams on slate, but not playing each other) is a hard error
                if (teams.isin(tset) | opps.isin(tset)).any():
                    raise ValueError(
                        f"Weather flag {rule.game!r} ({sorted(tset)}) did not match a full slate matchup "
                        f"(unmatched team/opponent pair; refusing partial-game exclusion)."
                    )
                continue
        else:
            in_game = teams.isin(tset) | opps.isin(tset)
            if not in_game.any():
                continue

        df.loc[in_game, "weather_flag"] = rule.flag
        if rule.reason:
            df.loc[in_game, "weather_reason"] = rule.reason

        if rule.flag == "RED_PPD":
            df.loc[in_game, "weather_excluded"] = True
            summary["red_ppd_excluded"] += int(in_game.sum())
        elif rule.flag == "YELLOW_DELAY":
            sp_mask = in_game & (roles == "pitcher")
            bat_mask = in_game & (roles != "pitcher")
            df.loc[sp_mask, "weather_excluded"] = True
            summary["yellow_delay_sp_excluded"] += int(sp_mask.sum())
            summary["yellow_delay_hitters"] += int(bat_mask.sum())

    return df, summary


__all__ = [
    "DEFAULT_ALIASES_PATH",
    "StanceRule",
    "VALID_WEATHER_FLAGS",
    "WeatherFlagRule",
    "apply_stances_to_dataset",
    "apply_weather_flags_to_dataset",
    "load_stances_csv",
    "load_weather_flags_csv",
]
