"""Fetch today's MLB starting lineups from the MLB Stats API.

The MLB Stats API is public and requires no API key.

Usage:
    from slate_optimizer.ingestion.mlb_lineups_api import fetch_batting_orders
    orders_df = fetch_batting_orders()  # returns DataFrame with team, order_position, player_name
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from slate_optimizer.ingestion.text_utils import canonicalize_series, canonicalize_string

_MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
_MLB_GAME_URL = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"

# MLB API full team names → standard FanDuel codes
_MLB_NAME_MAP: Dict[str, str] = {
    "Arizona Diamondbacks": "ARI",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Oakland Athletics": "ATH",
    "Athletics": "ATH",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD",
    "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
}

# Also handle abbreviations that may come from other API endpoints
_MLB_ABBREV_MAP: Dict[str, str] = {
    "AZ": "ARI", "ARI": "ARI",
    "ATL": "ATL", "BAL": "BAL", "BOS": "BOS",
    "CHC": "CHC", "CWS": "CWS", "CHA": "CWS", "CHW": "CWS",
    "CIN": "CIN", "CLE": "CLE", "COL": "COL",
    "DET": "DET", "HOU": "HOU",
    "KC": "KC", "KCA": "KC", "KCR": "KC",
    "LAA": "LAA", "ANA": "LAA",
    "LAD": "LAD", "LA": "LAD",
    "MIA": "MIA", "MIL": "MIL", "MIN": "MIN",
    "NYM": "NYM", "NYY": "NYY", "OAK": "ATH", "ATH": "ATH",
    "PHI": "PHI", "PIT": "PIT",
    "SD": "SD", "SDP": "SD",
    "SF": "SF", "SFG": "SF",
    "SEA": "SEA", "STL": "STL",
    "TB": "TB", "TBR": "TB",
    "TEX": "TEX", "TOR": "TOR",
    "WSH": "WSH", "WAS": "WSH", "WSN": "WSH",
}


def _normalize_team(name_or_abbrev: str) -> str:
    """Resolve a full team name or abbreviation to standard FanDuel code."""
    # Try full name first
    code = _MLB_NAME_MAP.get(name_or_abbrev)
    if code:
        return code
    # Then abbreviation
    return _MLB_ABBREV_MAP.get(name_or_abbrev.upper(), name_or_abbrev.upper())


def _api_get(url: str, timeout: int = 15) -> dict:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def fetch_batting_orders(
    game_date: Optional[date] = None,
    save_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch today's starting lineups from the MLB Stats API.

    Parameters
    ----------
    game_date : date, optional
        Which day to fetch. Defaults to today (Eastern time).
    save_csv : Path, optional
        If provided, saves the result as a CSV for debugging/caching.

    Returns
    -------
    pd.DataFrame
        Columns: team, order_position, player_name
        - order_position 0 = starting pitcher
        - order_position 1-9 = batting order
        Compatible with BattingOrderLoader.load() output format.
    """
    if game_date is None:
        game_date = datetime.now(ZoneInfo("US/Eastern")).date()

    date_str = game_date.strftime("%Y-%m-%d")
    schedule_url = f"{_MLB_SCHEDULE_URL}?sportId=1&date={date_str}&hydrate=probablePitcher,lineups"
    schedule_data = _api_get(schedule_url)

    rows: List[Dict] = []
    games_with_lineups = 0
    games_without_lineups = 0

    for game_date_entry in schedule_data.get("dates", []):
        for game in game_date_entry.get("games", []):
            game_pk = game.get("gamePk")
            status = game.get("status", {}).get("abstractGameState", "")

            teams_data = game.get("teams", {})
            away_info = teams_data.get("away", {})
            home_info = teams_data.get("home", {})

            away_team_name = away_info.get("team", {}).get("name", "")
            home_team_name = home_info.get("team", {}).get("name", "")
            away_code = _normalize_team(away_team_name)
            home_code = _normalize_team(home_team_name)

            # Try to get probable pitchers from schedule data
            away_pitcher = away_info.get("probablePitcher", {})
            home_pitcher = home_info.get("probablePitcher", {})

            if away_pitcher.get("fullName"):
                rows.append({
                    "team": away_code,
                    "order_position": 0,
                    "player_name": away_pitcher["fullName"],
                })
            if home_pitcher.get("fullName"):
                rows.append({
                    "team": home_code,
                    "order_position": 0,
                    "player_name": home_pitcher["fullName"],
                })

            # Try to get lineups from the schedule hydration first
            lineups = game.get("lineups", {})
            away_lineup = lineups.get("awayPlayers", [])
            home_lineup = lineups.get("homePlayers", [])

            if away_lineup or home_lineup:
                games_with_lineups += 1
                for order_pos, player in enumerate(away_lineup, start=1):
                    name = player.get("fullName", "")
                    if name:
                        rows.append({
                            "team": away_code,
                            "order_position": order_pos,
                            "player_name": name,
                        })
                for order_pos, player in enumerate(home_lineup, start=1):
                    name = player.get("fullName", "")
                    if name:
                        rows.append({
                            "team": home_code,
                            "order_position": order_pos,
                            "player_name": name,
                        })
            else:
                games_without_lineups += 1
                # If lineups aren't in schedule, try the live feed
                if game_pk and status in ("Live", "Preview"):
                    try:
                        _fetch_lineups_from_live_feed(game_pk, away_code, home_code, rows)
                        games_with_lineups += 1
                        games_without_lineups -= 1
                    except Exception:
                        pass  # lineups just not posted yet

    if not rows:
        raise ValueError(
            f"No lineup data found for {date_str}. "
            f"Lineups may not be posted yet (they typically come out 2-4 hours before first pitch)."
        )

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["team", "order_position", "player_name"], keep="first")

    if save_csv:
        df.to_csv(save_csv, index=False)

    return df


def _fetch_lineups_from_live_feed(
    game_pk: int,
    away_code: str,
    home_code: str,
    rows: List[Dict],
) -> None:
    """Fallback: pull lineups from the game's live feed."""
    url = _MLB_GAME_URL.format(game_pk=game_pk)
    data = _api_get(url)

    boxscore = data.get("liveData", {}).get("boxscore", {})

    for side, team_code in [("away", away_code), ("home", home_code)]:
        team_box = boxscore.get("teams", {}).get(side, {})
        batting_order = team_box.get("battingOrder", [])
        players = team_box.get("players", {})

        for order_pos, player_id in enumerate(batting_order, start=1):
            player_key = f"ID{player_id}"
            player_data = players.get(player_key, {})
            name = player_data.get("person", {}).get("fullName", "")
            if name:
                rows.append({
                    "team": team_code,
                    "order_position": order_pos,
                    "player_name": name,
                })


def lineup_fetch_status(game_date: Optional[date] = None) -> Dict[str, int]:
    """Quick check: how many games have lineups posted today."""
    if game_date is None:
        game_date = datetime.now(ZoneInfo("US/Eastern")).date()

    date_str = game_date.strftime("%Y-%m-%d")
    url = f"{_MLB_SCHEDULE_URL}?sportId=1&date={date_str}&hydrate=probablePitcher,lineups"
    data = _api_get(url)

    total = 0
    with_lineups = 0
    with_pitchers = 0

    for date_entry in data.get("dates", []):
        for game in date_entry.get("games", []):
            total += 1
            teams = game.get("teams", {})
            if teams.get("away", {}).get("probablePitcher") or teams.get("home", {}).get("probablePitcher"):
                with_pitchers += 1
            lineups = game.get("lineups", {})
            if lineups.get("awayPlayers") or lineups.get("homePlayers"):
                with_lineups += 1

    return {
        "total_games": total,
        "games_with_lineups": with_lineups,
        "games_with_pitchers": with_pitchers,
    }


@dataclass(frozen=True)
class MLBLineupPlayer:
    order_position: int  # 0 = probable starting pitcher, 1..9 = batting order
    mlb_id: Optional[int]
    full_name: str
    canonical_name: str


@dataclass
class MLBGameLineupState:
    """Doubleheader-safe per-game MLB Stats API lineup & game-status snapshot."""

    game_pk: int
    game_date_utc: str
    start_minutes_et: int
    away_team: str
    home_team: str
    abstract_state: str
    detailed_state: str
    weather_flag: str  # "GREEN" | "YELLOW_DELAY" | "RED_PPD"
    is_doubleheader: bool = False
    game_number: int = 1
    away_status: str = "NOT_YET_POSTED"  # "POSTED" | "NOT_YET_POSTED"
    home_status: str = "NOT_YET_POSTED"
    away_pitcher: Optional[MLBLineupPlayer] = None
    home_pitcher: Optional[MLBLineupPlayer] = None
    away_lineup: List[MLBLineupPlayer] = field(default_factory=list)
    home_lineup: List[MLBLineupPlayer] = field(default_factory=list)


def classify_mlb_game_weather_status(detailed_state: str, reason: str = "") -> str:
    """Map MLB Stats API game status/reason into GREEN / YELLOW_DELAY / RED_PPD."""
    txt = f"{detailed_state or ''} {reason or ''}".strip().lower()
    if any(tok in txt for tok in ("postponed", "cancelled", "canceled", "suspended")):
        return "RED_PPD"
    if any(tok in txt for tok in ("delay", "delayed", "rain", "inclement")):
        return "YELLOW_DELAY"
    return "GREEN"


def _parse_utc_timestamp(iso_str: str) -> Optional[datetime]:
    if not iso_str:
        return None
    try:
        cleaned = str(iso_str).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _utc_to_et_minutes(dt_utc: Optional[datetime]) -> int:
    if dt_utc is None:
        return 0
    dt_et = dt_utc.astimezone(ZoneInfo("America/New_York"))
    return int(dt_et.hour * 60 + dt_et.minute)


def parse_mlb_schedule_payload(
    schedule_data: Mapping[str, Any],
    *,
    slate_lock_utc: Optional[datetime] = None,
    allowed_game_pks: Optional[Iterable[int]] = None,
    live_feed_fetcher: Optional[Callable[[int], Mapping[str, Any]]] = None,
) -> List[MLBGameLineupState]:
    """Parse MLB Stats API schedule payload into doubleheader-safe ``MLBGameLineupState`` list.

    Strictly filters games to ``allowed_game_pks`` (if provided) and/or games starting at or
    after ``slate_lock_utc`` (5-minute grace window) so an afternoon Game 1 of a doubleheader
    can NEVER collide with a night Game 2 main-slate game.
    """
    allowed_pk_set = {int(pk) for pk in allowed_game_pks} if allowed_game_pks is not None else None
    lock_dt: Optional[datetime] = None
    if slate_lock_utc is not None:
        lock_dt = (
            slate_lock_utc.replace(tzinfo=timezone.utc)
            if slate_lock_utc.tzinfo is None
            else slate_lock_utc.astimezone(timezone.utc)
        )

    states: List[MLBGameLineupState] = []
    for date_entry in schedule_data.get("dates", []):
        for game in date_entry.get("games", []):
            game_pk_raw = game.get("gamePk")
            if game_pk_raw is None:
                continue
            game_pk = int(game_pk_raw)
            if allowed_pk_set is not None and game_pk not in allowed_pk_set:
                continue

            game_date_iso = str(game.get("gameDate", "") or "")
            dt_utc = _parse_utc_timestamp(game_date_iso)
            if lock_dt is not None and dt_utc is not None:
                if dt_utc < (lock_dt - timedelta(minutes=5)):
                    continue

            status_obj = game.get("status", {}) or {}
            abstract_state = str(status_obj.get("abstractGameState", "") or "")
            detailed_state = str(status_obj.get("detailedState", "") or "")
            reason = str(status_obj.get("reason", "") or "")
            weather_flag = classify_mlb_game_weather_status(detailed_state, reason)

            teams_data = game.get("teams", {}) or {}
            away_info = teams_data.get("away", {}) or {}
            home_info = teams_data.get("home", {}) or {}
            away_code = _normalize_team(str(away_info.get("team", {}).get("name", "") or ""))
            home_code = _normalize_team(str(home_info.get("team", {}).get("name", "") or ""))

            def _mk_player(order_pos: int, obj: Mapping[str, Any]) -> Optional[MLBLineupPlayer]:
                name = str(obj.get("fullName", "") or "").strip()
                if not name:
                    return None
                pid_raw = obj.get("id")
                mlb_id = int(pid_raw) if pid_raw is not None and str(pid_raw).isdigit() else None
                return MLBLineupPlayer(
                    order_position=order_pos,
                    mlb_id=mlb_id,
                    full_name=name,
                    canonical_name=canonicalize_string(name),
                )

            away_p = _mk_player(0, away_info.get("probablePitcher", {}) or {})
            home_p = _mk_player(0, home_info.get("probablePitcher", {}) or {})

            lineups = game.get("lineups", {}) or {}
            away_lu = [
                pl
                for pos, p_obj in enumerate(lineups.get("awayPlayers", []) or [], start=1)
                if (pl := _mk_player(pos, p_obj)) is not None
            ]
            home_lu = [
                pl
                for pos, p_obj in enumerate(lineups.get("homePlayers", []) or [], start=1)
                if (pl := _mk_player(pos, p_obj)) is not None
            ]

            if (not away_lu or not home_lu) and live_feed_fetcher is not None and abstract_state in ("Live", "Preview"):
                try:
                    live = live_feed_fetcher(game_pk)
                    box = live.get("liveData", {}).get("boxscore", {}).get("teams", {})
                    for side, target_list in (("away", away_lu), ("home", home_lu)):
                        if target_list:
                            continue
                        tbox = box.get(side, {}) or {}
                        players_map = tbox.get("players", {}) or {}
                        for pos, pid in enumerate(tbox.get("battingOrder", []) or [], start=1):
                            person = players_map.get(f"ID{pid}", {}).get("person", {}) or {}
                            pl = _mk_player(pos, {"id": pid, "fullName": person.get("fullName", "")})
                            if pl is not None:
                                target_list.append(pl)
                except Exception:
                    pass

            is_dh = str(game.get("doubleHeader", "N") or "N").upper() in ("Y", "S")
            game_num = int(game.get("gameNumber", 1) or 1)

            states.append(
                MLBGameLineupState(
                    game_pk=game_pk,
                    game_date_utc=game_date_iso,
                    start_minutes_et=_utc_to_et_minutes(dt_utc),
                    away_team=away_code,
                    home_team=home_code,
                    abstract_state=abstract_state,
                    detailed_state=detailed_state,
                    weather_flag=weather_flag,
                    is_doubleheader=is_dh,
                    game_number=game_num,
                    away_status="POSTED" if len(away_lu) >= 7 else "NOT_YET_POSTED",
                    home_status="POSTED" if len(home_lu) >= 7 else "NOT_YET_POSTED",
                    away_pitcher=away_p,
                    home_pitcher=home_p,
                    away_lineup=away_lu,
                    home_lineup=home_lu,
                )
            )
    return states


def fetch_mlb_slate_lineup_states(
    game_date: Optional[date] = None,
    *,
    slate_lock_utc: Optional[datetime] = None,
    allowed_game_pks: Optional[Iterable[int]] = None,
) -> List[MLBGameLineupState]:
    """Fetch doubleheader-safe per-game MLB Stats API lineup states and weather/PPD flags."""
    if game_date is None:
        game_date = datetime.now(ZoneInfo("US/Eastern")).date()
    date_str = game_date.strftime("%Y-%m-%d")
    url = f"{_MLB_SCHEDULE_URL}?sportId=1&date={date_str}&hydrate=probablePitcher,lineups"
    data = _api_get(url)
    return parse_mlb_schedule_payload(
        data,
        slate_lock_utc=slate_lock_utc,
        allowed_game_pks=allowed_game_pks,
        live_feed_fetcher=lambda pk: _api_get(_MLB_GAME_URL.format(game_pk=pk)),
    )


def apply_three_state_starter_gate(
    players_df: pd.DataFrame,
    game_states: Sequence[MLBGameLineupState],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply the doubleheader-safe 3-state confirmed-lineup starter gate keyed by ``(team, gamePk)``.

    States per ``(team, gamePk)``:
      - ``POSTED``: confirmed starters get ``is_confirmed_lineup=True``, ``starter_tag="CONFIRMED"``,
        and exact ``batting_order_position``; non-starting bench bats on that ``POSTED`` team get
        ``is_confirmed_lineup=False`` and ``starter_tag="BENCH_EXCLUDED"`` (hard-excluded in
        pool_builder and portfolio_qc_mlb).
      - ``NOT_YET_POSTED``: projected starters remain eligible tagged ``starter_tag="UNCONFIRMED_LATE"``.
      - Game weather status from MLB Stats API (``GREEN``/``YELLOW_DELAY``/``RED_PPD``) is also
        merged cleanly (escalating only: ``RED_PPD`` > ``YELLOW_DELAY`` > ``GREEN``).
    """
    df = players_df.copy()
    if "lineup_status" not in df.columns:
        df["lineup_status"] = "NOT_YET_POSTED"
    if "is_confirmed_lineup" not in df.columns:
        df["is_confirmed_lineup"] = False
    if "starter_tag" not in df.columns:
        df["starter_tag"] = "UNCONFIRMED_LATE"
    if "weather_flag" not in df.columns:
        df["weather_flag"] = "GREEN"
    if "weather_excluded" not in df.columns:
        df["weather_excluded"] = False
    if "game_start_utc" not in df.columns:
        df["game_start_utc"] = ""
    if "game_start_minutes" not in df.columns:
        df["game_start_minutes"] = pd.NA
    if "batting_order_position" not in df.columns:
        df["batting_order_position"] = pd.NA

    summary = {
        "posted_teams": 0,
        "not_yet_posted_teams": 0,
        "confirmed_starters": 0,
        "bench_excluded": 0,
        "unconfirmed_late": 0,
        "red_ppd_players": 0,
        "yellow_delay_sp_excluded": 0,
    }
    if df.empty or not game_states:
        return df, summary

    # Index states strictly by (team, game_pk) AND fallback list by team (sorted by start_minutes_et)
    by_team_pk: Dict[Tuple[str, int], Tuple[MLBGameLineupState, str]] = {}
    by_team_list: Dict[str, List[Tuple[MLBGameLineupState, str]]] = {}
    for gs in game_states:
        for side, tm in (("away", gs.away_team), ("home", gs.home_team)):
            if not tm:
                continue
            by_team_pk[(tm, gs.game_pk)] = (gs, side)
            by_team_list.setdefault(tm, []).append((gs, side))
            if (gs.away_status if side == "away" else gs.home_status) == "POSTED":
                summary["posted_teams"] += 1
            else:
                summary["not_yet_posted_teams"] += 1

    # Normalize team codes on df (map OAK -> ATH consistently if states use ATH)
    team_norm = df.get("team_code", pd.Series("", index=df.index)).fillna("").astype(str).str.upper().str.strip().map(_normalize_team)
    roles = df.get("player_type", pd.Series("batter", index=df.index)).fillna("batter").astype(str).str.lower().str.strip()
    cnames = canonicalize_series(df.get("full_name", pd.Series("", index=df.index)))
    has_gpk = "game_pk" in df.columns
    has_mlb_id = "mlb_id" in df.columns
    has_start_min = "game_start_minutes" in df.columns

    flag_rank = {"GREEN": 0, "YELLOW_DELAY": 1, "RED_PPD": 2}

    def _resolve_game_for_row(idx) -> Optional[Tuple[MLBGameLineupState, str]]:
        tm = str(team_norm.at[idx])
        if has_gpk:
            raw_pk = df.at[idx, "game_pk"]
            if pd.notna(raw_pk):
                try:
                    pk_int = int(float(raw_pk))
                    if (tm, pk_int) in by_team_pk:
                        return by_team_pk[(tm, pk_int)]
                    # Strict doubleheader guard: if row carries an explicit game_pk not in game_states,
                    # NEVER fall back to a different game_pk (e.g. Game 1 vs Game 2)!
                    return None
                except (TypeError, ValueError):
                    pass
        candidates = by_team_list.get(tm, [])
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Doubleheader without game_pk on row: disambiguate strictly by closest start_minutes_et
        if has_start_min and pd.notna(df.at[idx, "game_start_minutes"]):
            try:
                row_min = float(df.at[idx, "game_start_minutes"])
                return min(candidates, key=lambda pair: abs(pair[0].start_minutes_et - row_min))
            except (TypeError, ValueError):
                pass
        # If doubleheader has multiple games and row has neither game_pk nor start time,
        # pick the LATEST game (main slate night game) rather than leaking Game 1 afternoon lineup.
        return max(candidates, key=lambda pair: (pair[0].start_minutes_et, pair[0].game_number))

    for idx in df.index:
        resolved = _resolve_game_for_row(idx)
        if resolved is None:
            continue
        gs, side = resolved
        role = str(roles.at[idx])
        cname = str(cnames.at[idx])
        mlb_id_val: Optional[int] = None
        if has_mlb_id and pd.notna(df.at[idx, "mlb_id"]):
            try:
                mlb_id_val = int(float(df.at[idx, "mlb_id"]))
            except (TypeError, ValueError):
                mlb_id_val = None

        # Stamp authoritative game_pk & start time
        df.at[idx, "game_pk"] = gs.game_pk
        if gs.game_date_utc:
            df.at[idx, "game_start_utc"] = gs.game_date_utc
        if gs.start_minutes_et > 0:
            df.at[idx, "game_start_minutes"] = gs.start_minutes_et

        # Escalate weather flag from live MLB game status if stricter
        cur_flag = str(df.at[idx, "weather_flag"] or "GREEN").upper()
        if flag_rank.get(gs.weather_flag, 0) > flag_rank.get(cur_flag, 0):
            df.at[idx, "weather_flag"] = gs.weather_flag
        eff_flag = str(df.at[idx, "weather_flag"] or "GREEN").upper()
        if eff_flag == "RED_PPD":
            df.at[idx, "weather_excluded"] = True
            summary["red_ppd_players"] += 1
        elif eff_flag == "YELLOW_DELAY" and role == "pitcher":
            df.at[idx, "weather_excluded"] = True
            summary["yellow_delay_sp_excluded"] += 1

        team_status = gs.away_status if side == "away" else gs.home_status
        team_lu = gs.away_lineup if side == "away" else gs.home_lineup
        team_sp = gs.away_pitcher if side == "away" else gs.home_pitcher
        df.at[idx, "lineup_status"] = team_status

        if role == "pitcher":
            is_match = False
            if team_sp is not None:
                if mlb_id_val is not None and team_sp.mlb_id is not None and mlb_id_val == team_sp.mlb_id:
                    is_match = True
                elif cname and cname == team_sp.canonical_name:
                    is_match = True
            if is_match:
                df.at[idx, "is_confirmed_lineup"] = True
                df.at[idx, "starter_tag"] = "CONFIRMED_SP"
                summary["confirmed_starters"] += 1
            elif team_sp is not None:
                # Another pitcher was named probable starter for this gamePk
                df.at[idx, "is_confirmed_lineup"] = False
                df.at[idx, "starter_tag"] = "NON_PROBABLE_SP"
            else:
                df.at[idx, "starter_tag"] = "UNCONFIRMED_LATE"
            continue

        if team_status == "POSTED":
            matched_pos: Optional[int] = None
            for pl in team_lu:
                if mlb_id_val is not None and pl.mlb_id is not None and mlb_id_val == pl.mlb_id:
                    matched_pos = pl.order_position
                    break
                if cname and cname == pl.canonical_name:
                    matched_pos = pl.order_position
                    break
            if matched_pos is not None:
                df.at[idx, "is_confirmed_lineup"] = True
                df.at[idx, "batting_order_position"] = matched_pos
                df.at[idx, "starter_tag"] = "CONFIRMED"
                summary["confirmed_starters"] += 1
            else:
                df.at[idx, "is_confirmed_lineup"] = False
                df.at[idx, "starter_tag"] = "BENCH_EXCLUDED"
                summary["bench_excluded"] += 1
        else:
            df.at[idx, "is_confirmed_lineup"] = False
            df.at[idx, "starter_tag"] = "UNCONFIRMED_LATE"
            summary["unconfirmed_late"] += 1

    return df, summary


__all__ = [
    "MLBGameLineupState",
    "MLBLineupPlayer",
    "apply_three_state_starter_gate",
    "classify_mlb_game_weather_status",
    "fetch_batting_orders",
    "fetch_mlb_slate_lineup_states",
    "lineup_fetch_status",
    "parse_mlb_schedule_payload",
]
