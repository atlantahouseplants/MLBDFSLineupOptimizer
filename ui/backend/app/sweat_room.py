"""Mode 2 Live MLB Sweat Room — strict gamePk-filtered scoreboard, replay scrubber, and $ leverage radar."""
from __future__ import annotations

import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Set

import httpx
import numpy as np
import pandas as pd

from .config import REPO_ROOT
from .data_loader import SlateBundle, _SLOT_COLS, _safe_float, _safe_int, _safe_str, _strip_pid

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from slate_optimizer.analysis.outcomes import fanduel_hitter_points, fanduel_pitcher_points
from slate_optimizer.ingestion.text_utils import canonicalize_string, normalize_mlb_team

MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"


def extract_slate_game_pks(bundle: SlateBundle) -> Set[int]:
    """Return the exact set of MLB Stats API `gamePk` values belonging to this slate."""
    pks: Set[int] = set()
    if not bundle.players_df.empty and "game_pk" in bundle.players_df.columns:
        for val in bundle.players_df["game_pk"].dropna().tolist():
            iv = _safe_int(val, 0)
            if iv > 0:
                pks.add(iv)
    return pks


def extract_slate_matchups(bundle: SlateBundle) -> Set[frozenset[str]]:
    """Return normalized unordered ``{away, home}`` matchup pairs for fallback matching."""
    pairs: Set[frozenset[str]] = set()
    if bundle.players_df.empty:
        return pairs
    for _, r in bundle.players_df.iterrows():
        tm = normalize_mlb_team(_safe_str(r.get("team_code")) or _safe_str(r.get("team")))
        opp = normalize_mlb_team(_safe_str(r.get("opponent_code")) or _safe_str(r.get("opponent")))
        if tm and opp and tm != opp:
            pairs.add(frozenset((tm, opp)))
    return pairs


def filter_schedule_to_slate_game_pks(
    schedule_payload: Mapping[str, Any],
    allowed_game_pks: Set[int],
    *,
    allowed_matchups: Optional[Set[frozenset[str]]] = None,
) -> List[Dict[str, Any]]:
    """Filter raw MLB Stats API schedule strictly to slate games.

    Uses ``allowed_game_pks`` whenever present; falls back to normalized
    ``(away_team, home_team)`` matchup pairs ONLY when ``allowed_game_pks`` is empty
    so BPP/dry-run slates never return 0 games while still never leaking off-slate games.
    """
    out: List[Dict[str, Any]] = []
    if not allowed_game_pks and not allowed_matchups:
        return out
    for date_entry in schedule_payload.get("dates") or []:
        for game in date_entry.get("games") or []:
            gpk = _safe_int(game.get("gamePk"), 0)
            if allowed_game_pks:
                if gpk in allowed_game_pks:
                    out.append(dict(game))
            elif allowed_matchups:
                teams_obj = game.get("teams") or {}
                away_t = teams_obj.get("away", {}).get("team") or {}
                home_t = teams_obj.get("home", {}).get("team") or {}
                away_code = normalize_mlb_team(away_t.get("abbreviation") or away_t.get("name") or "")
                home_code = normalize_mlb_team(home_t.get("abbreviation") or home_t.get("name") or "")
                if away_code and home_code and frozenset((away_code, home_code)) in allowed_matchups:
                    out.append(dict(game))
    return out


def _fetch_live_mlb_schedule(slate_date: str) -> Dict[str, Any]:
    url = f"{MLB_SCHEDULE_URL}?sportId=1&date={slate_date}&hydrate=linescore,boxscore,team"
    resp = httpx.get(url, timeout=8.0, headers={"User-Agent": "mlb-dfs-command-center"})
    resp.raise_for_status()
    return dict(resp.json())


def _parse_live_games_and_stats(
    filtered_games: List[Dict[str, Any]],
) -> tuple[List[Dict[str, object]], Dict[int, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Extract per-game scoreboard cards and per-player live FD points + remaining outs/PAs."""
    games_out: List[Dict[str, object]] = []
    by_mlb_id: Dict[int, Dict[str, float]] = {}
    by_canon_name: Dict[str, Dict[str, float]] = {}

    for g in filtered_games:
        gpk = _safe_int(g.get("gamePk"), 0)
        status_obj = g.get("status") or {}
        abstract = _safe_str(status_obj.get("abstractGameState"), "Preview")
        detailed = _safe_str(status_obj.get("detailedState"), abstract)
        ls = g.get("linescore") or {}
        inning = _safe_int(ls.get("currentInning"), 0)
        inning_half = _safe_str(ls.get("inningHalf"))
        outs_now = _safe_int(ls.get("outs"), 0)
        teams_obj = g.get("teams") or {}
        away_obj = teams_obj.get("away") or {}
        home_obj = teams_obj.get("home") or {}
        away_abbr = normalize_mlb_team(
            (away_obj.get("team") or {}).get("abbreviation")
            or (away_obj.get("team") or {}).get("name")
            or "AWY"
        )
        home_abbr = normalize_mlb_team(
            (home_obj.get("team") or {}).get("abbreviation")
            or (home_obj.get("team") or {}).get("name")
            or "HME"
        )
        away_runs = _safe_int(away_obj.get("score"), 0)
        home_runs = _safe_int(home_obj.get("score"), 0)

        if abstract.lower() == "final":
            frac_done = 1.0
        elif abstract.lower() == "live" and inning > 0:
            half_adj = 0.5 if inning_half.lower().startswith("bot") else 0.0
            frac_done = min(0.98, max(0.05, (inning - 1 + half_adj + outs_now / 6.0) / 9.0))
        else:
            frac_done = 0.0

        games_out.append(
            {
                "game_pk": gpk,
                "away_team": away_abbr,
                "home_team": home_abbr,
                "away_runs": away_runs,
                "home_runs": home_runs,
                "status": detailed,
                "state": abstract,
                "inning": inning,
                "inning_half": inning_half,
                "pct_complete": round(frac_done * 100.0, 1),
                "is_locked": abstract.lower() in ("live", "final"),
                "game_date_utc": _safe_str(g.get("gameDate")),
            }
        )

        # Parse live boxscore if available
        box = g.get("boxscore") or {}
        box_teams = box.get("teams") or {}
        for side in ("away", "home"):
            players_map = (box_teams.get(side) or {}).get("players") or {}
            for p_obj in players_map.values():
                person = p_obj.get("person") or {}
                mlb_id = _safe_int(person.get("id"), 0)
                full_name = _safe_str(person.get("fullName"))
                stats = p_obj.get("stats") or {}
                bat = stats.get("batting") or {}
                pit = stats.get("pitching") or {}

                bat_pts = fanduel_hitter_points(bat) if bat else 0.0
                pit_pts = fanduel_pitcher_points(pit) if pit else 0.0
                outs_pitched = _safe_int(pit.get("outs"), 0) if pit else 0
                pa_done = _safe_int(bat.get("plateAppearances"), 0) if bat else 0

                est_pa_rem = max(0.0, (1.0 - frac_done) * 4.2) if abstract.lower() != "final" else 0.0
                est_outs_rem = max(0.0, (1.0 - frac_done) * max(0.0, 18.0 - outs_pitched)) if abstract.lower() != "final" else 0.0

                entry = {
                    "batter_pts": float(bat_pts),
                    "pitcher_pts": float(pit_pts),
                    "pa_rem": round(est_pa_rem, 2),
                    "outs_rem": round(est_outs_rem, 1),
                    "pa_done": float(pa_done),
                    "outs_pitched": float(outs_pitched),
                    "is_live": 1.0 if abstract.lower() == "live" else 0.0,
                    "is_final": 1.0 if abstract.lower() == "final" else 0.0,
                }
                if mlb_id > 0:
                    by_mlb_id[mlb_id] = entry
                if full_name:
                    by_canon_name[canonicalize_string(full_name)] = entry

    return games_out, by_mlb_id, by_canon_name


def _load_replay_actuals(slate_date: str, bundle: SlateBundle) -> Dict[str, float]:
    """Load real historical actual FD points (from backtest or cached actuals) for replay scrubber."""
    out: Dict[str, float] = {}
    bt_path = REPO_ROOT / "data" / "backtest" / "player_games_with_salaries.csv.gz"
    if bt_path.exists():
        try:
            bt = pd.read_csv(bt_path, usecols=["date", "fd_player_id", "actual_fd_points"])
            sub = bt[bt["date"].astype(str) == slate_date]
            if not sub.empty:
                for _, r in sub.iterrows():
                    pid = _safe_str(r.get("fd_player_id"))
                    if pid:
                        out[pid] = _safe_float(r.get("actual_fd_points"), 0.0)
                return out
        except Exception:
            pass
    # Fallback: actual_fd_points column in players_df if present
    if not bundle.players_df.empty and "actual_fd_points" in bundle.players_df.columns:
        for _, r in bundle.players_df.iterrows():
            pid = _safe_str(r.get("fd_player_id"))
            if pid:
                out[pid] = _safe_float(r.get("actual_fd_points"), 0.0)
    return out


def build_sweat_room_payload(
    bundle: SlateBundle,
    active_grading_df: pd.DataFrame,
    *,
    sleeve: Optional[str] = None,
    replay_pct: Optional[float] = None,
    fetch_live: bool = False,
    schedule_fetcher: Optional[Callable[[str], Mapping[str, Any]]] = None,
) -> Dict[str, object]:
    """Build Mode 2 Live Sweat Room JSON with strict gamePk filtering, Replay Scrubber, and $ Leverage Radar."""
    allowed_pks = extract_slate_game_pks(bundle)
    allowed_matchups = extract_slate_matchups(bundle)
    view_df = (
        active_grading_df[active_grading_df["sleeve"].astype(str) == sleeve].copy()
        if (sleeve and "sleeve" in active_grading_df.columns and (active_grading_df["sleeve"].astype(str) == sleeve).any())
        else active_grading_df.copy()
    )
    selected_sleeve = sleeve or (str(view_df["sleeve"].iloc[0]) if ("sleeve" in view_df.columns and not view_df.empty) else "ALL")

    pmap = (
        bundle.players_df.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")
        if not bundle.players_df.empty
        else {}
    )

    games_board: List[Dict[str, object]] = []
    live_by_id: Dict[int, Dict[str, float]] = {}
    live_by_name: Dict[str, Dict[str, float]] = {}
    data_source = "replay_scrubber"
    live_error: Optional[str] = None

    if fetch_live and replay_pct is None:
        try:
            fetcher = schedule_fetcher or _fetch_live_mlb_schedule
            raw_sched = fetcher(bundle.slate_date)
            filtered_games = filter_schedule_to_slate_game_pks(
                raw_sched,
                allowed_pks,
                allowed_matchups=allowed_matchups,
            )
            games_board, live_by_id, live_by_name = _parse_live_games_and_stats(filtered_games)
            data_source = "mlb_stats_api_live"
        except Exception as exc:
            live_error = str(exc)

    # Replay scrubber mode (0-100%) using real actuals (or projected means fallback)
    pct = 100.0 if replay_pct is None else max(0.0, min(100.0, float(replay_pct)))
    frac = pct / 100.0
    actuals_map = _load_replay_actuals(bundle.slate_date, bundle)

    # Build deterministic slate game scoreboard from players_df when in replay mode
    if not games_board and not bundle.players_df.empty:
        seen_matchups: Set[tuple[int, str]] = set()
        for _, r in bundle.players_df.iterrows():
            gpk = _safe_int(r.get("game_pk"), 0)
            tm = normalize_mlb_team(_safe_str(r.get("team_code")) or _safe_str(r.get("team")))
            opp = normalize_mlb_team(_safe_str(r.get("opponent_code")) or _safe_str(r.get("opponent")))
            if not tm or not opp:
                continue
            pair_key = (gpk, "@".join(sorted([tm, opp])))
            if pair_key in seen_matchups:
                continue
            seen_matchups.add(pair_key)
            inning_sim = min(9, max(1, int(np.ceil(frac * 9.0)))) if frac > 0 else 0
            state_sim = "Final" if frac >= 0.999 else ("Live" if frac > 0 else "Preview")
            games_board.append(
                {
                    "game_pk": gpk,
                    "away_team": tm,
                    "home_team": opp,
                    "away_runs": 0,
                    "home_runs": 0,
                    "status": f"Replay {pct:.0f}% (Inn {inning_sim})" if state_sim == "Live" else state_sim,
                    "state": state_sim,
                    "inning": inning_sim,
                    "inning_half": "Bot" if frac >= 0.5 else "Top",
                    "pct_complete": round(pct, 1),
                    "is_locked": frac > 0.0,
                    "game_date_utc": _safe_str(r.get("game_start_utc")),
                }
            )
        games_board.sort(key=lambda g: (int(g["game_pk"]), str(g["away_team"])))

    # Score every active player in portfolio
    player_pts: Dict[str, float] = {}
    player_rem_units: Dict[str, float] = {}  # PAs for hitters, outs for pitchers
    player_proj: Dict[str, float] = {}

    for pid, rec in pmap.items():
        role = _safe_str(rec.get("player_type"), "batter").lower()
        proj = _safe_float(rec.get("proj_market_anchored"), _safe_float(rec.get("proj_fd_mean"), 0.0))
        player_proj[pid] = proj

        if data_source == "mlb_stats_api_live":
            mlb_id = _safe_int(rec.get("mlb_id"), 0)
            cname = canonicalize_string(_safe_str(rec.get("full_name")))
            st = live_by_id.get(mlb_id) or live_by_name.get(cname) or {}
            pts = float(st.get("pitcher_pts", 0.0) if role == "pitcher" else st.get("batter_pts", 0.0))
            rem = float(st.get("outs_rem", 0.0) if role == "pitcher" else st.get("pa_rem", 0.0))
        else:
            final_pts = actuals_map.get(pid, proj)
            # Deterministic smooth non-linear replay progression per player
            h_seed = (sum(ord(ch) for ch in pid) % 17) / 100.0
            eff_frac = min(1.0, max(0.0, frac * (1.0 + h_seed - 0.08))) if frac < 0.999 else 1.0
            pts = final_pts * eff_frac
            rem = (1.0 - frac) * (18.0 if role == "pitcher" else 4.2)

        player_pts[pid] = round(pts, 2)
        player_rem_units[pid] = round(max(0.0, rem), 2)

    # Score lineups & compute exposure dollars for HR/K $-Leverage Radar
    lineup_rows: List[Dict[str, object]] = []
    dollars_by_pid: Counter[str] = Counter()
    total_buyin = 0.0

    for idx, row in view_df.iterrows():
        fee = _safe_float(row.get("entry_fee"), 0.25)
        if fee <= 0:
            fee = 0.25
        total_buyin += fee
        pids = [_strip_pid(row.get(c, "")) for c in _SLOT_COLS]
        pts_now = sum(player_pts.get(p, 0.0) for p in pids)
        outs_rem = player_rem_units.get(pids[0], 0.0)
        pas_rem = sum(player_rem_units.get(p, 0.0) for p in pids[1:])
        proj_final = pts_now + sum(
            player_proj.get(p, 0.0) * (player_rem_units.get(p, 0.0) / (18.0 if i == 0 else 4.2))
            for i, p in enumerate(pids)
        )
        for p in pids:
            dollars_by_pid[p] += fee

        lineup_rows.append(
            {
                "entry_id": _safe_str(row.get("entry_id"), str(idx + 1)),
                "contest_name": _safe_str(row.get("contest_name")),
                "sleeve": _safe_str(row.get("sleeve"), selected_sleeve),
                "entry_fee": round(fee, 2),
                "pitcher_name": _safe_str(row.get("pitcher_name")),
                "primary_stack": _safe_str(row.get("primary_stack")),
                "live_points": round(pts_now, 2),
                "proj_final_points": round(proj_final, 2),
                "outs_remaining": round(outs_rem, 1),
                "pas_remaining": round(pas_rem, 1),
            }
        )

    lineup_rows.sort(key=lambda r: (-float(r["live_points"]), -float(r["proj_final_points"])))

    # Live HR / K $-Leverage Radar: remaining PAs/outs weighted by portfolio dollars at stake
    radar_rows: List[Dict[str, object]] = []
    for pid, d_at_stake in dollars_by_pid.items():
        rec = pmap.get(pid, {})
        role = _safe_str(rec.get("player_type"), "batter").lower()
        rem = player_rem_units.get(pid, 0.0)
        own_raw = _safe_float(rec.get("proj_fd_ownership"), 0.0)
        own_pct = own_raw * 100.0 if own_raw <= 1.5 else own_raw
        port_pct = (d_at_stake / max(1e-9, total_buyin)) * 100.0
        # Event delta value: 1 HR (~18.7 FD pts w/ R+RBI) or 1 K (3 FD pts) * dollar exposure * remaining runway
        event_impact = (18.7 if role != "pitcher" else 6.0) * (d_at_stake / max(1e-9, total_buyin)) * max(0.15, rem / (18.0 if role == "pitcher" else 4.2))
        radar_rows.append(
            {
                "fd_player_id": pid,
                "full_name": _safe_str(rec.get("full_name"), pid),
                "team_code": _safe_str(rec.get("team_code")),
                "player_type": role,
                "live_points": player_pts.get(pid, 0.0),
                "remaining_label": f"{rem:.1f} outs" if role == "pitcher" else f"{rem:.1f} PA",
                "remaining_units": rem,
                "dollars_at_stake": round(d_at_stake, 2),
                "port_pct": round(port_pct, 1),
                "own_pct": round(own_pct, 1),
                "leverage_pct": round(port_pct - own_pct, 1),
                "event_type": "K / QS" if role == "pitcher" else "HR",
                "radar_score": round(event_impact * 10.0, 2),
            }
        )
    radar_rows.sort(key=lambda r: (-float(r["radar_score"]), -float(r["dollars_at_stake"])))

    # Unlocked Late-Swap Triage
    unlocked_games = [g for g in games_board if not bool(g.get("is_locked"))]
    triage_alerts: List[Dict[str, object]] = []
    for pid, d_at_stake in dollars_by_pid.items():
        rec = pmap.get(pid, {})
        stag = _safe_str(rec.get("starter_tag"), "CONFIRMED").upper()
        wflag = _safe_str(rec.get("weather_flag"), "GREEN").upper()
        inj = _safe_str(rec.get("injury_indicator")).upper()
        if stag == "UNCONFIRMED_LATE" or wflag in ("YELLOW_DELAY", "RED_PPD") or inj in ("O", "OUT", "IL", "DTD"):
            triage_alerts.append(
                {
                    "fd_player_id": pid,
                    "full_name": _safe_str(rec.get("full_name"), pid),
                    "team_code": _safe_str(rec.get("team_code")),
                    "dollars_at_stake": round(d_at_stake, 2),
                    "starter_tag": stag,
                    "weather_flag": wflag,
                    "injury": inj or "NONE",
                }
            )
    triage_alerts.sort(key=lambda a: -float(a["dollars_at_stake"]))

    live_pts_list = [float(r["live_points"]) for r in lineup_rows]
    return {
        "slate_date": bundle.slate_date,
        "selected_sleeve": selected_sleeve,
        "data_source": data_source,
        "live_error": live_error,
        "replay_pct": round(pct, 1),
        "allowed_game_pks": sorted(allowed_pks),
        "n_slate_games": len(games_board),
        "n_unlocked_games": len(unlocked_games),
        "summary": {
            "best_live_score": round(max(live_pts_list), 2) if live_pts_list else 0.0,
            "mean_live_score": round(float(np.mean(live_pts_list)), 2) if live_pts_list else 0.0,
            "p90_live_score": round(float(np.quantile(live_pts_list, 0.90)), 2) if live_pts_list else 0.0,
            "buyin_dollars": round(total_buyin, 2),
            "n_entries": len(lineup_rows),
        },
        "games": games_board,
        "leaderboard": lineup_rows[:100],
        "leverage_radar": radar_rows[:25],
        "triage_alerts": triage_alerts[:20],
    }
