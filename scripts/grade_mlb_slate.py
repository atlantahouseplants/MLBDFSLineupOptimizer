"""Mandatory next-morning headless FanDuel MLB slate grader.

Strict operational contracts:
  1. Always grades the canonical export-time portfolio CSV
     ``output/fd_portfolio_for_grading_<date>.csv`` (never guesses newest file by mtime).
  2. Matches box scores by exact ``mlb_id`` -> ``fd_player_id`` -> accent/suffix-stripped
     canonical name (``Jr./Sr./II/III``, Latin accents).
  3. Supports ``--refresh`` and explicit ``PPD`` / ``SUSPENDED`` handling: postponed or
     suspended games are NEVER logged as permanent ``0.0`` actuals in ``data/slates.db``;
     they are flagged explicitly with re-grade instructions.
  4. Computes exact HiGHS legal perfect lineup ceiling, costly fades (<=5% exposure),
     bust drags (>=20% exposure), and Raw BPP vs Market-Anchored RMSE.
  5. Strict provenance wall: NEVER reports dollar P&L or ROI unless
     ``--history <fd_entry_history.csv>`` is explicitly provided.
  6. Persists non-zero final rows idempotently to ``data/slates.db``, writes
     ``output/mlb_review_<date>.md``, and regenerates cumulative ``output/season_scoreboard.md``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from slate_optimizer.analysis.outcomes import load_or_fetch_actuals
from slate_optimizer.data.storage import SlateDatabase
from slate_optimizer.ingestion.text_utils import (
    canonicalize_series,
    canonicalize_string,
    normalize_mlb_team,
)
from slate_optimizer.optimizer.solver import SALARY_CAP, generate_lineups

_PENDING_STATUSES = frozenset({"POSTPONED", "SUSPENDED", "PPD", "CANCELLED", "CANCELED", "PPD_PENDING", "SUSPENDED_PENDING"})
_SLOT_COLS = ("P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL")


@dataclass
class GradeReport:
    date: str
    grading_csv: str
    n_entries: int
    n_unique_lineups: int
    best_score: float
    mean_score: float
    p50_score: float
    p90_score: float
    perfect_ceiling: float
    best_pct_ceiling: float
    raw_bpp_rmse: Optional[float]
    market_anchored_rmse: Optional[float]
    pending_games: List[str] = field(default_factory=list)
    costly_fades: List[Dict[str, object]] = field(default_factory=list)
    bust_drags: List[Dict[str, object]] = field(default_factory=list)
    history_pnl: Optional[Dict[str, float]] = None
    review_md: str = ""
    scoreboard_md: str = ""
    db_actual_rows_written: int = 0
    db_lineup_rows_written: int = 0


def _strip_id(token: object) -> str:
    txt = str(token or "").strip().strip('"')
    return txt.split(":", 1)[0].strip() if ":" in txt else txt


def _load_actuals_frame(
    slate_date: str,
    *,
    actuals_csv: Optional[Path] = None,
    backtest_date: Optional[str] = None,
    refresh: bool = False,
) -> pd.DataFrame:
    if actuals_csv is not None:
        return pd.read_csv(actuals_csv)
    if backtest_date is not None:
        bt = pd.read_csv(REPO_ROOT / "data" / "backtest" / "player_games_with_salaries.csv.gz")
        sub = bt[bt["date"].astype(str) == str(backtest_date)].copy()
        if sub.empty:
            raise ValueError(f"No backtest actuals found for {backtest_date}")
        sub["fd_points"] = pd.to_numeric(sub["actual_fd_points"], errors="coerce")
        sub["role"] = np.where(sub["player_type"].astype(str).str.lower() == "pitcher", "pitcher", "batter")
        sub["team"] = sub["team_code"].astype(str).str.upper()
        sub["started"] = sub["actual_started"].astype(bool)
        sub["game_status"] = "Final"
        return sub
    return load_or_fetch_actuals(slate_date, refresh=refresh)


def _solve_exact_legal_ceiling(players_with_actuals: pd.DataFrame) -> float:
    """Solve the exact legal FanDuel MLB perfect ceiling lineup via HiGHS."""
    df = players_with_actuals.copy()
    df["proj_fd_mean"] = pd.to_numeric(df["actual_fd_points"], errors="coerce").fillna(-999.0)
    df = df[(df["proj_fd_mean"] > -900.0) & (pd.to_numeric(df["salary"], errors="coerce").fillna(0) > 0)].copy()
    if df.empty or int((df["player_type"].str.lower() == "pitcher").sum()) < 1:
        return 0.0
    if "proj_fd_ceiling" not in df.columns:
        df["proj_fd_ceiling"] = df["proj_fd_mean"]
    if "proj_fd_ownership" not in df.columns:
        df["proj_fd_ownership"] = 0.05
    if "stack_priority" not in df.columns:
        df["stack_priority"] = 0.0
    if "roster_position" not in df.columns:
        df["roster_position"] = df["position"]
    lus = generate_lineups(
        df,
        num_lineups=1,
        salary_cap=SALARY_CAP,
        randomness=0.0,
        allow_stack_fallback=True,
    )
    return float(lus[0].total_projection) if lus else 0.0


def _parse_fd_history_csv(history_path: Path) -> Dict[str, Dict[str, float]]:
    """Parse real FanDuel entry history CSV into ``{entry_id: {entry_fee, winnings, rank}}``."""
    df = pd.read_csv(history_path)
    norm = {c.strip().lower().replace("_", " "): c for c in df.columns}
    id_col = norm.get("entry id") or norm.get("entryid") or norm.get("id")
    fee_col = norm.get("entry ($)") or norm.get("entry fee") or norm.get("fee") or norm.get("entry")
    win_col = norm.get("winnings ($)") or norm.get("winnings") or norm.get("payout") or norm.get("won")
    rank_col = norm.get("position") or norm.get("rank")
    if not id_col or not win_col:
        raise ValueError(
            f"FanDuel history CSV {history_path.name} missing Entry Id / Winnings columns (found {list(df.columns)})"
        )

    def _money(v: object) -> float:
        txt = str(v or "").replace("$", "").replace(",", "").strip()
        try:
            return float(txt)
        except ValueError:
            return 0.0

    out: Dict[str, Dict[str, float]] = {}
    for _, row in df.iterrows():
        eid = str(row.get(id_col, "") or "").strip().strip('"')
        if not eid:
            continue
        rec: Dict[str, float] = {
            "winnings": _money(row.get(win_col)),
            "entry_fee": _money(row.get(fee_col)) if fee_col else 0.0,
        }
        if rank_col and pd.notna(row.get(rank_col)):
            try:
                rec["rank"] = float(str(row.get(rank_col)).replace(",", "").strip())
            except ValueError:
                pass
        out[eid] = rec
    return out


def _regenerate_season_scoreboard(db: SlateDatabase, scoreboard_path: Path) -> Path:
    """Regenerate cumulative ``output/season_scoreboard.md`` from ``data/slates.db``."""
    cur = db.conn.cursor()
    slates = cur.execute(
        """
        SELECT date, slate_tag, num_entries, winning_score, cash_line
        FROM slate_results
        ORDER BY date ASC
        """
    ).fetchall()

    lines = [
        "# MLB DFS 2027 Season Scoreboard",
        "",
        f"Updated from `{db.db_path.name}` ({len(slates)} graded slate(s)).",
        "",
        "| Date | Entries | Best Score | Perfect Ceiling | % Ceiling | Mean Score | Raw BPP RMSE | Market RMSE | Verified Net P&L |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    tot_entries = 0
    best_pcts: List[float] = []
    raw_rmses: List[float] = []
    mkt_rmses: List[float] = []
    verified_pnl_total: Optional[float] = None
    verified_buyin_total = 0.0

    for row in slates:
        dt = str(row["date"])
        n_ent = int(row["num_entries"] or 0)
        ceil = float(row["winning_score"] or 0.0)
        tot_entries += n_ent

        lu_rows = cur.execute(
            "SELECT total_actual_points, payout, roi, strategy_config_json FROM lineup_results WHERE date = ?",
            (dt,),
        ).fetchall()
        pts = [float(r["total_actual_points"]) for r in lu_rows if r["total_actual_points"] is not None]
        best_s = max(pts) if pts else 0.0
        mean_s = float(np.mean(pts)) if pts else 0.0
        pct_c = (best_s / ceil * 100.0) if ceil > 0 else 0.0
        if ceil > 0:
            best_pcts.append(pct_c)

        acc_rows = cur.execute(
            "SELECT metric_name, metric_value FROM simulation_accuracy WHERE date = ?",
            (dt,),
        ).fetchall()
        acc_map = {str(r["metric_name"]): float(r["metric_value"]) for r in acc_rows}
        r_rmse = acc_map.get("raw_bpp_rmse")
        m_rmse = acc_map.get("market_anchored_rmse")
        if r_rmse is not None:
            raw_rmses.append(r_rmse)
        if m_rmse is not None:
            mkt_rmses.append(m_rmse)

        # Strict provenance: only show dollar P&L if real payout values were recorded from --history!
        payouts = [float(r["payout"]) for r in lu_rows if r["payout"] is not None]
        if payouts:
            net_s = acc_map.get("verified_net_pnl")
            buy_s = acc_map.get("verified_buyin", 0.0)
            if net_s is not None:
                verified_pnl_total = (verified_pnl_total or 0.0) + net_s
                verified_buyin_total += buy_s
                pnl_cell = f"${net_s:+.2f}"
            else:
                pnl_cell = "N/A"
        else:
            pnl_cell = "N/A (no --history)"

        lines.append(
            f"| {dt} | {n_ent} | {best_s:.2f} | {ceil:.2f} | {pct_c:.1f}% | {mean_s:.2f} | "
            f"{f'{r_rmse:.2f}' if r_rmse is not None else 'N/A'} | "
            f"{f'{m_rmse:.2f}' if m_rmse is not None else 'N/A'} | {pnl_cell} |"
        )

    lines.extend(
        [
            "",
            "## Cumulative Summary",
            f"- **Graded Slates:** {len(slates)} ({tot_entries:,} total entries)",
            f"- **Avg Best % of Legal Ceiling:** {f'{np.mean(best_pcts):.2f}%' if best_pcts else 'N/A'}",
            f"- **Avg Raw BPP RMSE:** {f'{np.mean(raw_rmses):.3f}' if raw_rmses else 'N/A'}",
            f"- **Avg Market-Anchored RMSE:** {f'{np.mean(mkt_rmses):.3f}' if mkt_rmses else 'N/A'}",
        ]
    )
    if verified_pnl_total is not None and verified_buyin_total > 0:
        lines.append(
            f"- **Verified Dollar P&L (from `--history`):** ${verified_pnl_total:+.2f} "
            f"on ${verified_buyin_total:.2f} buy-in ({verified_pnl_total / verified_buyin_total:+.1%} ROI)"
        )
    else:
        lines.append("- **Verified Dollar P&L:** Not reported (pass `--history <fd_entry_history.csv>` during grading).")

    scoreboard_path.parent.mkdir(parents=True, exist_ok=True)
    scoreboard_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return scoreboard_path


def grade_mlb_slate(
    slate_date: str,
    *,
    grading_csv: Optional[Path] = None,
    players_csv: Optional[Path] = None,
    actuals_csv: Optional[Path] = None,
    backtest_date: Optional[str] = None,
    history_csv: Optional[Path] = None,
    db_path: Path = REPO_ROOT / "data" / "slates.db",
    out_dir: Path = REPO_ROOT / "output",
    refresh: bool = False,
) -> GradeReport:
    """Grade canonical ``output/fd_portfolio_for_grading_<date>.csv`` against box-score actuals."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly enforce canonical grading CSV path (never guess by mtime!)
    g_path = Path(grading_csv) if grading_csv is not None else (out_dir / f"fd_portfolio_for_grading_{slate_date}.csv")
    if not g_path.exists():
        raise FileNotFoundError(
            f"Canonical grading portfolio CSV not found: {g_path}. "
            "Export with scripts/run_mlb_slate.py first (grader never guesses newest file by mtime)."
        )

    p_path = Path(players_csv) if players_csv is not None else (out_dir / f"players_{slate_date}.csv")
    portfolio_df = pd.read_csv(g_path)
    if portfolio_df.empty:
        raise ValueError(f"Grading portfolio CSV is empty: {g_path}")

    players_df = pd.read_csv(p_path) if p_path.exists() else pd.DataFrame()
    actuals_df = _load_actuals_frame(
        slate_date,
        actuals_csv=actuals_csv,
        backtest_date=backtest_date,
        refresh=refresh,
    )

    # Identify any PPD / SUSPENDED games explicitly keyed by game_pk first (doubleheader-safe!)
    # so they are NEVER logged as permanent 0.0 actuals and Game 1 PPD never clobbers Game 2.
    def _parse_pos_int(val: object) -> Optional[int]:
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
            iv = int(float(val))
            return iv if iv > 0 else None
        except (TypeError, ValueError):
            return None

    pending_games: List[str] = []
    pending_game_pks: set[int] = set()
    pending_teams: set[str] = set()
    if "game_status" in actuals_df.columns:
        st_upper = actuals_df["game_status"].fillna("FINAL").astype(str).str.upper().str.strip()
        is_pend = st_upper.isin(_PENDING_STATUSES)
        if is_pend.any():
            dedup_cols = ["game_pk"] if "game_pk" in actuals_df.columns and actuals_df.loc[is_pend, "game_pk"].notna().any() else (["team", "opponent"] if "opponent" in actuals_df.columns else ["team"])
            for _, r in actuals_df.loc[is_pend].drop_duplicates(subset=dedup_cols).iterrows():
                gpk = _parse_pos_int(r.get("game_pk"))
                tm = normalize_mlb_team(r.get("team", ""))
                opp = normalize_mlb_team(r.get("opponent", ""))
                gst = str(r.get("game_status", "") or "").upper()
                if gpk is not None:
                    pending_game_pks.add(gpk)
                else:
                    if tm:
                        pending_teams.add(tm)
                    if opp:
                        pending_teams.add(opp)
                label = f"{tm}@{opp} ({gst})" if opp else f"{tm} ({gst})"
                if gpk is not None:
                    label = f"{label} [gamePk={gpk}]"
                if label not in pending_games:
                    pending_games.append(label)
            # Keep only final non-pending rows for scoring & DB persistence
            final_actuals = actuals_df[~is_pend].copy()
        else:
            final_actuals = actuals_df.copy()
    else:
        final_actuals = actuals_df.copy()

    if actuals_csv is None and backtest_date is None:
        # Also inspect live MLB schedule status so any Postponed/Suspended games absent from
        # Final-only box scores are explicitly flagged (never logged as permanent 0.0 actuals).
        try:
            from datetime import date as date_cls
            from slate_optimizer.ingestion.mlb_lineups_api import fetch_mlb_slate_lineup_states

            live_states = fetch_mlb_slate_lineup_states(game_date=date_cls.fromisoformat(slate_date))
            for gs in live_states:
                if gs.weather_flag == "RED_PPD" or gs.detailed_state.strip().upper() in _PENDING_STATUSES:
                    if gs.game_pk > 0:
                        pending_game_pks.add(int(gs.game_pk))
                    else:
                        pending_teams.add(gs.away_team)
                        pending_teams.add(gs.home_team)
                    lbl = f"{gs.away_team}@{gs.home_team} ({gs.detailed_state.upper() or gs.weather_flag})"
                    if gs.game_pk > 0:
                        lbl = f"{lbl} [gamePk={gs.game_pk}]"
                    if lbl not in pending_games:
                        pending_games.append(lbl)
        except Exception:
            pass

    # Build doubleheader-safe lookup from final actuals:
    #   1. (game_pk, mlb_id) -> (game_pk, fd_player_id) -> (game_pk, cname, team, role)
    #   2. Non-game_pk fallbacks ONLY when row or actuals lacks game_pk.
    pts_col = "fd_points" if "fd_points" in final_actuals.columns else "actual_fd_points"
    name_col = "full_name" if "full_name" in final_actuals.columns else "player_name"
    role_col = "role" if "role" in final_actuals.columns else "player_type"
    team_col = "team" if "team" in final_actuals.columns else "team_code"

    by_gpk_mlb_id: Dict[Tuple[int, int], float] = {}
    by_gpk_fd_id: Dict[Tuple[int, str], float] = {}
    by_gpk_cname_tm_role: Dict[Tuple[int, str, str, str], float] = {}
    by_mlb_id: Dict[int, float] = {}
    by_fd_id: Dict[str, float] = {}
    by_cname_tm_role: Dict[Tuple[str, str, str], float] = {}
    by_cname_role: Dict[Tuple[str, str], float] = {}
    by_cname: Dict[str, float] = {}

    actuals_have_gpk = False
    for rec in final_actuals.to_dict("records"):
        raw_pts = rec.get(pts_col)
        if raw_pts is None or pd.isna(raw_pts):
            continue
        pts = float(raw_pts)
        role = str(rec.get(role_col, "batter") or "batter").lower().strip()
        if role not in ("pitcher", "batter"):
            role = "pitcher" if role in ("p", "sp", "rp") else "batter"
        tm = normalize_mlb_team(rec.get(team_col, ""))
        cname = canonicalize_string(str(rec.get(name_col, "") or ""))
        gpk = _parse_pos_int(rec.get("game_pk"))
        if gpk is not None:
            actuals_have_gpk = True
        mlb_id_int = _parse_pos_int(rec.get("mlb_id"))
        fd_id_str = (
            str(rec["fd_player_id"]).strip()
            if (rec.get("fd_player_id") is not None and not pd.isna(rec.get("fd_player_id")))
            else ""
        )

        if gpk is not None:
            if mlb_id_int is not None:
                by_gpk_mlb_id[(gpk, mlb_id_int)] = pts
            if fd_id_str:
                by_gpk_fd_id[(gpk, fd_id_str)] = pts
            if cname and tm:
                by_gpk_cname_tm_role[(gpk, cname, tm, role)] = pts

        if mlb_id_int is not None:
            by_mlb_id[mlb_id_int] = pts
        if fd_id_str:
            by_fd_id[fd_id_str] = pts
        if cname:
            if tm:
                by_cname_tm_role[(cname, tm, role)] = pts
            by_cname_role[(cname, role)] = pts
            by_cname[cname] = pts

    # Resolve actual points onto players_df (strictly game_pk-scoped on doubleheaders!)
    pid_to_actual: Dict[str, float] = {}
    pid_to_meta: Dict[str, Dict] = {}
    if not players_df.empty:
        players_df["fd_player_id"] = players_df["fd_player_id"].astype(str).str.strip()
        resolved_pts: List[Optional[float]] = []
        for rec in players_df.to_dict("records"):
            pid = str(rec["fd_player_id"])
            pid_to_meta[pid] = rec
            tm = normalize_mlb_team(rec.get("team_code", "") or rec.get("team", ""))
            row_gpk = _parse_pos_int(rec.get("game_pk"))

            # Skip pending PPD/SUSPENDED rows strictly by game_pk when present (fallback to team only without game_pk)
            if row_gpk is not None:
                if row_gpk in pending_game_pks:
                    resolved_pts.append(np.nan)
                    continue
            elif tm in pending_teams:
                resolved_pts.append(np.nan)
                continue

            role = str(rec.get("player_type", "batter") or "batter").lower().strip()
            cname = canonicalize_string(str(rec.get("full_name", "") or ""))
            mlb_id_int = _parse_pos_int(rec.get("mlb_id"))
            val: Optional[float] = None

            if row_gpk is not None and actuals_have_gpk:
                # Strict (game_pk, ...) resolution first so Game 1 box score never overwrites Game 2!
                if mlb_id_int is not None:
                    val = by_gpk_mlb_id.get((row_gpk, mlb_id_int))
                if val is None:
                    val = by_gpk_fd_id.get((row_gpk, pid))
                if val is None and cname and tm:
                    val = by_gpk_cname_tm_role.get((row_gpk, cname, tm, role))
            else:
                if mlb_id_int is not None:
                    val = by_mlb_id.get(mlb_id_int)
                if val is None and pid in by_fd_id:
                    val = by_fd_id[pid]
                if val is None and cname:
                    for mp, k in (
                        (by_cname_tm_role, (cname, tm, role)),
                        (by_cname_role, (cname, role)),
                        (by_cname, cname),
                    ):
                        if k in mp:
                            val = mp[k]
                            break

            if val is not None:
                pid_to_actual[pid] = float(val)
                resolved_pts.append(float(val))
            else:
                resolved_pts.append(np.nan)
        players_df["actual_fd_points"] = resolved_pts

    # Score every portfolio entry
    entry_scores: List[float] = []
    unique_sigs: set[frozenset[str]] = set()
    player_exp_counts: Counter[str] = Counter()
    entry_rows_db: List[Dict[str, object]] = []

    history_map = _parse_fd_history_csv(Path(history_csv)) if history_csv is not None else None
    hist_buyin = 0.0
    hist_winnings = 0.0
    hist_matched = 0

    for idx, row in portfolio_df.iterrows():
        eid = str(row.get("entry_id", idx + 1)).strip()
        tokens = [row.get(c, "") for c in _SLOT_COLS]
        pids = [_strip_id(t) for t in tokens]
        unique_sigs.add(frozenset(pids))
        tot_pts = 0.0
        for s_i, (pid, raw_tok) in enumerate(zip(pids, tokens)):
            player_exp_counts[pid] += 1
            if pid in pid_to_actual:
                tot_pts += pid_to_actual[pid]
            elif pid in by_fd_id:
                tot_pts += by_fd_id[pid]
            else:
                # Fallback name match directly from "Id:Full Name" token if players_df was absent
                if ":" in str(raw_tok):
                    cn = canonicalize_string(str(raw_tok).split(":", 1)[1])
                    role_guess = "pitcher" if s_i == 0 else "batter"
                    if (cn, role_guess) in by_cname_role:
                        tot_pts += by_cname_role[(cn, role_guess)]
                    elif cn in by_cname:
                        tot_pts += by_cname[cn]
        entry_scores.append(tot_pts)

        rank_val: Optional[int] = None
        payout_val: Optional[float] = None
        roi_val: Optional[float] = None
        if history_map is not None and eid in history_map:
            h = history_map[eid]
            fee_v = h["entry_fee"] if h["entry_fee"] > 0 else float(row.get("entry_fee", 0.0) or 0.0)
            win_v = float(h["winnings"])
            hist_buyin += fee_v
            hist_winnings += win_v
            hist_matched += 1
            payout_val = win_v
            roi_val = ((win_v - fee_v) / fee_v) if fee_v > 0 else None
            if "rank" in h:
                rank_val = int(h["rank"])

        entry_rows_db.append(
            {
                "lineup_id": idx + 1,
                "total_actual_points": round(tot_pts, 4),
                "rank": rank_val,
                "payout": payout_val,
                "roi": roi_val,
                "strategy_config_json": json.dumps(
                    {
                        "entry_id": eid,
                        "contest_id": str(row.get("contest_id", "")),
                        "sleeve": str(row.get("sleeve", "")),
                        "primary_stack": str(row.get("primary_stack", "")),
                    }
                ),
                "total_salary": row.get("salary"),
                "total_ownership": None,
                "total_upside": row.get("proj_mean"),
            }
        )

    scores_arr = np.asarray(entry_scores, dtype=float)
    best_score = float(scores_arr.max())
    mean_score = float(scores_arr.mean())
    p50_score = float(np.median(scores_arr))
    p90_score = float(np.quantile(scores_arr, 0.90))

    # Exact HiGHS legal perfect lineup ceiling
    perfect_ceiling = _solve_exact_legal_ceiling(players_df) if not players_df.empty else 0.0
    best_pct_ceil = (best_score / perfect_ceiling * 100.0) if perfect_ceiling > 0 else 0.0

    # Costly fades (<= 5% exposure, highest actual points) & Bust drags (>= 20% exposure, worst actual - proj)
    n_entries = len(portfolio_df)
    costly_fades: List[Dict[str, object]] = []
    bust_drags: List[Dict[str, object]] = []
    raw_bpp_rmse: Optional[float] = None
    market_rmse: Optional[float] = None

    if not players_df.empty and "actual_fd_points" in players_df.columns:
        graded_p = players_df[players_df["actual_fd_points"].notna()].copy()
        graded_p["exposure"] = graded_p["fd_player_id"].map(lambda pid: player_exp_counts.get(pid, 0) / max(1, n_entries))

        fades_df = graded_p[graded_p["exposure"] <= 0.05].sort_values("actual_fd_points", ascending=False).head(8)
        for _, r in fades_df.iterrows():
            costly_fades.append(
                {
                    "player": str(r.get("full_name", "")),
                    "team": str(r.get("team_code", "")),
                    "role": str(r.get("player_type", "")),
                    "exposure_pct": round(float(r["exposure"]) * 100.0, 1),
                    "actual": round(float(r["actual_fd_points"]), 2),
                    "proj": round(float(r.get("proj_fd_mean", 0.0) or 0.0), 2),
                }
            )

        busts_df = graded_p[graded_p["exposure"] >= 0.20].copy()
        if not busts_df.empty:
            busts_df["delta"] = busts_df["actual_fd_points"] - pd.to_numeric(busts_df["proj_fd_mean"], errors="coerce").fillna(0.0)
            for _, r in busts_df.sort_values("delta", ascending=True).head(8).iterrows():
                bust_drags.append(
                    {
                        "player": str(r.get("full_name", "")),
                        "team": str(r.get("team_code", "")),
                        "role": str(r.get("player_type", "")),
                        "exposure_pct": round(float(r["exposure"]) * 100.0, 1),
                        "actual": round(float(r["actual_fd_points"]), 2),
                        "proj": round(float(r.get("proj_fd_mean", 0.0) or 0.0), 2),
                        "delta": round(float(r["delta"]), 2),
                    }
                )

        # Raw BPP vs Market-Anchored RMSE on final non-pending players
        raw_col = "proj_raw_bpp" if "proj_raw_bpp" in graded_p.columns else "proj_fd_mean"
        if raw_col in graded_p.columns:
            rp = pd.to_numeric(graded_p[raw_col], errors="coerce")
            valid_r = rp.notna() & (rp > 0)
            if valid_r.any():
                raw_bpp_rmse = float(np.sqrt(np.mean((graded_p.loc[valid_r, "actual_fd_points"] - rp[valid_r]) ** 2)))
        if "proj_market_anchored" in graded_p.columns:
            mp = pd.to_numeric(graded_p["proj_market_anchored"], errors="coerce")
            valid_m = mp.notna() & (mp > 0)
            if valid_m.any():
                market_rmse = float(np.sqrt(np.mean((graded_p.loc[valid_m, "actual_fd_points"] - mp[valid_m]) ** 2)))

    history_pnl: Optional[Dict[str, float]] = None
    if history_map is not None and hist_matched > 0:
        net = hist_winnings - hist_buyin
        history_pnl = {
            "matched_entries": float(hist_matched),
            "buyin_dollars": round(hist_buyin, 2),
            "winnings_dollars": round(hist_winnings, 2),
            "net_pnl_dollars": round(net, 2),
            "roi": (net / hist_buyin) if hist_buyin > 0 else 0.0,
        }

    # Persist idempotently to data/slates.db (non-zero final player rows only — never pending PPD/SUSPENDED!)
    db = SlateDatabase(db_path)
    db_actual_rows = 0
    try:
        cur = db.conn.cursor()
        for tbl in ("actual_scores", "lineup_results", "slate_results", "simulation_accuracy"):
            cur.execute(f"DELETE FROM {tbl} WHERE date = ?", (slate_date,))
        db.conn.commit()

        if not players_df.empty and "actual_fd_points" in players_df.columns:
            act_to_write = players_df[players_df["actual_fd_points"].notna()][
                ["fd_player_id", "full_name", "actual_fd_points"]
            ].rename(columns={"full_name": "player_name"})
            act_to_write["actual_ownership_pct"] = None
            if not act_to_write.empty:
                db.insert_actual_scores(slate_date, act_to_write)
                db_actual_rows = len(act_to_write)

        db.insert_lineup_results(slate_date, pd.DataFrame(entry_rows_db))
        db.insert_slate_result(
            slate_tag=f"mlb_{slate_date}",
            date=slate_date,
            contest_type="multi_sleeve",
            entry_fee=0.0,
            num_entries=n_entries,
            winning_score=round(perfect_ceiling, 2),
            cash_line=round(p50_score, 2),
        )
        metrics: Dict[str, float] = {
            "best_score": best_score,
            "mean_score": mean_score,
            "perfect_ceiling": perfect_ceiling,
            "best_pct_ceiling": best_pct_ceil,
        }
        if raw_bpp_rmse is not None:
            metrics["raw_bpp_rmse"] = raw_bpp_rmse
        if market_rmse is not None:
            metrics["market_anchored_rmse"] = market_rmse
        if history_pnl is not None:
            metrics["verified_net_pnl"] = history_pnl["net_pnl_dollars"]
            metrics["verified_buyin"] = history_pnl["buyin_dollars"]
        db.insert_simulation_accuracy(slate_date, metrics, num_players=db_actual_rows)

        scoreboard_path = _regenerate_season_scoreboard(db, out_dir / "season_scoreboard.md")
    finally:
        db.close()

    # Write detailed slate postmortem markdown: output/mlb_review_<date>.md
    rev_lines = [
        f"# MLB DFS Slate Review — {slate_date}",
        "",
        f"- **Canonical Grading CSV:** `{g_path}`",
        f"- **Entries Graded:** {n_entries} ({len(unique_sigs)} unique lineups)",
        f"- **Best Score:** `{best_score:.2f}` / `{perfect_ceiling:.2f}` exact legal ceiling (**{best_pct_ceil:.1f}%**)",
        f"- **Mean / Median / P90:** `{mean_score:.2f}` / `{p50_score:.2f}` / `{p90_score:.2f}`",
        f"- **Projection RMSE (Final Games):** Raw BPP = `{f'{raw_bpp_rmse:.3f}' if raw_bpp_rmse is not None else 'N/A'}` | Market-Anchored = `{f'{market_rmse:.3f}' if market_rmse is not None else 'N/A'}`",
    ]
    if history_pnl is not None:
        rev_lines.append(
            f"- **Verified FanDuel Entry History (`--history`):** ${history_pnl['winnings_dollars']:.2f} won on "
            f"${history_pnl['buyin_dollars']:.2f} ({history_pnl['net_pnl_dollars']:+.2f}, {history_pnl['roi']:+.1%} ROI)"
        )
    else:
        rev_lines.append("- **Dollar P&L / ROI:** Not reported (no `--history` FanDuel entry history supplied).")

    if pending_games:
        rev_lines.extend(
            [
                "",
                "## Pending PPD / Suspended Games (Excluded from Final Actuals)",
                f"Re-run with `--refresh` once resumed/final: {', '.join(pending_games)}",
            ]
        )

    if costly_fades:
        rev_lines.extend(["", "## Costly Fades (Exposure <= 5%)", "| Player | Team | Role | Exp% | Actual | Proj |", "| --- | --- | --- | ---: | ---: | ---: |"])
        for f in costly_fades:
            rev_lines.append(f"| {f['player']} | {f['team']} | {f['role']} | {f['exposure_pct']:.1f}% | {f['actual']:.2f} | {f['proj']:.2f} |")

    if bust_drags:
        rev_lines.extend(["", "## Bust Drags (Exposure >= 20%)", "| Player | Team | Role | Exp% | Actual | Proj | Delta |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for b in bust_drags:
            rev_lines.append(f"| {b['player']} | {b['team']} | {b['role']} | {b['exposure_pct']:.1f}% | {b['actual']:.2f} | {b['proj']:.2f} | {b['delta']:+.2f} |")

    review_path = out_dir / f"mlb_review_{slate_date}.md"
    review_path.write_text("\n".join(rev_lines) + "\n", encoding="utf-8")

    return GradeReport(
        date=slate_date,
        grading_csv=str(g_path),
        n_entries=n_entries,
        n_unique_lineups=len(unique_sigs),
        best_score=best_score,
        mean_score=mean_score,
        p50_score=p50_score,
        p90_score=p90_score,
        perfect_ceiling=perfect_ceiling,
        best_pct_ceiling=best_pct_ceil,
        raw_bpp_rmse=raw_bpp_rmse,
        market_anchored_rmse=market_rmse,
        pending_games=pending_games,
        costly_fades=costly_fades,
        bust_drags=bust_drags,
        history_pnl=history_pnl,
        review_md=str(review_path),
        scoreboard_md=str(scoreboard_path),
        db_actual_rows_written=db_actual_rows,
        db_lineup_rows_written=len(entry_rows_db),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mandatory next-morning headless FanDuel MLB slate grader.")
    ap.add_argument("--date", required=True, help="Slate date YYYY-MM-DD.")
    ap.add_argument("--grading-csv", type=Path, default=None, help="Explicit grading CSV override (default: output/fd_portfolio_for_grading_<date>.csv).")
    ap.add_argument("--players-csv", type=Path, default=None, help="Explicit players CSV override (default: output/players_<date>.csv).")
    ap.add_argument("--actuals-csv", type=Path, default=None, help="Optional pre-fetched actuals CSV.")
    ap.add_argument("--backtest-date", default=None, help="Grade against 2026 backtest box scores for YYYY-MM-DD.")
    ap.add_argument("--history", type=Path, default=None, help="Optional FanDuel entry history CSV for verified dollar P&L/ROI.")
    ap.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "slates.db", help="SQLite DB path.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output", help="Output directory for review & scoreboard.")
    ap.add_argument("--refresh", action="store_true", help="Force refresh box scores from MLB Stats API (e.g. after PPD/SUSPENDED game finishes).")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = ap.parse_args(argv)

    rep = grade_mlb_slate(
        args.date,
        grading_csv=args.grading_csv,
        players_csv=args.players_csv,
        actuals_csv=args.actuals_csv,
        backtest_date=args.backtest_date,
        history_csv=args.history,
        db_path=args.db,
        out_dir=args.out_dir,
        refresh=args.refresh,
    )

    if args.json:
        print(json.dumps(rep.__dict__, indent=2))
    else:
        print(f"=== MLB SLATE GRADED: {rep.date} ===")
        print(
            f"Entries: {rep.n_entries} ({rep.n_unique_lineups} unique) | "
            f"Best: {rep.best_score:.2f} / {rep.perfect_ceiling:.2f} ceiling ({rep.best_pct_ceiling:.1f}%) | "
            f"Mean: {rep.mean_score:.2f} | P90: {rep.p90_score:.2f}"
        )
        print(
            f"RMSE: Raw BPP={f'{rep.raw_bpp_rmse:.3f}' if rep.raw_bpp_rmse is not None else 'N/A'} | "
            f"Market-Anchored={f'{rep.market_anchored_rmse:.3f}' if rep.market_anchored_rmse is not None else 'N/A'}"
        )
        if rep.history_pnl is not None:
            print(
                f"Verified P&L (--history): ${rep.history_pnl['net_pnl_dollars']:+.2f} "
                f"on ${rep.history_pnl['buyin_dollars']:.2f} ({rep.history_pnl['roi']:+.1%} ROI)"
            )
        else:
            print("Dollar P&L / ROI: NOT REPORTED (pass --history <fd_entry_history.csv> for verified results)")
        if rep.pending_games:
            print(f"Pending PPD/SUSPENDED games (re-run with --refresh): {', '.join(rep.pending_games)}")
        print(f"DB Written : actual_scores={rep.db_actual_rows_written}, lineup_results={rep.db_lineup_rows_written}")
        print(f"Review MD  : {rep.review_md}")
        print(f"Scoreboard : {rep.scoreboard_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
