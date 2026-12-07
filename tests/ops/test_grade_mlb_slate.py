"""Tests for Phase 4 headless next-morning grader (scripts/grade_mlb_slate.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from grade_mlb_slate import grade_mlb_slate
from slate_optimizer.data.storage import SlateDatabase


def test_grader_accents_ppd_non_zero_provenance_wall_and_history(tmp_path: Path) -> None:
    slate_date = "2027-07-20"
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    db_path = tmp_path / "slates.db"

    players = pd.DataFrame(
        [
            {"fd_player_id": "P1", "mlb_id": 6001, "full_name": "Tarik Skubal", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "DET", "opponent_code": "KCR", "salary": 10000, "proj_fd_mean": 40.0, "proj_raw_bpp": 42.0, "proj_market_anchored": 39.5},
            {"fd_player_id": "B1", "mlb_id": 6002, "full_name": "José Ramírez", "player_type": "batter", "position": "3B", "roster_position": "3B", "team_code": "CLE", "opponent_code": "MIN", "salary": 4000, "proj_fd_mean": 12.0, "proj_raw_bpp": 13.0, "proj_market_anchored": 11.8},
            {"fd_player_id": "B2", "mlb_id": 6003, "full_name": "Ronald Acuña Jr.", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "ATL", "opponent_code": "NYM", "salary": 4200, "proj_fd_mean": 13.0, "proj_raw_bpp": 14.0, "proj_market_anchored": 12.5},
            {"fd_player_id": "B3", "mlb_id": 6004, "full_name": "Catcher Guy", "player_type": "batter", "position": "C", "roster_position": "C/1B", "team_code": "ATL", "opponent_code": "NYM", "salary": 2800, "proj_fd_mean": 8.0, "proj_raw_bpp": 8.5, "proj_market_anchored": 8.0},
            {"fd_player_id": "B4", "mlb_id": 6005, "full_name": "Second Base", "player_type": "batter", "position": "2B", "roster_position": "2B", "team_code": "ATL", "opponent_code": "NYM", "salary": 2800, "proj_fd_mean": 8.5, "proj_raw_bpp": 9.0, "proj_market_anchored": 8.2},
            {"fd_player_id": "B5", "mlb_id": 6006, "full_name": "Short Stop", "player_type": "batter", "position": "SS", "roster_position": "SS", "team_code": "ATL", "opponent_code": "NYM", "salary": 2800, "proj_fd_mean": 8.5, "proj_raw_bpp": 9.0, "proj_market_anchored": 8.2},
            {"fd_player_id": "B6", "mlb_id": 6007, "full_name": "OF Two", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "NYM", "opponent_code": "ATL", "salary": 2600, "proj_fd_mean": 7.5, "proj_raw_bpp": 8.0, "proj_market_anchored": 7.4},
            {"fd_player_id": "B7", "mlb_id": 6008, "full_name": "OF Three", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "NYM", "opponent_code": "ATL", "salary": 2600, "proj_fd_mean": 7.5, "proj_raw_bpp": 8.0, "proj_market_anchored": 7.4},
            {"fd_player_id": "B8", "mlb_id": 6009, "full_name": "Suspended Bat", "player_type": "batter", "position": "1B", "roster_position": "C/1B", "team_code": "CHC", "opponent_code": "STL", "salary": 2800, "proj_fd_mean": 9.0, "proj_raw_bpp": 9.5, "proj_market_anchored": 9.0},
            {"fd_player_id": "B9_FADE", "mlb_id": 6010, "full_name": "Costly Fade Slugger", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 2800, "proj_fd_mean": 11.0, "proj_raw_bpp": 11.5, "proj_market_anchored": 11.0},
        ]
    )
    players.to_csv(out_dir / f"players_{slate_date}.csv", index=False)

    grading_df = pd.DataFrame(
        [
            {
                "entry_id": "9001", "contest_id": "C1", "contest_name": "Quarter 150", "entry_fee": 0.25, "sleeve": "quarter_150",
                "P": "P1", "C/1B": "B3", "2B": "B4", "3B": "B1", "SS": "B5", "OF1": "B2", "OF2": "B6", "OF3": "B7", "UTIL": "B8",
                "salary": 34600, "proj_mean": 113.0, "oos_ev": 1.25, "pitcher_id": "P1", "pitcher_name": "Tarik Skubal", "primary_stack": "ATL",
            }
        ]
    )
    grading_df.to_csv(out_dir / f"fd_portfolio_for_grading_{slate_date}.csv", index=False)

    # Box scores: note unaccented "Jose Ramirez" and "Ronald Acuna" (without Jr.!) + SUSPENDED CHC@STL game!
    actuals_csv = tmp_path / "actuals.csv"
    pd.DataFrame(
        [
            {"mlb_id": 6001, "full_name": "Tarik Skubal", "team": "DET", "opponent": "KCR", "role": "pitcher", "fd_points": 48.0, "game_status": "Final"},
            {"mlb_id": None, "full_name": "Jose Ramirez", "team": "CLE", "opponent": "MIN", "role": "batter", "fd_points": 24.4, "game_status": "Final"},
            {"mlb_id": None, "full_name": "Ronald Acuna", "team": "ATL", "opponent": "NYM", "role": "batter", "fd_points": 31.2, "game_status": "Final"},
            {"mlb_id": 6004, "full_name": "Catcher Guy", "team": "ATL", "opponent": "NYM", "role": "batter", "fd_points": 9.0, "game_status": "Final"},
            {"mlb_id": 6005, "full_name": "Second Base", "team": "ATL", "opponent": "NYM", "role": "batter", "fd_points": 12.0, "game_status": "Final"},
            {"mlb_id": 6006, "full_name": "Short Stop", "team": "ATL", "opponent": "NYM", "role": "batter", "fd_points": 6.0, "game_status": "Final"},
            {"mlb_id": 6007, "full_name": "OF Two", "team": "NYM", "opponent": "ATL", "role": "batter", "fd_points": 3.0, "game_status": "Final"},
            {"mlb_id": 6008, "full_name": "OF Three", "team": "NYM", "opponent": "ATL", "role": "batter", "fd_points": 3.0, "game_status": "Final"},
            {"mlb_id": 6009, "full_name": "Suspended Bat", "team": "CHC", "opponent": "STL", "role": "batter", "fd_points": 0.0, "game_status": "Suspended"},
            {"mlb_id": 6010, "full_name": "Costly Fade Slugger", "team": "LAD", "opponent": "SD", "role": "batter", "fd_points": 44.5, "game_status": "Final"},
        ]
    ).to_csv(actuals_csv, index=False)

    # 1. Grade WITHOUT --history -> strict provenance wall: NO dollar P&L/ROI!
    rep = grade_mlb_slate(slate_date, actuals_csv=actuals_csv, db_path=db_path, out_dir=out_dir)
    assert rep.history_pnl is None
    assert abs(rep.best_score - (48.0 + 24.4 + 31.2 + 9.0 + 12.0 + 6.0 + 3.0 + 3.0)) < 1e-6
    assert rep.perfect_ceiling > rep.best_score  # HiGHS picks Costly Fade Slugger (44.5)!
    assert any("CHC@STL" in g for g in rep.pending_games)
    assert rep.costly_fades and rep.costly_fades[0]["player"] == "Costly Fade Slugger"
    assert rep.raw_bpp_rmse is not None and rep.market_anchored_rmse is not None

    # Verify Suspended Bat was NOT logged as a permanent 0.0 in slates.db actual_scores!
    db = SlateDatabase(db_path)
    act_db = db.fetch_actual_scores(slate_date)
    lu_db = db.fetch_lineup_results(slate_date)
    db.close()
    assert "B8" not in set(act_db["fd_player_id"].astype(str))
    assert len(act_db) == 9
    assert pd.isna(lu_db.iloc[0]["payout"])

    # Scoreboard & review must NOT claim dollar P&L without --history
    review_txt = Path(rep.review_md).read_text(encoding="utf-8")
    board_txt = Path(rep.scoreboard_md).read_text(encoding="utf-8")
    assert "Not reported" in review_txt
    assert "N/A (no --history)" in board_txt

    # 2. Grade WITH --history -> verified P&L reported & idempotent DB overwrite (no duplicate rows!)
    hist_csv = tmp_path / "fd_history.csv"
    pd.DataFrame([{"Entry Id": "9001", "Entry ($)": "$0.25", "Winnings ($)": "$1.50", "Position": "12"}]).to_csv(hist_csv, index=False)
    rep2 = grade_mlb_slate(slate_date, actuals_csv=actuals_csv, history_csv=hist_csv, db_path=db_path, out_dir=out_dir, refresh=True)
    assert rep2.history_pnl is not None
    assert abs(rep2.history_pnl["net_pnl_dollars"] - 1.25) < 1e-6
    db2 = SlateDatabase(db_path)
    assert len(db2.fetch_actual_scores(slate_date)) == 9  # Idempotent, no duplicate rows!
    assert len(db2.fetch_lineup_results(slate_date)) == 1
    assert float(db2.fetch_lineup_results(slate_date).iloc[0]["payout"]) == 1.50
    db2.close()


def test_grade_real_2026_backtest_slate_end_to_end(tmp_path: Path) -> None:
    # Build a real 2026-07-20 grading CSV + players CSV directly from backtest data and grade end-to-end
    bt = pd.read_csv(REPO_ROOT / "data" / "backtest" / "player_games_with_salaries.csv.gz")
    slate = bt[(bt["date"] == "2026-07-20") & (bt["salary_matched"] == True)].copy().reset_index(drop=True)
    slate["fd_player_id"] = slate["fd_player_id"].astype(str)
    slate["proj_fd_mean"] = pd.to_numeric(slate["proj_raw_bpp"], errors="coerce").fillna(0.0)
    slate["proj_market_anchored"] = pd.to_numeric(slate["proj_calibrated_config"], errors="coerce").fillna(slate["proj_fd_mean"])

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    slate.to_csv(out_dir / "players_2026-07-20.csv", index=False)

    # Pick 5 valid lineups from 2026-07-20
    p_row = slate[slate["player_type"] == "pitcher"].iloc[0]
    bats = slate[(slate["player_type"] != "pitcher") & (slate["team_code"] != p_row["opponent_code"])].head(12)
    rows = []
    for i in range(5):
        b8 = bats.iloc[i : i + 8]
        rows.append(
            {
                "entry_id": str(5000 + i), "contest_id": "C_BT", "contest_name": "BT Quarter", "entry_fee": 0.25, "sleeve": "quarter_150",
                "P": p_row["fd_player_id"], "C/1B": b8.iloc[0]["fd_player_id"], "2B": b8.iloc[1]["fd_player_id"],
                "3B": b8.iloc[2]["fd_player_id"], "SS": b8.iloc[3]["fd_player_id"], "OF1": b8.iloc[4]["fd_player_id"],
                "OF2": b8.iloc[5]["fd_player_id"], "OF3": b8.iloc[6]["fd_player_id"], "UTIL": b8.iloc[7]["fd_player_id"],
                "salary": int(p_row["salary"] + b8["salary"].sum()), "proj_mean": 120.0, "oos_ev": 1.1,
                "pitcher_id": p_row["fd_player_id"], "pitcher_name": p_row["full_name"], "primary_stack": "MIX",
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "fd_portfolio_for_grading_2026-07-20.csv", index=False)

    db_path = tmp_path / "slates_bt.db"
    rep = grade_mlb_slate("2026-07-20", backtest_date="2026-07-20", db_path=db_path, out_dir=out_dir)
    assert rep.n_entries == 5
    assert rep.best_score > 0.0
    assert rep.perfect_ceiling > 300.0  # Real 2026-07-20 exact ceiling is 374.2!
    assert rep.db_actual_rows_written >= 250
    assert rep.db_lineup_rows_written == 5
    assert rep.market_anchored_rmse is not None and rep.raw_bpp_rmse is not None
    assert Path(rep.review_md).exists()
    assert Path(rep.scoreboard_md).exists()
