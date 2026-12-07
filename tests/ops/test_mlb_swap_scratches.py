"""Tests for Phase 4 frozen-card surgical late-swapper (scripts/mlb_swap_scratches.py)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mlb_swap_scratches import swap_scratches_on_card


def _build_two_window_slate() -> pd.DataFrame:
    # Early window: 7:05 PM ET (1145 min) -> NYY@BOS, PHI@NYM
    # Late West Coast window: 10:10 PM ET (1330 min) -> LAD@SD
    rows = [
        # Pitchers
        {"fd_player_id": "P_NYY", "full_name": "Carlos Rodon", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "NYY", "opponent_code": "BOS", "salary": 9200, "proj_fd_mean": 36.0, "bpp_innings": 6.0, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "P_LAD", "full_name": "Tyler Glasnow", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "LAD", "opponent_code": "SD", "salary": 9800, "proj_fd_mean": 40.0, "bpp_innings": 6.2, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "P_PHI", "full_name": "Zack Wheeler", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "PHI", "opponent_code": "NYM", "salary": 9500, "proj_fd_mean": 39.0, "bpp_innings": 6.1, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        # Early batters (1145 min)
        {"fd_player_id": "C_NYY", "full_name": "Austin Wells", "player_type": "batter", "position": "C", "roster_position": "C/1B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "proj_fd_mean": 9.5, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "2B_NYY", "full_name": "Gleyber Torres", "player_type": "batter", "position": "2B", "roster_position": "2B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3100, "proj_fd_mean": 10.0, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "3B_NYY", "full_name": "Jazz Chisholm", "player_type": "batter", "position": "3B", "roster_position": "3B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3400, "proj_fd_mean": 11.2, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "SS_NYY", "full_name": "Anthony Volpe", "player_type": "batter", "position": "SS", "roster_position": "SS", "team_code": "NYY", "opponent_code": "BOS", "salary": 3100, "proj_fd_mean": 9.8, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "OF_PHI1", "full_name": "Kyle Schwarber", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "PHI", "opponent_code": "NYM", "salary": 3800, "proj_fd_mean": 12.2, "game_start_minutes": 1145, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        # Late West Coast LAD@SD batters (1330 min)
        {"fd_player_id": "OF_LAD1", "full_name": "Teoscar Hernandez", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3600, "proj_fd_mean": 11.8, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "OF_LAD2", "full_name": "Scratched Dodger", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3200, "proj_fd_mean": 10.4, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": False, "weather_flag": "GREEN"},
        {"fd_player_id": "OF_LAD3_SUB", "full_name": "Andy Pages", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.2, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "OF_SD_BIG", "full_name": "Fernando Tatis", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "SD", "opponent_code": "LAD", "salary": 3100, "proj_fd_mean": 11.4, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "UTIL_LAD", "full_name": "Shohei Ohtani", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 2400, "proj_fd_mean": 13.5, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        {"fd_player_id": "UTIL_SD_UP", "full_name": "Jackson Merrill", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "SD", "opponent_code": "LAD", "salary": 2400, "proj_fd_mean": 15.8, "game_start_minutes": 1330, "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
    ]
    return pd.DataFrame(rows)


def _write_mock_fd_template(path: Path, entry_rows: list[list[str]]) -> None:
    header = ["entry_id", "contest_id", "contest_name", "entry_fee", "P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL", "", "Instructions"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i, er in enumerate(entry_rows):
            w.writerow(er + ["", f"RIGHT_SIDE_REF_ROW_{i}"])
        w.writerow(["", "", "", "", "", "", "", "", "", "", "", "", "", "", "TRAILING_REF_ROW"])


def test_postlock_west_coast_scratch_preserves_locked_slots_stack_and_no_churn(tmp_path: Path) -> None:
    players = _build_two_window_slate()
    src = tmp_path / "frozen_card.csv"
    dst = tmp_path / "swapped_card.csv"

    # Entry 1: completely healthy (OF_LAD3_SUB in OF3, UTIL_LAD in UTIL) -> must NOT churn by default!
    e1 = ["1001", "C1", "$10K Pinch Hit", "0.25", "P_NYY", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_PHI1", "OF_LAD1", "OF_LAD3_SUB", "UTIL_LAD"]
    # Entry 2: late-scratched West Coast OF_LAD2 in OF3 (early 7:05 PM slots P_NYY..OF_PHI1 are LOCKED at 21:00 ET!)
    e2 = ["1002", "C1", "$10K Pinch Hit", "0.25", "P_NYY", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_PHI1", "OF_LAD1", "OF_LAD2", "UTIL_LAD"]
    _write_mock_fd_template(src, [e1, e2])

    # Refuses in-place overwrite of frozen card
    with pytest.raises(ValueError, match="overwrite"):
        swap_scratches_on_card(src, src, players, now_str="21:00")

    res = swap_scratches_on_card(src, dst, players, now_str="21:00")
    assert res.qc_passed is True
    assert res.qc_violations == []
    assert res.entries_total == 2
    assert res.entries_unchanged == 1  # Entry 1 untouched (no churn on healthy unlocked bats!)
    assert res.entries_swapped == 1    # Entry 2 fixed!

    with open(src, newline="", encoding="utf-8") as f1, open(dst, newline="", encoding="utf-8") as f2:
        r_src = list(csv.reader(f1))
        r_dst = list(csv.reader(f2))

    # Positional integrity: exact header (OF,OF,OF) and right-side cols[13:] byte-for-byte identical
    assert r_src[0] == r_dst[0]
    assert len(r_src) == len(r_dst)
    for rs, rd in zip(r_src[1:], r_dst[1:]):
        assert rs[13:] == rd[13:]

    # Entry 1 completely identical (zero churn)
    assert r_dst[1][4:13] == e1[4:13]
    # Entry 2 locked 7:05 PM slots (cols 4..9 -> P, C/1B, 2B, 3B, SS, OF1) 100% immutable!
    assert r_dst[2][4:10] == e2[4:10]
    # Scratched OF_LAD2 replaced cleanly, zero intra-contest duplicates with Entry 1, latest-start UTIL preserved!
    assert "OF_LAD2" not in r_dst[2][4:13]
    assert frozenset(r_dst[2][4:13]) != frozenset(r_dst[1][4:13])

    # Opt-in --reopt-ev-threshold explicitly unlocks upgrading healthy UTIL_LAD (13.5) -> UTIL_SD_UP (15.8, +2.3 gain)
    # AND must NOT collide with another entry in the same contest!
    e3_already_upgraded = ["1003", "C1", "$10K Pinch Hit", "0.25", "P_NYY", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_PHI1", "OF_LAD1", "OF_LAD3_SUB", "UTIL_SD_UP"]
    src_reopt = tmp_path / "frozen_reopt.csv"
    _write_mock_fd_template(src_reopt, [e1, e3_already_upgraded])
    dst_reopt = tmp_path / "reopt_card.csv"
    res_reopt = swap_scratches_on_card(src_reopt, dst_reopt, players, now_str="21:00", reopt_ev_threshold=2.0)
    assert res_reopt.qc_passed is True
    assert res_reopt.qc_violations == []

    # Post-lock locked-UTIL immutability: early 7:05 PM OF_PHI1 is already locked in UTIL at 21:00 ET,
    # while late 10:10 PM OF_LAD2 is scratched in OF2 -> locked UTIL stays intact AND QC gate passes!
    e_locked_util = ["1004", "C1", "$10K Pinch Hit", "0.25", "P_NYY", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_LAD1", "OF_LAD2", "UTIL_LAD", "OF_PHI1"]
    src_lu = tmp_path / "frozen_locked_util.csv"
    dst_lu = tmp_path / "swapped_locked_util.csv"
    _write_mock_fd_template(src_lu, [e_locked_util])
    res_lu = swap_scratches_on_card(src_lu, dst_lu, players, now_str="21:00")
    assert res_lu.qc_passed is True
    assert res_lu.qc_violations == []
    with open(dst_lu, newline="", encoding="utf-8") as fh:
        lu_rows = list(csv.reader(fh))
    assert lu_rows[1][12] == "OF_PHI1"  # Locked early UTIL preserved!
    assert "OF_LAD2" not in lu_rows[1][4:13]


def test_prelock_ppd_pitcher_triggers_sleeve_pool_repair(tmp_path: Path) -> None:
    players = _build_two_window_slate()
    # Mark P_PHI game (PHI@NYM) as RED_PPD pre-lock!
    players.loc[players["team_code"] == "PHI", "weather_flag"] = "RED_PPD"
    players.loc[players["team_code"] == "PHI", "weather_excluded"] = True

    src = tmp_path / "frozen_prelock.csv"
    dst = tmp_path / "repaired_prelock.csv"
    e1 = ["2001", "C1", "$10K Pinch Hit", "0.25", "P_PHI", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_PHI1", "OF_LAD1", "OF_LAD3_SUB", "UTIL_LAD"]
    _write_mock_fd_template(src, [e1])

    backup_pool = {
        "quarter_150": [
            ["P_NYY", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_LAD1", "OF_LAD3_SUB", "OF_SD_BIG", "UTIL_LAD"],
        ]
    }
    res = swap_scratches_on_card(src, dst, players, now_str=None, pool_lineups=backup_pool)
    assert res.qc_passed is True
    assert res.pool_repairs == 1

    with open(dst, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert "P_PHI" not in rows[1][4:13]
    assert "OF_PHI1" not in rows[1][4:13]
    assert rows[1][4] == "P_NYY"
