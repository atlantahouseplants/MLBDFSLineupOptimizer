"""Sprint 1 Workstream 2 ops regression tests: UTC lock immutability, midnight ET, fail-closed, grading sync, doubleheader grading."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from grade_mlb_slate import grade_mlb_slate
from mlb_swap_scratches import _is_player_locked, parse_now_cutoff, swap_scratches_on_card


def _write_card(path: Path, entries: list[list[str]]) -> None:
    header = ["entry_id", "contest_id", "contest_name", "entry_fee", "P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL", "", "Ref"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i, row in enumerate(entries):
            w.writerow(row + ["", f"REF_{i}"])


def test_utc_lock_immutability_midnight_et_and_fail_closed() -> None:
    # 2027-07-21T04:05:00Z is 00:05 AM ET the next morning (after midnight ET!).
    # Under broken ET-minute wraparound (0*60+5 = 5), a 10:10 PM ET game (1330 min) looked UNLOCKED!
    now_utc, now_et = parse_now_cutoff("2027-07-21T04:05:00Z")
    assert now_utc is not None
    assert now_et is None

    west_coast_rec = {
        "game_start_utc": "2027-07-21T02:10:00Z",  # 10:10 PM ET on July 20
        "game_start_minutes": 1330,
    }
    assert _is_player_locked(west_coast_rec, now_utc, now_et) is True

    # Before first pitch in UTC -> unlocked
    before_utc, before_et = parse_now_cutoff("2027-07-21T01:30:00Z")  # 9:30 PM ET
    assert _is_player_locked(west_coast_rec, before_utc, before_et) is False

    # Fail-closed: missing start timestamp when --now is set MUST be locked=True!
    missing_ts_rec = {"game_start_utc": "", "game_start_time": "", "game_start_minutes": None}
    assert _is_player_locked(missing_ts_rec, before_utc, before_et) is True

    hhmm_utc, hhmm_et = parse_now_cutoff("19:30")
    assert _is_player_locked(missing_ts_rec, hhmm_utc, hhmm_et) is True


def test_late_swap_commit_grading_archives_prev_and_syncs_manifest_atomically(tmp_path: Path) -> None:
    players = pd.DataFrame(
        [
            {"fd_player_id": "P_NYY", "full_name": "Carlos Rodon", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "NYY", "opponent_code": "BOS", "salary": 9200, "proj_fd_mean": 36.0, "bpp_innings": 6.0, "game_start_utc": "2027-07-20T23:05:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "C_NYY", "full_name": "Austin Wells", "player_type": "batter", "position": "C", "roster_position": "C/1B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "proj_fd_mean": 9.5, "game_start_utc": "2027-07-20T23:05:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "2B_NYY", "full_name": "Gleyber Torres", "player_type": "batter", "position": "2B", "roster_position": "2B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3100, "proj_fd_mean": 10.0, "game_start_utc": "2027-07-20T23:05:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "3B_NYY", "full_name": "Jazz Chisholm", "player_type": "batter", "position": "3B", "roster_position": "3B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3400, "proj_fd_mean": 11.2, "game_start_utc": "2027-07-20T23:05:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "SS_NYY", "full_name": "Anthony Volpe", "player_type": "batter", "position": "SS", "roster_position": "SS", "team_code": "NYY", "opponent_code": "BOS", "salary": 3100, "proj_fd_mean": 9.8, "game_start_utc": "2027-07-20T23:05:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "OF_PHI1", "full_name": "Kyle Schwarber", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "PHI", "opponent_code": "NYM", "salary": 3800, "proj_fd_mean": 12.2, "game_start_utc": "2027-07-20T23:05:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "OF_LAD1", "full_name": "Teoscar Hernandez", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3600, "proj_fd_mean": 11.8, "game_start_utc": "2027-07-21T02:10:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "OF_LAD_SCRATCH", "full_name": "Scratched Dodger", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3200, "proj_fd_mean": 10.4, "game_start_utc": "2027-07-21T02:10:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": False, "weather_flag": "GREEN"},
            {"fd_player_id": "OF_LAD_SUB", "full_name": "Andy Pages", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.2, "game_start_utc": "2027-07-21T02:10:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
            {"fd_player_id": "UTIL_LAD", "full_name": "Shohei Ohtani", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 2400, "proj_fd_mean": 13.5, "game_start_utc": "2027-07-21T02:10:00Z", "lineup_status": "POSTED", "is_confirmed_lineup": True, "weather_flag": "GREEN"},
        ]
    )

    src = tmp_path / "frozen.csv"
    dst = tmp_path / "swapped.csv"
    grading_csv = tmp_path / "fd_portfolio_for_grading_2027-07-20.csv"
    e1 = ["1001", "C1", "Quarter 150", "0.25", "P_NYY", "C_NYY", "2B_NYY", "3B_NYY", "SS_NYY", "OF_PHI1", "OF_LAD1", "OF_LAD_SCRATCH", "UTIL_LAD"]
    _write_card(src, [e1])

    # Pre-existing grading manifest before swap
    pd.DataFrame(
        [
            {
                "entry_id": "1001", "contest_id": "C1", "contest_name": "Quarter 150", "entry_fee": 0.25, "sleeve": "quarter_150",
                "P": "P_NYY", "C/1B": "C_NYY", "2B": "2B_NYY", "3B": "3B_NYY", "SS": "SS_NYY",
                "OF1": "OF_PHI1", "OF2": "OF_LAD1", "OF3": "OF_LAD_SCRATCH", "UTIL": "UTIL_LAD",
                "salary": 34800, "proj_mean": 122.4, "oos_ev": 1.18, "pitcher_id": "P_NYY", "pitcher_name": "Carlos Rodon", "primary_stack": "NYYx4",
            }
        ]
    ).to_csv(grading_csv, index=False)

    # Dry-run must NOT touch grading_csv or create .prev.csv
    res_dry = swap_scratches_on_card(
        src,
        tmp_path / "dry.csv",
        players,
        now_str="2027-07-21T00:30:00Z",  # 8:30 PM ET (early locked, West Coast unlocked)
        commit_grading=True,
        grading_csv=grading_csv,
        dry_run=True,
    )
    assert res_dry.qc_passed is True
    assert res_dry.grading_synced is False
    assert not (tmp_path / "fd_portfolio_for_grading_2027-07-20.prev.csv").exists()
    assert pd.read_csv(grading_csv).iloc[0]["OF3"] == "OF_LAD_SCRATCH"

    # Committed swap archives .prev.csv and atomically syncs grading_csv
    res = swap_scratches_on_card(
        src,
        dst,
        players,
        now_str="2027-07-21T00:30:00Z",
        commit_grading=True,
        grading_csv=grading_csv,
        dry_run=False,
    )
    assert res.qc_passed is True
    assert res.grading_synced is True
    prev_path = tmp_path / "fd_portfolio_for_grading_2027-07-20.prev.csv"
    assert prev_path.exists()
    assert pd.read_csv(prev_path).iloc[0]["OF3"] == "OF_LAD_SCRATCH"
    synced_df = pd.read_csv(grading_csv)
    assert synced_df.iloc[0]["OF3"] == "OF_LAD_SUB"
    assert synced_df.iloc[0]["sleeve"] == "quarter_150"
    assert float(synced_df.iloc[0]["oos_ev"]) == pytest.approx(1.18)


def test_doubleheader_grading_keys_by_game_pk_and_mlb_id(tmp_path: Path) -> None:
    slate_date = "2027-07-22"
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    db_path = tmp_path / "slates.db"

    # Night main slate has Game 2 (game_pk=746002) of a NYY@BOS doubleheader!
    # Game 1 (game_pk=746001) was played in the afternoon (or suspended in Game 1).
    players = pd.DataFrame(
        [
            {"fd_player_id": "P1", "mlb_id": 543037, "game_pk": 746002, "full_name": "Gerrit Cole", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "NYY", "opponent_code": "BOS", "salary": 10000, "proj_fd_mean": 40.0, "proj_market_anchored": 40.0},
            {"fd_player_id": "B1", "mlb_id": 592450, "game_pk": 746002, "full_name": "Aaron Judge", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "NYY", "opponent_code": "BOS", "salary": 4500, "proj_fd_mean": 14.0, "proj_market_anchored": 14.0},
            {"fd_player_id": "B2", "mlb_id": 600002, "game_pk": 746002, "full_name": "H2", "player_type": "batter", "position": "C", "roster_position": "C/1B", "team_code": "NYY", "opponent_code": "BOS", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
            {"fd_player_id": "B3", "mlb_id": 600003, "game_pk": 746002, "full_name": "H3", "player_type": "batter", "position": "2B", "roster_position": "2B", "team_code": "NYY", "opponent_code": "BOS", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
            {"fd_player_id": "B4", "mlb_id": 600004, "game_pk": 746002, "full_name": "H4", "player_type": "batter", "position": "3B", "roster_position": "3B", "team_code": "NYY", "opponent_code": "BOS", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
            {"fd_player_id": "B5", "mlb_id": 600005, "game_pk": 746010, "full_name": "H5", "player_type": "batter", "position": "SS", "roster_position": "SS", "team_code": "LAD", "opponent_code": "SD", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
            {"fd_player_id": "B6", "mlb_id": 600006, "game_pk": 746010, "full_name": "H6", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
            {"fd_player_id": "B7", "mlb_id": 600007, "game_pk": 746010, "full_name": "H7", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
            {"fd_player_id": "B8", "mlb_id": 600008, "game_pk": 746010, "full_name": "H8", "player_type": "batter", "position": "1B", "roster_position": "C/1B", "team_code": "LAD", "opponent_code": "SD", "salary": 2800, "proj_fd_mean": 8.0, "proj_market_anchored": 8.0},
        ]
    )
    players.to_csv(out_dir / f"players_{slate_date}.csv", index=False)

    pd.DataFrame(
        [
            {
                "entry_id": "7001", "contest_id": "C1", "contest_name": "Quarter 150", "entry_fee": 0.25, "sleeve": "quarter_150",
                "P": "P1", "C/1B": "B2", "2B": "B3", "3B": "B4", "SS": "B5", "OF1": "B1", "OF2": "B6", "OF3": "B7", "UTIL": "B8",
                "salary": 34100, "proj_mean": 110.0, "oos_ev": 1.15, "pitcher_id": "P1", "pitcher_name": "Gerrit Cole", "primary_stack": "NYYx4",
            }
        ]
    ).to_csv(out_dir / f"fd_portfolio_for_grading_{slate_date}.csv", index=False)

    # Box scores contain BOTH Game 1 (746001) and Game 2 (746002):
    #   - Judge scored 3.0 in Game 1 (listed AFTER Game 2 to prove ordering doesn't overwrite!) and 31.2 in Game 2!
    #   - Game 1 also has a Suspended row for NYY@BOS that must NOT suppress Game 2 (746002)!
    actuals_csv = tmp_path / "actuals_dh.csv"
    pd.DataFrame(
        [
            {"game_pk": 746002, "mlb_id": 543037, "full_name": "Gerrit Cole", "team": "NYY", "opponent": "BOS", "role": "pitcher", "fd_points": 45.0, "game_status": "Final"},
            {"game_pk": 746002, "mlb_id": 592450, "full_name": "Aaron Judge", "team": "NYY", "opponent": "BOS", "role": "batter", "fd_points": 31.2, "game_status": "Final"},
            {"game_pk": 746001, "mlb_id": 592450, "full_name": "Aaron Judge", "team": "NYY", "opponent": "BOS", "role": "batter", "fd_points": 3.0, "game_status": "Final"},
            {"game_pk": 746001, "mlb_id": 999999, "full_name": "Game1 Rain Guy", "team": "NYY", "opponent": "BOS", "role": "batter", "fd_points": 0.0, "game_status": "Suspended"},
            {"game_pk": 746002, "mlb_id": 600002, "full_name": "H2", "team": "NYY", "opponent": "BOS", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
            {"game_pk": 746002, "mlb_id": 600003, "full_name": "H3", "team": "NYY", "opponent": "BOS", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
            {"game_pk": 746002, "mlb_id": 600004, "full_name": "H4", "team": "NYY", "opponent": "BOS", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
            {"game_pk": 746010, "mlb_id": 600005, "full_name": "H5", "team": "LAD", "opponent": "SD", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
            {"game_pk": 746010, "mlb_id": 600006, "full_name": "H6", "team": "LAD", "opponent": "SD", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
            {"game_pk": 746010, "mlb_id": 600007, "full_name": "H7", "team": "LAD", "opponent": "SD", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
            {"game_pk": 746010, "mlb_id": 600008, "full_name": "H8", "team": "LAD", "opponent": "SD", "role": "batter", "fd_points": 10.0, "game_status": "Final"},
        ]
    ).to_csv(actuals_csv, index=False)

    rep = grade_mlb_slate(slate_date, actuals_csv=actuals_csv, db_path=db_path, out_dir=out_dir)
    # Must score Game 2 Judge (31.2) + Cole (45.0) + 7x10.0 = 146.2 (NOT Game 1 3.0 and NOT skipped due to Game 1 Suspended!)
    assert rep.best_score == pytest.approx(146.2, abs=1e-6)
    assert rep.db_actual_rows_written == 9
