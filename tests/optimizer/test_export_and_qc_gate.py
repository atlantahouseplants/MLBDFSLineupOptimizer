"""Tests for Phase 3 latest-start UTIL, stride dealing, positional FD export, QC gate, and deprecation."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from portfolio_qc_mlb import validate_portfolio_csv
from slate_optimizer.optimizer.export import (
    _lineup_to_row,
    deal_sleeve_lineups_stride,
    write_fanduel_template_positional,
)
from slate_optimizer.optimizer.solver import LineupResult


def _make_lineup_with_starts(start_util_late: int = 1320) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"fd_player_id": "P1", "full_name": "Ace P", "position": "P", "roster_position": "P", "player_type": "pitcher", "team_code": "NYY", "opponent_code": "BOS", "salary": 10000, "game_start_minutes": 1145, "bpp_innings": 6.0},
            {"fd_player_id": "C1", "full_name": "Catcher Early", "position": "C", "roster_position": "C/1B", "player_type": "batter", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "game_start_minutes": 1145},
            {"fd_player_id": "2B1", "full_name": "2B Early", "position": "2B", "roster_position": "2B", "player_type": "batter", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "game_start_minutes": 1145},
            {"fd_player_id": "3B1", "full_name": "3B Early", "position": "3B", "roster_position": "3B", "player_type": "batter", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "game_start_minutes": 1145},
            {"fd_player_id": "SS1", "full_name": "SS Sole Late", "position": "SS", "roster_position": "SS", "player_type": "batter", "team_code": "LAD", "opponent_code": "SDP", "salary": 3500, "game_start_minutes": 1330},
            {"fd_player_id": "OF1", "full_name": "OF Early 1", "position": "OF", "roster_position": "OF", "player_type": "batter", "team_code": "LAD", "opponent_code": "SDP", "salary": 3000, "game_start_minutes": 1150},
            {"fd_player_id": "OF2", "full_name": "OF Early 2", "position": "OF", "roster_position": "OF", "player_type": "batter", "team_code": "LAD", "opponent_code": "SDP", "salary": 3000, "game_start_minutes": 1150},
            {"fd_player_id": "OF3", "full_name": "OF Early 3", "position": "OF", "roster_position": "OF", "player_type": "batter", "team_code": "LAD", "opponent_code": "SDP", "salary": 3000, "game_start_minutes": 1150},
            {"fd_player_id": "OF4_LATE", "full_name": "OF Late Flex", "position": "OF", "roster_position": "OF", "player_type": "batter", "team_code": "SFG", "opponent_code": "ARI", "salary": 3200, "game_start_minutes": start_util_late},
        ]
    )


def test_latest_start_util_invariant_respects_positional_legality() -> None:
    df = _make_lineup_with_starts(start_util_late=1320)
    # SS1 starts at 1330 (latest overall) but is the ONLY SS-eligible hitter, so SS1 must stay in SS,
    # and OF4_LATE (1320, fourth OF) MUST occupy UTIL!
    slots = _lineup_to_row(df, enforce_latest_util=True)
    assert slots[0] == "P1"
    assert slots[4] == "SS1"
    assert slots[8] == "OF4_LATE"


def test_stride_dealer_balances_pitcher_stack_and_prevents_intracontest_dupes() -> None:
    lineups = []
    for i in range(12):
        p_id = f"P{i % 3}"
        tm = f"T{i % 2}"
        df = pd.DataFrame(
            [{"fd_player_id": p_id, "player_type": "pitcher", "team_code": "TP", "salary": 9000, "proj_fd_mean": 35.0}]
            + [
                {"fd_player_id": f"B_{i}_{k}", "player_type": "batter", "team_code": tm if k < 4 else f"O{k}", "salary": 3000, "proj_fd_mean": 10.0}
                for k in range(8)
            ]
        )
        lineups.append(LineupResult(dataframe=df, total_salary=33000, total_projection=115.0 + i * 0.1))

    # Full unique deal across 2 contests (6 each)
    dealt = deal_sleeve_lineups_stride(lineups, {"C1": 6, "C2": 6}, allow_repeat_across_contests=False)
    assert len(dealt["C1"]) == 6 and len(dealt["C2"]) == 6
    assert len(set(dealt["C1"])) == 6 and len(set(dealt["C2"])) == 6
    assert set(dealt["C1"]).isdisjoint(set(dealt["C2"]))

    # Small-slate controlled cross-contest repeat (10 entries each, only 12 unique lineups)
    dealt_small = deal_sleeve_lineups_stride(lineups, {"C1": 10, "C2": 10}, allow_repeat_across_contests=True)
    assert len(dealt_small["C1"]) == 10 and len(dealt_small["C2"]) == 10
    assert len(set(dealt_small["C1"])) == 10  # Zero intra-contest dupes!
    assert len(set(dealt_small["C2"])) == 10  # Zero intra-contest dupes!


def test_positional_template_writer_preserves_mar26_header_and_right_ref_columns(tmp_path: Path) -> None:
    mar26 = REPO_ROOT / "tests" / "fixtures" / "FanDuel-MLB-2026-03-26-127566-entries-upload-template.csv"
    out_csv = tmp_path / "mar26_test_out.csv"

    # Fill 2 rows in first contest and verify byte-identical header + right-side reference cols on all 1,216 rows
    dummy_slots = ["127566-119340:Tarik Skubal"] + [f"slot_{i}" for i in range(8)]
    filled, total = write_fanduel_template_positional(
        mar26,
        out_csv,
        {"127566-279197667": [dummy_slots, dummy_slots]},
    )
    assert filled == 2
    assert total == 300

    with open(mar26, newline="", encoding="utf-8-sig") as f1, open(out_csv, newline="", encoding="utf-8-sig") as f2:
        r_src = list(csv.reader(f1))
        r_out = list(csv.reader(f2))

    assert len(r_src) == len(r_out)
    assert r_src[0] == r_out[0]
    assert r_out[0][4:13] == ["P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL"]
    for src_row, out_row in zip(r_src[1:], r_out[1:]):
        assert src_row[13:] == out_row[13:]
    assert r_out[1][4:13] == dummy_slots


def test_portfolio_qc_gate_passes_valid_and_rejects_injected_violations(tmp_path: Path) -> None:
    players = _make_lineup_with_starts(start_util_late=1320)
    valid_slots = _lineup_to_row(players, enforce_latest_util=True)

    valid_csv = tmp_path / "valid.csv"
    with open(valid_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["entry_id", "contest_id", "contest_name", "entry_fee", "P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL"])
        w.writerow(["1001", "C1", "Test GPP", "0.25"] + valid_slots)

    rep_ok = validate_portfolio_csv(valid_csv, players_df=players)
    assert rep_ok.passed is True
    assert rep_ok.hard_violations == []

    # Inject TWO violations: (a) swap OF1 (early 1150) into UTIL breaking latest-start UTIL, (b) intra-contest duplicate!
    bad_slots = list(valid_slots)
    of1_pos = bad_slots.index("OF1")
    bad_slots[of1_pos], bad_slots[8] = bad_slots[8], bad_slots[of1_pos]
    bad_csv = tmp_path / "bad.csv"
    with open(bad_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["entry_id", "contest_id", "contest_name", "entry_fee", "P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL"])
        w.writerow(["1001", "C1", "Test GPP", "0.25"] + bad_slots)
        w.writerow(["1002", "C1", "Test GPP", "0.25"] + bad_slots)

    rep_bad = validate_portfolio_csv(bad_csv, players_df=players)
    assert rep_bad.passed is False
    joined = "\n".join(rep_bad.hard_violations)
    assert "latest-start UTIL" in joined
    assert "intra-contest duplicate" in joined


def test_deprecated_build_dual_contest_exits_nonzero_with_migration_notice() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_dual_contest.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "run_mlb_slate.py" in proc.stderr
