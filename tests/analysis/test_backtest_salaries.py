"""Tests for 23-slate real-salary FanDuel CSV joining."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from slate_optimizer.analysis.backtest_salaries import (
    DEFAULT_PLAYER_GAMES_PATH,
    DEFAULT_SALARIES_DIR,
    discover_canonical_salary_files,
    join_backtest_salaries,
)


def test_discover_canonical_salary_files_selects_main_slate_and_latest_version() -> None:
    selected = discover_canonical_salary_files(DEFAULT_SALARIES_DIR)
    assert len(selected) == 23
    assert "2026-07-23" not in selected
    # Multi-slate dates must pick the 10-game main slate and latest -v2 file
    assert "132752" in selected["2026-07-25"].name
    assert selected["2026-08-01"].name.endswith("132923-players-list-v2.csv")
    assert selected["2026-08-10"].name.endswith("133179-players-list-v2.csv")


def test_join_backtest_salaries_achieves_high_starter_match_rate() -> None:
    pg = pd.read_csv(DEFAULT_PLAYER_GAMES_PATH, low_memory=False)
    res = join_backtest_salaries(pg, salaries_dir=DEFAULT_SALARIES_DIR)

    assert len(res.audit) == 23
    assert res.overall_match_rate >= 0.99
    assert (res.audit["match_rate"] >= 0.97).all()

    matched = res.joined[res.joined["salary_matched"]]
    assert (matched["salary"] >= 2000).all()
    assert (matched["roster_position"].astype(str).str.len() > 0).all()
    # Real FanDuel IDs should replace synthetic ids on matched rows
    assert not matched["fd_player_id"].astype(str).str.endswith("-b").any()
    assert not matched["fd_player_id"].astype(str).str.endswith("-p").any()


def test_join_backtest_salaries_resolves_alias_players() -> None:
    pg = pd.read_csv(DEFAULT_PLAYER_GAMES_PATH, low_memory=False)
    res = join_backtest_salaries(pg, salaries_dir=DEFAULT_SALARIES_DIR)
    enrique = res.joined[
        (res.joined["full_name"] == "Enrique Hernandez") & (res.joined["in_fd_slate"])
    ]
    assert not enrique.empty
    assert enrique["salary_matched"].all()
