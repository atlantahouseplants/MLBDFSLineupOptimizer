"""Tests for Phase 3 stances_YYYY-MM-DD.csv and weather_flags_YYYY-MM-DD.csv contracts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from slate_optimizer.optimizer.stances import (
    apply_stances_to_dataset,
    apply_weather_flags_to_dataset,
    load_stances_csv,
    load_weather_flags_csv,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"fd_player_id": "P1", "full_name": "Tarik Skubal", "player_type": "pitcher", "team_code": "DET", "opponent_code": "CLE", "salary": 10500, "proj_fd_mean": 41.0},
            {"fd_player_id": "P2", "full_name": "Zack Wheeler", "player_type": "pitcher", "team_code": "PHI", "opponent_code": "NYM", "salary": 10200, "proj_fd_mean": 39.0},
            {"fd_player_id": "B1", "full_name": "José Ramírez", "player_type": "batter", "team_code": "CLE", "opponent_code": "DET", "salary": 4200, "proj_fd_mean": 12.0},
            {"fd_player_id": "B2", "full_name": "Bryce Harper", "player_type": "batter", "team_code": "PHI", "opponent_code": "NYM", "salary": 4100, "proj_fd_mean": 12.5},
            {"fd_player_id": "B3", "full_name": "Francisco Lindor", "player_type": "batter", "team_code": "NYM", "opponent_code": "PHI", "salary": 3900, "proj_fd_mean": 11.2},
            {"fd_player_id": "B4", "full_name": "Aaron Judge", "player_type": "batter", "team_code": "NYY", "opponent_code": "BOS", "salary": 4700, "proj_fd_mean": 14.5},
        ]
    )


def test_stances_csv_load_ban_floor_cap_and_validation(tmp_path: Path) -> None:
    stances_path = tmp_path / "stances_2027-05-01.csv"
    stances_path.write_text(
        "\n".join(
            [
                "Name,MinPct,MaxPct,Reason",
                "Tarik Skubal,20%,40%,Ace leverage core",
                "Jose Ramirez,0,0,Hard fade vs Skubal",
                "Aaron Judge,0.10,0.35,Power floor",
                "Bryce Harper,0.5%,1%,Sub-1-percent cap test",
                "Unknown Player,0,20,Not on slate",
            ]
        ),
        encoding="utf-8",
    )
    rules = load_stances_csv(stances_path)
    assert len(rules) == 5
    df, matched, unmatched = apply_stances_to_dataset(_sample_df(), rules)

    assert set(matched.keys()) == {"P1", "B1", "B2", "B4"}
    assert unmatched == ["Unknown Player"]
    assert bool(df.loc[df["fd_player_id"] == "B1", "stance_banned"].iloc[0]) is True
    assert float(df.loc[df["fd_player_id"] == "P1", "stance_min_exposure"].iloc[0]) == pytest.approx(0.20)
    assert float(df.loc[df["fd_player_id"] == "P1", "stance_max_exposure"].iloc[0]) == pytest.approx(0.40)
    assert float(df.loc[df["fd_player_id"] == "B4", "stance_min_exposure"].iloc[0]) == pytest.approx(0.10)
    # Explicit "%" with value <= 1 must divide by 100 ("1%" -> 0.01, "0.5%" -> 0.005, never 1.0/0.5!)
    assert float(df.loc[df["fd_player_id"] == "B2", "stance_min_exposure"].iloc[0]) == pytest.approx(0.005)
    assert float(df.loc[df["fd_player_id"] == "B2", "stance_max_exposure"].iloc[0]) == pytest.approx(0.01)

    bad_path = tmp_path / "stances_bad.csv"
    bad_path.write_text("Name,MinPct,MaxPct,Reason\nAaron Judge,50,20,Impossible\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MinPct"):
        load_stances_csv(bad_path)


def test_weather_flags_red_ppd_and_yellow_delay_sp_protection(tmp_path: Path) -> None:
    wf_path = tmp_path / "weather_flags_2027-05-01.csv"
    wf_path.write_text(
        "\n".join(
            [
                "Game,Flag,Reason",
                "PHI@NYM,YELLOW_DELAY,45m mid-game storm cell",
                "NYY@BOS,RED_PPD,Washout rainout",
                "DET@CLE,GREEN,Clear skies",
            ]
        ),
        encoding="utf-8",
    )
    rules = load_weather_flags_csv(wf_path)
    df, summary = apply_weather_flags_to_dataset(_sample_df(), rules)

    assert summary["red_ppd_excluded"] == 1
    assert summary["yellow_delay_sp_excluded"] == 1
    assert summary["yellow_delay_hitters"] == 2

    # RED_PPD excludes all players in NYY@BOS
    assert bool(df.loc[df["fd_player_id"] == "B4", "weather_excluded"].iloc[0]) is True
    # YELLOW_DELAY excludes Starting Pitcher Zack Wheeler but keeps Harper & Lindor eligible with tag
    assert bool(df.loc[df["fd_player_id"] == "P2", "weather_excluded"].iloc[0]) is True
    assert bool(df.loc[df["fd_player_id"] == "B2", "weather_excluded"].iloc[0]) is False
    assert str(df.loc[df["fd_player_id"] == "B2", "weather_flag"].iloc[0]) == "YELLOW_DELAY"
    # GREEN game untouched
    assert bool(df.loc[df["fd_player_id"] == "P1", "weather_excluded"].iloc[0]) is False
