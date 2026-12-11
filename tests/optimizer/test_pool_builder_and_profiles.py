"""Tests for Phase 3 slate-size profiles, template book parsing, and stratified HiGHS pool builder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from slate_optimizer.optimizer.export import validate_fanduel_lineups
from slate_optimizer.optimizer.pool_builder import build_stratified_candidate_pool
from slate_optimizer.optimizer.slate_profiles import classify_slate_size, parse_template_book
from slate_optimizer.optimizer.stances import (
    StanceRule,
    WeatherFlagRule,
    apply_stances_to_dataset,
    apply_weather_flags_to_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_slate_with_hazards(n_games: int = 5) -> pd.DataFrame:
    rows = []
    pos_cycle = ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B/OF"]
    teams = [f"T{i:02d}" for i in range(n_games * 2)]
    for g in range(n_games):
        ta, tb = teams[2 * g], teams[2 * g + 1]
        # Give team T08/T09 a dead 3.1-run offense to test contrarian implied-total floor
        tot_a = 3.1 if ta == "T08" else (5.2 - g * 0.25)
        tot_b = 3.1 if tb == "T09" else (4.8 - g * 0.20)
        for tm, opp, t_tot in ((ta, tb, tot_a), (tb, ta, tot_b)):
            rows.append(
                {
                    "fd_player_id": f"P_{tm}",
                    "full_name": f"Starter {tm}",
                    "player_type": "pitcher",
                    "position": "P",
                    "roster_position": "P",
                    "team_code": tm,
                    "opponent_code": opp,
                    "salary": 8000 + (g % 3) * 800,
                    "proj_fd_mean": 33.0 + (g % 3) * 2.5,
                    "proj_market_anchored": 33.5 + (g % 3) * 2.0,
                    "proj_fd_ownership": 0.10,
                    "vegas_team_total": t_tot,
                    "vegas_game_total": tot_a + tot_b,
                    "bpp_innings": 5.8,
                }
            )
            for bi, pos in enumerate(pos_cycle):
                sal = 2500 + (bi % 4) * 500
                alpha_tm = chr(ord("A") + (2 * g if tm == ta else 2 * g + 1))
                alpha_bat = chr(ord("A") + bi)
                rows.append(
                    {
                        "fd_player_id": f"B_{tm}_{bi}",
                        "full_name": f"Player {alpha_tm}{alpha_bat}",
                        "player_type": "batter",
                        "position": pos.split("/")[0],
                        "roster_position": pos,
                        "team_code": tm,
                        "opponent_code": opp,
                        "salary": sal,
                        "proj_fd_mean": (7.5 if t_tot < 3.5 else 10.5) + (bi % 4) * 0.6,
                        "proj_market_anchored": (7.5 if t_tot < 3.5 else 10.7) + (bi % 4) * 0.5,
                        "proj_fd_ownership": 0.02 if t_tot < 3.5 else 0.11,
                        "vegas_team_total": t_tot,
                        "vegas_game_total": tot_a + tot_b,
                        "bpp_innings": np.nan,
                    }
                )
    # Inject a true opener (<2.5 IP) with deceptively high salary/proj
    rows.append(
        {
            "fd_player_id": "P_OPENER_BAD",
            "full_name": "True Opener",
            "player_type": "pitcher",
            "position": "P",
            "roster_position": "P",
            "team_code": "T00",
            "opponent_code": "T01",
            "salary": 7500,
            "proj_fd_mean": 45.0,
            "proj_market_anchored": 45.0,
            "proj_fd_ownership": 0.15,
            "vegas_team_total": 5.0,
            "vegas_game_total": 9.8,
            "bpp_innings": 1.9,
        }
    )
    return pd.DataFrame(rows)


def test_slate_size_profiles_and_mar26_template_book() -> None:
    assert classify_slate_size(3).name == "small_2_4"
    assert classify_slate_size(6).name == "mid_5_8"
    assert classify_slate_size(12).name == "full_9_15"
    assert classify_slate_size(3).allow_cross_contest_repeat is True
    assert classify_slate_size(12).allow_cross_contest_repeat is False

    mar26 = REPO_ROOT / "tests" / "fixtures" / "FanDuel-MLB-2026-03-26-127566-entries-upload-template.csv"
    assert mar26.exists()
    buckets, total = parse_template_book(mar26)
    assert total == 300
    assert len(buckets) == 2
    assert {b.sleeve_tier for b in buckets} == {"nickel_150", "quarter_150"}
    assert all(b.n_entries == 150 for b in buckets)


def test_stratified_highs_pool_enforces_bans_openers_weather_and_total_floor() -> None:
    df = _synthetic_slate_with_hazards(n_games=6)
    # Hard-ban B_T00_0 via stance, YELLOW_DELAY on T02@T03 (protects SPs), RED_PPD on T06@T07
    # (6 games minus 1 RED_PPD = 5 active games -> mid_5_8 profile with >= 4.0 implied-total floor)
    df, matched, _ = apply_stances_to_dataset(
        df,
        [StanceRule(name="Player AA", canonical_name="player aa", min_pct=0.0, max_pct=0.0, reason="Ban")],
    )
    assert "B_T00_0" in matched
    df, _ = apply_weather_flags_to_dataset(
        df,
        [
            WeatherFlagRule(game="T02@T03", teams=("T02", "T03"), flag="YELLOW_DELAY", reason="Delay"),
            WeatherFlagRule(game="T06@T07", teams=("T06", "T07"), flag="RED_PPD", reason="Rainout"),
        ],
    )

    # Inject an unconfirmed bench batter on a POSTED team to verify _filter_eligible_pool matches QC gate
    df["lineup_status"] = "POSTED"
    df["is_confirmed_lineup"] = True
    df.loc[df["fd_player_id"] == "B_T01_0", "is_confirmed_lineup"] = False

    # Verify count_slate_games ignores RED_PPD weather_excluded game (6 - 1 = 5 active games)
    from slate_optimizer.optimizer.slate_profiles import count_slate_games
    assert count_slate_games(df) == 5

    pool = build_stratified_candidate_pool(df, target_pool_size=220, max_workers=2, seed=2027)
    assert len(pool.lineups) == 220
    assert pool.n_milp_seeds >= 20
    assert pool.implied_total_floor >= 4.0
    assert len(validate_fanduel_lineups(pool.lineups)) == 0

    all_used_ids = set(pool.eligible_players["fd_player_id"].to_numpy()[pool.lineups_idx.ravel()].tolist())
    # True opener, stance-banned player, POSTED bench bat, YELLOW_DELAY SPs, and RED_PPD game must be 0%!
    assert "P_OPENER_BAD" not in all_used_ids
    assert "B_T00_0" not in all_used_ids
    assert "B_T01_0" not in all_used_ids
    assert "P_T02" not in all_used_ids
    assert "P_T03" not in all_used_ids
    assert not any(pid.endswith("_T06") or "_T06_" in pid or pid.endswith("_T07") or "_T07_" in pid for pid in all_used_ids)

    # Verify team_stack_{tm} batches actually produced seeds stacked on their target team tm
    team_stack_seen: set[str] = set()
    for lu, tag in zip(pool.lineups, pool.regime_tags):
        if tag.startswith("team_stack_") and ":" not in tag:
            target_tm = tag.replace("team_stack_", "")
            bats = lu.dataframe[lu.dataframe["player_type"] != "pitcher"]
            tm_cnt = int((bats["team_code"] == target_tm).sum())
            assert tm_cnt >= 3, f"team_stack_{target_tm} seed only had {tm_cnt} batters from {target_tm}"
            team_stack_seen.add(target_tm)
    assert len(team_stack_seen) >= 4

    # Contrarian MILP seeds AND expanded contrarian mutations must NOT use dead 3.1-run teams T08/T09 as primary stack
    for lu, tag in zip(pool.lineups, pool.regime_tags):
        bats = lu.dataframe[lu.dataframe["player_type"] != "pitcher"]
        vc = bats["team_code"].value_counts()
        cnts_desc = vc.to_numpy(dtype=int)
        # Every single lineup (MILP seed or expanded mutation) must preserve >= 4-stack or >= 3-3 stack shape
        assert (cnts_desc[0] >= 4) or (len(cnts_desc) >= 2 and cnts_desc[0] >= 3 and cnts_desc[1] >= 3), (
            f"Expanded/seed lineup ({tag}) dissolved into rainbow shape: {cnts_desc.tolist()}"
        )
        if tag == "contrarian_leverage" or tag.startswith("contrarian_leverage:"):
            top_cnt = int(vc.iloc[0])
            prim_teams = vc[vc == top_cnt].index.tolist()
            assert top_cnt >= 3
            assert all(tm not in {"T08", "T09"} for tm in prim_teams), (
                f"Contrarian lineup ({tag}) violated implied-total floor with primary stack {prim_teams}"
            )
