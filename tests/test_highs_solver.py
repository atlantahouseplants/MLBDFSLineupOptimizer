"""Tests for HiGHS MILP backend, strict stack mode, and perfect MLB lineup solver."""
from __future__ import annotations

import warnings

import pandas as pd

from slate_optimizer.analysis.portfolio_backtest import (
    prepare_backtest_slate_pool,
    solve_perfect_mlb_lineup,
    validate_backtest_lineups,
)
from slate_optimizer.optimizer.milp_backend import active_solver_name, get_milp_solver
from slate_optimizer.optimizer.solver import LineupResult, generate_lineups


def _synthetic_slate() -> pd.DataFrame:
    rows = [
        {
            "fd_player_id": "100-1",
            "full_name": "Ace One",
            "player_type": "pitcher",
            "position": "P",
            "roster_position": "P",
            "team_code": "NYY",
            "opponent_code": "BOS",
            "salary": 10200,
            "proj_fd_mean": 40.0,
            "actual_fd_points": 52.0,
            "default_max_exposure": 1.0,
        },
        {
            "fd_player_id": "100-2",
            "full_name": "Ace Two",
            "player_type": "pitcher",
            "position": "P",
            "roster_position": "P",
            "team_code": "LAD",
            "opponent_code": "SF",
            "salary": 9800,
            "proj_fd_mean": 38.0,
            "actual_fd_points": 44.0,
            "default_max_exposure": 1.0,
        },
    ]
    positions = ["C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B"]
    for t_idx, (team, opp) in enumerate([("NYY", "BOS"), ("LAD", "SF"), ("ATL", "PHI")]):
        for i, pos in enumerate(positions):
            rows.append(
                {
                    "fd_player_id": f"{t_idx+2}00-{i}",
                    "full_name": f"{team} Bat {i}",
                    "player_type": "batter",
                    "position": pos,
                    "roster_position": f"{pos}/UTIL",
                    "team_code": team,
                    "opponent_code": opp,
                    "salary": 2600 + i * 150,
                    "proj_fd_mean": 13.0 - t_idx * 0.5 - i * 0.2,
                    "actual_fd_points": 18.0 - t_idx * 1.0 + (4.0 if i < 4 else 0.0),
                    "default_max_exposure": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_highs_is_active_solver_and_zero_pulp_deprecations() -> None:
    assert active_solver_name() == "HiGHS"
    solver = get_milp_solver(msg=False)
    assert solver.available()

    pool = _synthetic_slate()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lineups = generate_lineups(
            pool,
            num_lineups=5,
            stack_template=(4, 3, 1),
            randomness=0.0,
            allow_stack_fallback=False,
        )
    pulp_deprecations = [
        w for w in caught
        if issubclass(w.category, DeprecationWarning) and "pulp" in str(w.filename).lower()
    ]
    assert len(pulp_deprecations) == 0
    assert len(lineups) == 5
    assert all(not lu.stacks_dropped for lu in lineups)
    assert validate_backtest_lineups(lineups) == []


def test_allow_stack_fallback_false_blocks_silent_stack_drop() -> None:
    # Make a 4-4 stack impossible by removing all batters except 3 per team
    pool = _synthetic_slate()
    keep = (pool["player_type"] == "pitcher") | (
        pool.groupby("team_code").cumcount() < 3
    )
    small = pool.loc[keep].reset_index(drop=True)
    lineups = generate_lineups(
        small,
        num_lineups=2,
        stack_template=(4, 4),
        randomness=0.0,
        allow_stack_fallback=False,
    )
    assert lineups == []


def test_symmetry_collapsed_equal_size_stacks_enforce_distinct_teams() -> None:
    pool = _synthetic_slate()
    for tmpl, expected_sizes in [((4, 4), [4, 4]), ((3, 3, 2), [3, 3, 2])]:
        lineups = generate_lineups(
            pool,
            num_lineups=2,
            stack_template=tmpl,
            randomness=0.0,
            allow_stack_fallback=False,
        )
        assert len(lineups) == 2
        assert validate_backtest_lineups(lineups) == []
        for lu in lineups:
            batters = lu.dataframe[lu.dataframe["player_type"] != "pitcher"]
            counts = sorted(batters["team_code"].value_counts().tolist(), reverse=True)
            assert counts[: len(expected_sizes)] == expected_sizes


def test_highs_thread_override_succeeds_after_default_solve() -> None:
    import pulp
    from slate_optimizer.optimizer.milp_backend import add_binary_var, is_optimal_status, var_is_selected

    for th in (None, 1, 2, None):
        prob = pulp.LpProblem(f"thread_test_{th}", pulp.LpMaximize)
        x = add_binary_var(prob, "x")
        prob += 5.0 * x
        res = prob.solve(get_milp_solver(msg=False, threads=th))
        assert is_optimal_status(res), f"Failed for threads={th}: {res}"
        assert var_is_selected(x)


def test_bring_back_with_equal_size_primary_stacks_requires_one_bring_back() -> None:
    # Build a pool where AAA (vs BBB) and CCC (vs DDD) can form a (3, 3) primary pair,
    # BBB provides 2 opposing hitters (so AAA has a bring-back), while DDD has NO hitters.
    # bring_back_enabled=True must succeed via AAA's bring-back rather than forcing DDD too.
    rows = [
        {
            "fd_player_id": "P_EEE",
            "full_name": "Pitcher EEE",
            "player_type": "pitcher",
            "position": "P",
            "roster_position": "P",
            "team_code": "EEE",
            "opponent_code": "FFF",
            "salary": 8000,
            "proj_fd_mean": 35.0,
            "actual_fd_points": 35.0,
            "default_max_exposure": 1.0,
        }
    ]
    # 3 AAA batters (C/1B, 2B, 3B), 3 CCC batters (SS, OF, OF), 2 BBB batters (OF, 1B)
    specs = [
        ("AAA", "BBB", ["C/1B", "2B", "3B"]),
        ("CCC", "DDD", ["SS", "OF", "OF"]),
        ("BBB", "AAA", ["OF", "1B"]),
    ]
    for t_idx, (team, opp, pos_list) in enumerate(specs):
        for i, pos in enumerate(pos_list):
            rows.append(
                {
                    "fd_player_id": f"{team}_{i}",
                    "full_name": f"{team} Bat {i}",
                    "player_type": "batter",
                    "position": pos,
                    "roster_position": f"{pos}/UTIL",
                    "team_code": team,
                    "opponent_code": opp,
                    "salary": 3000,
                    "proj_fd_mean": 12.0 - t_idx * 0.2 - i * 0.1,
                    "actual_fd_points": 12.0,
                    "default_max_exposure": 1.0,
                }
            )
    pool = pd.DataFrame(rows)
    lineups = generate_lineups(
        pool,
        num_lineups=1,
        stack_template=(3, 3, 2),
        bring_back_enabled=True,
        bring_back_count=1,
        randomness=0.0,
        allow_stack_fallback=False,
    )
    assert len(lineups) == 1
    assert not lineups[0].stacks_dropped
    assert validate_backtest_lineups(lineups) == []
    batters = lineups[0].dataframe[lineups[0].dataframe["player_type"] != "pitcher"]
    counts = batters["team_code"].value_counts().to_dict()
    assert counts == {"AAA": 3, "CCC": 3, "BBB": 2}


def test_solve_perfect_mlb_lineup_respects_all_fanduel_invariants() -> None:
    pool = _synthetic_slate()
    perfect = solve_perfect_mlb_lineup(pool, date="2026-07-19")
    assert perfect is not None
    assert perfect.total_salary <= 35000
    assert len(perfect.player_ids) == 9
    lu = LineupResult(
        dataframe=perfect.dataframe,
        total_salary=perfect.total_salary,
        total_projection=perfect.ceiling_points,
    )
    assert validate_backtest_lineups([lu]) == []
