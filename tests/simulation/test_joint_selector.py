"""Tests for Phase 3 fee-scaled Joint Concave-Utility E[log(B+W)] selector vs Pure OOS-EV."""
from __future__ import annotations

import numpy as np
import pandas as pd

from slate_optimizer.simulation.joint_selector import (
    SleeveUtilityConfig,
    select_portfolio_joint_utility,
    select_portfolio_pure_ev,
)


def _synthetic_pool_and_payouts() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2027)
    # 6 pitchers + 40 batters across 6 teams
    rows = []
    for p_i in range(6):
        rows.append(
            {
                "fd_player_id": f"P{p_i}",
                "full_name": f"Pitcher {p_i}",
                "player_type": "pitcher",
                "team_code": f"T{p_i}",
                "opponent_code": f"T{(p_i + 1) % 6}",
                "salary": 9000,
                "proj_fd_mean": 35.0,
            }
        )
    for b_i in range(40):
        rows.append(
            {
                "fd_player_id": f"B{b_i}",
                "full_name": f"Batter {b_i}",
                "player_type": "batter",
                "team_code": f"T{b_i % 6}",
                "opponent_code": f"T{(b_i + 1) % 6}",
                "salary": 3000,
                "proj_fd_mean": 10.0,
            }
        )
    players = pd.DataFrame(rows)

    # 80 unique candidates split into 4 correlated clusters (20 lineups per cluster)
    n_cand = 80
    n_draws = 2000
    lu_idx = np.zeros((n_cand, 9), dtype=np.int64)
    payouts = np.zeros((n_draws, n_cand), dtype=np.float32)

    # Cluster 0 has slightly higher raw EV (1.30x) but ALL 20 lineups hit in the EXACT same 200 draws!
    # Clusters 1, 2, 3 have slightly lower EV (1.22x) but hit in disjoint draw regimes!
    for c in range(n_cand):
        cl = c // 20
        p_id = cl
        # Pick 4 batters from team cl + 4 diverse others
        t_bats = [6 + bi for bi in range(40) if bi % 6 == cl]
        other_bats = [6 + bi for bi in range(40) if bi % 6 != cl]
        chosen_b = list(rng.choice(t_bats, size=4, replace=False)) + list(rng.choice(other_bats, size=4, replace=False))
        lu_idx[c] = [p_id] + chosen_b

        start_d = cl * 450
        hit_val = 5.8 if cl == 0 else 5.4
        payouts[start_d : start_d + 450, c] = hit_val + rng.uniform(-0.15, 0.15, size=450)

    oos_ev = payouts.mean(axis=0).astype(np.float64)
    return players, lu_idx, payouts, oos_ev


def test_joint_utility_diversifies_correlated_clusters_better_than_pure_ev() -> None:
    players, lu_idx, payouts, oos_ev = _synthetic_pool_and_payouts()

    cfg_ev = SleeveUtilityConfig(
        sleeve_tier="quarter_150",
        entry_fee=0.25,
        n_lineups=12,
        b_mult=1.0,
        max_pitcher_exposure=0.75,
        max_batter_exposure=0.80,
        max_stack_exposure=0.75,
        min_uniques=1,
        device="cpu",
    )
    res_ev = select_portfolio_pure_ev(payouts, oos_ev, lu_idx, players, cfg_ev)
    res_ju = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg_ev)

    assert res_ev.n_selected == 12
    assert res_ju.n_selected == 12
    # Concave utility E[log(B+W)] spreads across disjoint draw clusters -> much higher P(profit) and utility!
    assert res_ju.p_profit > res_ev.p_profit + 0.10
    assert res_ju.mean_utility > res_ev.mean_utility
    assert res_ju.unique_primary_stacks >= res_ev.unique_primary_stacks


def test_fee_scale_invariance_and_stance_caps_floors() -> None:
    players, lu_idx, payouts, oos_ev = _synthetic_pool_and_payouts()

    cfg_nickel = SleeveUtilityConfig(
        sleeve_tier="nickel_150",
        entry_fee=0.05,
        n_lineups=10,
        b_mult=2.0,
        max_pitcher_exposure=0.40,
        max_batter_exposure=0.50,
        max_stack_exposure=0.40,
        stance_min_exposures={"P3": 0.30},
        stance_max_exposures={"P0": 0.0},  # hard ban P0
        device="cpu",
    )
    cfg_high = SleeveUtilityConfig(
        sleeve_tier="se_20max",
        entry_fee=5.00,
        n_lineups=10,
        b_mult=2.0,
        max_pitcher_exposure=0.40,
        max_batter_exposure=0.50,
        max_stack_exposure=0.40,
        stance_min_exposures={"P3": 0.30},
        stance_max_exposures={"P0": 0.0},
        device="cpu",
    )

    r_low = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg_nickel)
    r_high = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg_high)

    # Unitless b_mult produces identical lineup choices across entry fees while scaling dollars 100x
    assert r_low.selected_indices == r_high.selected_indices
    assert abs(r_high.buyin_dollars - 100.0 * r_low.buyin_dollars) < 1e-6
    assert abs(r_high.portfolio_ev_dollars - 100.0 * r_low.portfolio_ev_dollars) < 1e-3

    # Stance ban (P0 == 0%) and stance floor (P3 >= 30%) strictly honored
    assert r_low.stance_caps_respected is True
    assert r_low.stance_floors_met is True
    sel_ps = [int(lu_idx[i, 0]) for i in r_low.selected_indices]
    assert 0 not in sel_ps
    assert sel_ps.count(3) >= 3


def test_active_oos_ev_gate_filters_high_insample_low_oos_candidate() -> None:
    players, lu_idx, payouts, oos_ev = _synthetic_pool_and_payouts()
    # Inflate candidate 0 in-sample payout dramatically, but give it a terrible unseen OOS EV (0.20)
    payouts_mod = payouts.copy()
    payouts_mod[:, 0] = 25.0
    oos_mod = oos_ev.copy()
    oos_mod[0] = 0.20

    cfg = SleeveUtilityConfig(
        sleeve_tier="quarter_150",
        entry_fee=0.25,
        n_lineups=10,
        b_mult=2.0,
        max_pitcher_exposure=0.50,
        max_batter_exposure=0.60,
        max_stack_exposure=0.50,
        device="cpu",
    )
    assert cfg.oos_ev_floor >= 0.80  # Active by default
    res = select_portfolio_joint_utility(payouts_mod, oos_mod, lu_idx, players, cfg)
    assert res.n_selected == 10
    assert 0 not in res.selected_indices  # Excluded strictly by unseen OOS EV gate!
