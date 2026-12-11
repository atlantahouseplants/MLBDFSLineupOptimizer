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
        bankroll_dollars=3.0,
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


def test_bankroll_dollars_non_cancellation_and_stance_caps_floors() -> None:
    """Verify entry_fee does NOT cancel algebraically out of E[log(B_bankroll + W_dollars)],
    and stance bans/floors are strictly honored."""
    players, lu_idx, payouts, oos_ev = _synthetic_pool_and_payouts()

    # Fixed real dollar bankroll $100: compare $0.05 entry fee (W << B -> nearly linear/EV-seeking)
    # vs $50.00 entry fee (W >> B -> strong concave diversification across disjoint draw clusters!).
    cfg_small_fee = SleeveUtilityConfig(
        sleeve_tier="nickel_150",
        entry_fee=0.05,
        n_lineups=12,
        bankroll_dollars=100.0,
        max_pitcher_exposure=0.75,
        max_batter_exposure=0.80,
        max_stack_exposure=0.75,
        min_uniques=1,
        device="cpu",
    )
    cfg_large_fee = SleeveUtilityConfig(
        sleeve_tier="se_20max",
        entry_fee=50.0,
        n_lineups=12,
        bankroll_dollars=100.0,
        max_pitcher_exposure=0.75,
        max_batter_exposure=0.80,
        max_stack_exposure=0.75,
        min_uniques=1,
        device="cpu",
    )
    r_small = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg_small_fee)
    r_large = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg_large_fee)

    # entry_fee does NOT cancel out: at fixed bankroll=$100, $50 fee diversifies MUCH more than $0.05 fee!
    assert r_small.b_dollars == 100.0
    assert r_large.b_dollars == 100.0
    assert r_large.selected_indices != r_small.selected_indices
    assert r_large.p_profit > r_small.p_profit

    # Stance ban (P0 == 0%) and stance floor (P3 >= 30%) strictly honored
    cfg_stance = SleeveUtilityConfig(
        sleeve_tier="quarter_150",
        entry_fee=0.25,
        n_lineups=10,
        bankroll_dollars=500.0,
        max_pitcher_exposure=0.40,
        max_batter_exposure=0.50,
        max_stack_exposure=0.40,
        stance_min_exposures={"P3": 0.30},
        stance_max_exposures={"P0": 0.0},
        device="cpu",
    )
    r_st = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg_stance)
    assert r_st.stance_caps_respected is True
    assert r_st.stance_floors_met is True
    sel_ps = [int(lu_idx[i, 0]) for i in r_st.selected_indices]
    assert 0 not in sel_ps
    assert sel_ps.count(3) >= 3


def test_zero_oos_in_selection_leakage_for_both_selectors() -> None:
    """Mutating oos_ev_mult arbitrarily MUST NOT alter selected_indices for joint_utility OR pure_ev."""
    players, lu_idx, payouts, oos_ev = _synthetic_pool_and_payouts()
    oos_zeros = np.zeros_like(oos_ev)
    oos_inverted = 5.0 - oos_ev
    rng = np.random.default_rng(12345)
    oos_noise = rng.uniform(0.0, 10.0, size=len(oos_ev))

    cfg = SleeveUtilityConfig(
        sleeve_tier="quarter_150",
        entry_fee=0.25,
        n_lineups=10,
        bankroll_dollars=100.0,
        max_pitcher_exposure=0.50,
        max_batter_exposure=0.60,
        max_stack_exposure=0.50,
        device="cpu",
    )

    ju_base = select_portfolio_joint_utility(payouts, oos_ev, lu_idx, players, cfg)
    ju_zero = select_portfolio_joint_utility(payouts, oos_zeros, lu_idx, players, cfg)
    ju_inv = select_portfolio_joint_utility(payouts, oos_inverted, lu_idx, players, cfg)
    ju_noise = select_portfolio_joint_utility(payouts, oos_noise, lu_idx, players, cfg)

    assert ju_base.selected_indices == ju_zero.selected_indices == ju_inv.selected_indices == ju_noise.selected_indices
    # Post-selection diagnostic accurately reports the OOS EV of the chosen portfolio
    assert ju_zero.oos_mean_ev_mult == 0.0
    assert abs(ju_noise.oos_mean_ev_mult - float(np.mean(oos_noise[ju_noise.selected_indices]))) < 1e-6

    ev_base = select_portfolio_pure_ev(payouts, oos_ev, lu_idx, players, cfg)
    ev_zero = select_portfolio_pure_ev(payouts, oos_zeros, lu_idx, players, cfg)
    ev_inv = select_portfolio_pure_ev(payouts, oos_inverted, lu_idx, players, cfg)
    assert ev_base.selected_indices == ev_zero.selected_indices == ev_inv.selected_indices
    assert ev_zero.oos_mean_ev_mult == 0.0
