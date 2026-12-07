"""Tests for Phase 2 LOSO-CV calibrated player-specific marginals and pitcher opener buckets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slate_optimizer.simulation.calibration import (
    DEFAULT_SIM_CALIBRATION_PATH,
    SimulationCalibration,
    load_simulation_calibration,
)
from slate_optimizer.simulation.distributions import fit_player_distributions


def test_shipped_calibration_beats_loso_cv_and_matches_tails() -> None:
    from slate_optimizer.analysis.sim_structure import loso_cv_marginals, starters

    cal = load_simulation_calibration()
    assert cal is not None
    assert cal.slates_used == 24
    assert cal.hitter_use_feature_pzero is True
    assert cal.pitcher_opener_ip_threshold == 2.5
    assert cal.pitcher_short_leash_ip_threshold == 4.5

    # Verify shipped sim_validation.csv tails match actual 24-slate empirical targets
    val_df = pd.read_csv(Path(DEFAULT_SIM_CALIBRATION_PATH).parents[1] / "data" / "backtest" / "sim_validation.csv")
    h_sim = val_df[(val_df["quantity"] == "hitters") & (val_df["source"] == "calibrated_sim")].iloc[0]
    p_sim = val_df[(val_df["quantity"] == "pitchers") & (val_df["source"] == "calibrated_sim")].iloc[0]
    p_act = val_df[(val_df["quantity"] == "pitchers") & (val_df["source"] == "actual")].iloc[0]
    assert abs(float(p_sim["p99"]) - float(p_act["p99"])) <= 1.5
    assert float(h_sim["p99"]) <= 41.0

    # Verify real 24-slate LOSO-CV improves pitcher CRPS/p99 and hitter CRPS/p99
    bt_dir = Path(DEFAULT_SIM_CALIBRATION_PATH).parents[1] / "data" / "backtest"
    pg_path = bt_dir / "player_games.csv"
    if not pg_path.exists():
        pg_path = bt_dir / "player_games_with_salaries.csv.gz"
    assert pg_path.exists()
    pg = starters(pd.read_csv(pg_path))
    loso = loso_cv_marginals(pg)
    assert loso["pitcher_loso_crps_feat"] < loso["pitcher_loso_crps_base"]
    assert abs(loso["pitcher_loso_p99_feat"] - loso["pitcher_loso_p99_actual"]) <= 1.5
    assert loso["hitter_loso_crps_feat"] <= loso["hitter_loso_crps_base"] + 1e-4
    assert loso["hitter_loso_p99_feat"] < loso["hitter_loso_p99_base"]
    assert loso["hitter_loso_p99_feat"] <= 40.5


def test_hitter_power_ratio_separates_slugger_from_contact_tail() -> None:
    cal = load_simulation_calibration() or SimulationCalibration()
    df = pd.DataFrame(
        [
            {
                "fd_player_id": "contact_bat",
                "player_type": "batter",
                "proj_fd_mean": 11.0,
                "bpp_hit_probability": 0.78,
                "bpp_home_run_probability": 0.03,
            },
            {
                "fd_player_id": "power_bat",
                "player_type": "batter",
                "proj_fd_mean": 11.0,
                "bpp_hit_probability": 0.56,
                "bpp_home_run_probability": 0.24,
            },
        ]
    )
    dists = fit_player_distributions(df, calibration=cal)
    c_dist = dists["contact_bat"]
    p_dist = dists["power_bat"]

    # Power slugger has higher zero-point risk AND wider upper ceiling tail at identical mean
    assert p_dist.p_zero > c_dist.p_zero
    assert p_dist.ppf(0.99) > c_dist.ppf(0.99) + 1.5
    # Both maintain mean accuracy via cap-preservation scaling
    rng = np.random.default_rng(42)
    assert abs(float(c_dist.sample(40_000, rng).mean()) - 11.0) < 0.35
    assert abs(float(p_dist.sample(40_000, rng).mean()) - 11.0) < 0.35


def test_pitcher_innings_buckets_opener_short_leash_and_starter() -> None:
    cal = load_simulation_calibration() or SimulationCalibration()
    df = pd.DataFrame(
        [
            {"fd_player_id": "opener_p", "player_type": "pitcher", "proj_fd_mean": 10.0, "bpp_innings": 1.8},
            {"fd_player_id": "short_p", "player_type": "pitcher", "proj_fd_mean": 22.0, "bpp_innings": 3.6},
            {"fd_player_id": "ace_p", "player_type": "pitcher", "proj_fd_mean": 40.0, "bpp_innings": 6.4},
        ]
    )
    dists = fit_player_distributions(df, calibration=cal)

    op = dists["opener_p"]
    sh = dists["short_p"]
    ac = dists["ace_p"]

    assert op.pitcher_role == "opener"
    assert op.is_opener is True
    assert op.upper_bound <= cal.pitcher_opener_hard_cap + 1e-6
    assert op.sigma < sh.sigma

    assert sh.pitcher_role == "short_leash"
    assert sh.is_opener is False
    assert sh.upper_bound <= cal.pitcher_short_leash_hard_cap + 1e-6

    assert ac.pitcher_role == "starter"
    assert ac.is_opener is False
    assert ac.upper_bound <= cal.pitcher_starter_hard_cap + 1e-6
    # Ace ceiling is bounded realistically (~58-62), not legacy 68+
    assert ac.ppf(0.99) <= 62.0
