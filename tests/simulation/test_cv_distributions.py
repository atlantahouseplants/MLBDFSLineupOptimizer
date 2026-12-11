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


def test_missing_ip_non_probable_and_cheap_pitchers_not_classified_as_starters() -> None:
    cal = SimulationCalibration()
    df = pd.DataFrame(
        [
            {"fd_player_id": "nan_nonprob", "player_type": "pitcher", "proj_fd_mean": 14.0, "salary": 8000, "bpp_innings": np.nan, "probable_pitcher": "No"},
            {"fd_player_id": "nan_cheap_op", "player_type": "pitcher", "proj_fd_mean": 15.0, "salary": 5700, "bpp_innings": np.nan},
            {"fd_player_id": "nan_short", "player_type": "pitcher", "proj_fd_mean": 22.0, "salary": 6600, "bpp_innings": np.nan},
            {"fd_player_id": "nan_ace", "player_type": "pitcher", "proj_fd_mean": 34.0, "salary": 9200, "bpp_innings": np.nan, "probable_pitcher": "Yes"},
        ]
    )
    dists = fit_player_distributions(df, calibration=cal)
    assert dists["nan_nonprob"].pitcher_role == "opener"
    assert dists["nan_cheap_op"].pitcher_role == "opener"
    assert dists["nan_short"].pitcher_role == "short_leash"
    assert dists["nan_ace"].pitcher_role == "starter"


def test_exact_gamma_pos_cap_scale_preserves_team_hitter_mean_without_inflation() -> None:
    cal = load_simulation_calibration() or SimulationCalibration()
    rows = [
        {
            "fd_player_id": f"b_{i}",
            "player_type": "batter",
            "proj_fd_mean": 8.0 + i * 0.8,
            "bpp_hit_probability": 0.60 + (i % 3) * 0.05,
            "bpp_home_run_probability": 0.08 + (i % 4) * 0.05,
        }
        for i in range(9)
    ]
    df = pd.DataFrame(rows)
    dists = fit_player_distributions(df, calibration=cal)
    rng = np.random.default_rng(2027)
    team_proj_sum = float(df["proj_fd_mean"].sum())
    team_analytic_mean = sum(d.mean() for d in dists.values())
    team_sim_mean = float(sum(d.sample(100_000, rng).mean() for d in dists.values()))

    # Exact gammainc + gammaincc analytic mean matches projection to machine precision
    assert abs(team_analytic_mean - team_proj_sum) < 1e-6
    # Monte Carlo 9-man team sum has zero systematic +2.78 pts/team inflation
    assert abs(team_sim_mean - team_proj_sum) < 0.25


def test_calibrate_individually_gates_non_improving_feature_terms_on_loso_cv_crps() -> None:
    from slate_optimizer.analysis.sim_structure import calibrate

    rng = np.random.default_rng(99)
    rows = []
    # Build 8 slates (80 pitchers, 720 hitters) where hitter scores come from pure baseline hurdle-gamma
    # and hit_prob/hr_prob are pure adversarial noise -> LOSO-CV CRPS gate must drop non-improving terms!
    for d_i in range(1, 9):
        dt = f"2026-07-{d_i:02d}"
        for g_i in range(5):
            gpk = d_i * 100 + g_i
            ta, tb = f"T{2*g_i}", f"T{2*g_i+1}"
            for tm, opp in ((ta, tb), (tb, ta)):
                # Pitcher
                p_proj = float(rng.uniform(25.0, 38.0))
                p_act = float(p_proj + rng.normal(0.0, 12.0))
                rows.append(
                    {
                        "date": dt,
                        "game_pk": gpk,
                        "fd_player_id": f"P_{d_i}_{tm}",
                        "player_type": "pitcher",
                        "team_code": tm,
                        "opponent_code": opp,
                        "actual_started": True,
                        "actual_batting_order": 0,
                        "proj_calibrated_config": p_proj,
                        "actual_fd_points": p_act,
                        "bpp_innings": 5.8,
                    }
                )
                for slot in range(1, 10):
                    b_proj = float(rng.uniform(7.0, 13.0))
                    # Pure baseline hurdle-gamma (independent of noisy hit_prob / hr_prob)
                    pz = float(np.clip(np.exp(-b_proj / 6.1), 0.05, 0.60))
                    if rng.random() < pz:
                        b_act = 0.0
                    else:
                        mp = b_proj / (1.0 - pz)
                        ex = max(mp - 3.0, 0.25)
                        sd = 0.76 * mp
                        sh = (ex / sd) ** 2
                        sc = (sd**2) / ex
                        b_act = float(3.0 + rng.gamma(sh, sc))
                    rows.append(
                        {
                            "date": dt,
                            "game_pk": gpk,
                            "fd_player_id": f"B_{d_i}_{tm}_{slot}",
                            "player_type": "batter",
                            "team_code": tm,
                            "opponent_code": opp,
                            "actual_started": True,
                            "actual_batting_order": slot,
                            "proj_calibrated_config": b_proj,
                            "actual_fd_points": b_act,
                            # Pure uninformative noise features
                            "bpp_hit_probability": float(rng.uniform(0.45, 0.85)),
                            "bpp_home_run_probability": float(rng.uniform(0.02, 0.28)),
                            "bpp_innings": np.nan,
                        }
                    )
    pg = pd.DataFrame(rows)
    rep = calibrate(pg, validate=False, num_simulations=2_000)
    assert "hitter_loso_crps_pzero" in rep.notes
    assert "hitter_loso_crps_power_cv" in rep.notes
    assert "hitter_loso_crps_upper_cap" in rep.notes
    assert "pitcher_loso_crps_buckets" in rep.notes
    assert "pitcher_loso_crps_hard_cap" in rep.notes
    # If LOSO-CV flagged a term as non-improving, verify calibrate() actually dropped it!
    if rep.notes["accepted_hitter_feature_pzero"] < 0.5:
        assert rep.calibration.hitter_use_feature_pzero is False
    if rep.notes["accepted_hitter_power_cv_slope"] < 0.5:
        assert rep.calibration.hitter_power_cv_slope == 0.0
    if rep.notes["accepted_hitter_upper_sd_cap"] < 0.5:
        assert not np.isfinite(rep.calibration.hitter_upper_sd_cap)
    # On pure noise features, at least one noise-driven hitter term must be rejected
    assert (
        rep.notes["accepted_hitter_feature_pzero"] < 0.5
        or rep.notes["accepted_hitter_power_cv_slope"] < 0.5
    )
