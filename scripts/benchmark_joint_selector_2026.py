"""Clean pre-lock 2026 real-salary head-to-head benchmark: Joint Concave-Utility E[log(B_bankroll + W)] vs Pure In-Sample EV.

Evaluates strictly on the 19 clean pre-lock 2026 FanDuel MLB slates (excluding the 4 Sunday
post-lock slates 2026-07-19, 2026-07-26, 2026-08-02, 2026-08-09 and masking any post-lock
vegas_* rows to NaN) using:
  - Fixed disjoint-slot, batting-order-clustered field generator (`20k` main + sharp `4k`/`2k`)
  - Fixed marginal RTX 5070 GPU kernel (0 self-crowding, exact searchsorted tie-splitting,
    15%-20% 1st-place real FanDuel payout curves)
  - Real dollar bankroll `B_bankroll` (no algebraic entry_fee cancellation)
  - Zero OOS-in-selection leakage (10k unseen Market-Anchored + Shocks OOS draws are strictly
    post-selection evaluation only!)
  - Real portfolio sizes: K=150 for nickel_150 ($0.05) & quarter_150 ($0.25),
    K=20 for small_mid_gpp ($3.00) & se_20max ($5.00).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from slate_optimizer.analysis.portfolio_backtest import classify_prelock_slates
from slate_optimizer.optimizer.pool_builder import build_stratified_candidate_pool
from slate_optimizer.optimizer.slate_profiles import classify_slate_size, count_slate_games
from slate_optimizer.projection.ownership_model import estimate_structural_ownership
from slate_optimizer.simulation.field_generator_fast import generate_mlb_field_fast
from slate_optimizer.simulation.gpu_kernel import build_mlb_game_specs, run_mlb_ensemble_gpu
from slate_optimizer.simulation.joint_selector import (
    SleeveUtilityConfig,
    select_portfolio_joint_utility,
    select_portfolio_pure_ev,
)

# Real FanDuel contest sleeve sizes & entry fees: K=150 for MME, K=20 for small/SE-20max
SLEEVE_SPECS = (
    ("nickel_150", 0.05, 150),
    ("quarter_150", 0.25, 150),
    ("small_mid_gpp", 3.00, 20),
    ("se_20max", 5.00, 20),
)
BANKROLL_DOLLARS_GRID = (250.0, 500.0, 1_000.0, 2_500.0, 5_000.0)


def run_benchmark() -> pd.DataFrame:
    t_all = time.perf_counter()
    df_all = pd.read_csv(REPO_ROOT / "data" / "backtest" / "player_games_with_salaries.csv.gz")
    ceilings_df = pd.read_csv(REPO_ROOT / "data" / "backtest" / "portfolio_backtest_ceilings.csv")
    ceil_map = dict(zip(ceilings_df["date"].astype(str), ceilings_df["perfect_ceiling"].astype(float)))

    clean_dates, postlock_dates = classify_prelock_slates(df_all)
    print(
        f"Benchmarking {len(clean_dates)} clean pre-lock 2026 slates on RTX 5070 "
        f"(excluded {len(postlock_dates)} Sunday post-lock slates: {postlock_dates})..."
    )

    rows: List[Dict[str, object]] = []
    for d_i, dt in enumerate(clean_dates, start=1):
        t0 = time.perf_counter()
        slate = df_all[(df_all["date"].astype(str) == dt) & (df_all["salary_matched"] == True)].copy().reset_index(drop=True)

        # Mask any residual post-lock Vegas rows on clean slates so zero in-play Vegas leaks
        if "pregame_snapshot" in slate.columns:
            post_m = slate["pregame_snapshot"] != True  # noqa: E712
            if bool(post_m.any()):
                for vc in [c for c in slate.columns if c.startswith("vegas_")]:
                    slate.loc[post_m, vc] = np.nan
                if "proj_raw_bpp" in slate.columns and "proj_calibrated_config" in slate.columns:
                    slate.loc[post_m, "proj_calibrated_config"] = slate.loc[post_m, "proj_raw_bpp"]

        slate["fd_player_id"] = slate["fd_player_id"].astype(str)
        slate["proj_fd_mean"] = pd.to_numeric(slate["proj_raw_bpp"], errors="coerce").fillna(0.0)
        slate["proj_market_anchored"] = pd.to_numeric(slate["proj_calibrated_config"], errors="coerce").fillna(
            slate["proj_fd_mean"]
        )
        own = estimate_structural_ownership(slate, slate)
        slate["proj_fd_ownership"] = slate["fd_player_id"].map(own).fillna(0.005)

        n_games = count_slate_games(slate)
        prof = classify_slate_size(max(2, n_games))
        pool = build_stratified_candidate_pool(
            slate,
            target_pool_size=max(900, min(1200, prof.target_pool_size)),
            profile=prof,
            max_workers=6,
            seed=2027 + d_i,
        )
        elig = pool.eligible_players
        actual_pts = pd.to_numeric(elig["actual_fd_points"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        cand_actual_scores = actual_pts[pool.lineups_idx].sum(axis=1)
        ceil = ceil_map.get(dt, float(cand_actual_scores.max()))

        # Fixed realistic field generator: 20k main + sharp-tier 4k (small_mid_gpp) & 2k (se_20max)
        field_res = generate_mlb_field_fast(
            elig,
            candidate_lineups_idx=pool.lineups_idx,
            field_size=20_000,
            tier="quarter_150",
            seed=2027 + d_i,
        )
        sm_field = generate_mlb_field_fast(
            elig,
            candidate_lineups_idx=None,
            field_size=4_000,
            tier="small_mid_gpp",
            seed=3027 + d_i,
        )
        se_field = generate_mlb_field_fast(
            elig,
            candidate_lineups_idx=None,
            field_size=2_000,
            tier="se_20max",
            seed=4027 + d_i,
        )
        tier_opp_fields = {
            "small_mid_gpp": (sm_field.all_lineups_idx, sm_field.field_counts),
            "se_20max": (se_field.all_lineups_idx, se_field.field_counts),
        }

        raw_specs = build_mlb_game_specs(elig, proj_col="proj_fd_mean")
        mkt_specs = build_mlb_game_specs(elig, proj_col="proj_market_anchored")
        sim = run_mlb_ensemble_gpu(
            field_res.all_lineups_idx,
            field_res.field_counts,
            raw_specs,
            mkt_specs,
            len(elig),
            n_candidates=field_res.n_candidates,
            iters_per_regime=3_000,
            oos_iters=10_000,
            retain_draws_per_regime=1_500,
            tier_opponent_fields=tier_opp_fields,
            device="auto",
            base_seed=202700 + d_i * 100,
        )
        n_c = field_res.n_candidates
        cand_idx_eff = field_res.all_lineups_idx[:n_c]
        cand_actual_eff = actual_pts[cand_idx_eff].sum(axis=1)

        for sleeve_tier, fee, k_lu in SLEEVE_SPECS:
            k_eff = min(k_lu, n_c)
            pm = sim["payout_matrices"][sleeve_tier]
            in_ev = sim["ensemble"][f"ev_{sleeve_tier}"][:n_c]
            oos_ev = getattr(sim["oos"], f"ev_{sleeve_tier}")[:n_c]

            # 1. Pure In-Sample EV + Identical Hard Caps (zero OOS leakage!)
            cfg_ev = SleeveUtilityConfig(
                sleeve_tier=sleeve_tier,
                entry_fee=fee,
                n_lineups=k_eff,
                bankroll_dollars=1_000.0,
                max_pitcher_exposure=prof.max_pitcher_exposure,
                max_batter_exposure=prof.max_batter_exposure,
                max_stack_exposure=prof.max_stack_exposure,
                min_uniques=prof.min_uniques_mme if k_eff > 20 else max(2, prof.min_uniques_mme),
                device="auto",
            )
            res_ev = select_portfolio_pure_ev(
                pm, oos_ev, cand_idx_eff, elig, cfg_ev, insample_ev_mult=in_ev
            )
            sc_ev = cand_actual_eff[res_ev.selected_indices]
            rows.append(
                {
                    "date": dt,
                    "n_games": n_games,
                    "sleeve": sleeve_tier,
                    "k_target": k_lu,
                    "method": "pure_ev",
                    "bankroll_dollars": 0.0,
                    "n_selected": res_ev.n_selected,
                    "actual_best": float(sc_ev.max()),
                    "actual_pct_ceil": float(sc_ev.max() / max(1.0, ceil) * 100.0),
                    "actual_top3_mean": float(np.sort(sc_ev)[-3:].mean()),
                    "actual_mean": float(sc_ev.mean()),
                    "insample_roi": res_ev.portfolio_roi,
                    "oos_ev": res_ev.oos_mean_ev_mult,
                    "oos_roi": res_ev.oos_mean_ev_mult - 1.0,
                    "p_profit": res_ev.p_profit,
                    "p_2x": res_ev.p_2x,
                    "p_top_hit": res_ev.p_top_hit,
                    "cvar10_mult": res_ev.cvar_10_dollars / max(1e-9, res_ev.buyin_dollars),
                    "overlap": res_ev.mean_pairwise_overlap,
                    "uniq_sp": res_ev.unique_pitchers,
                    "uniq_stacks": res_ev.unique_primary_stacks,
                }
            )

            # 2. Real-Bankroll Joint Concave-Utility E[log(B_bankroll + W_dollars)] sweep
            for br in BANKROLL_DOLLARS_GRID:
                cfg_ju = SleeveUtilityConfig(
                    sleeve_tier=sleeve_tier,
                    entry_fee=fee,
                    n_lineups=k_eff,
                    bankroll_dollars=br,
                    max_pitcher_exposure=prof.max_pitcher_exposure,
                    max_batter_exposure=prof.max_batter_exposure,
                    max_stack_exposure=prof.max_stack_exposure,
                    min_uniques=prof.min_uniques_mme if k_eff > 20 else max(2, prof.min_uniques_mme),
                    device="auto",
                )
                res_ju = select_portfolio_joint_utility(
                    pm, oos_ev, cand_idx_eff, elig, cfg_ju, insample_ev_mult=in_ev
                )
                sc_ju = cand_actual_eff[res_ju.selected_indices]
                rows.append(
                    {
                        "date": dt,
                        "n_games": n_games,
                        "sleeve": sleeve_tier,
                        "k_target": k_lu,
                        "method": f"joint_B${int(br)}",
                        "bankroll_dollars": br,
                        "n_selected": res_ju.n_selected,
                        "actual_best": float(sc_ju.max()),
                        "actual_pct_ceil": float(sc_ju.max() / max(1.0, ceil) * 100.0),
                        "actual_top3_mean": float(np.sort(sc_ju)[-3:].mean()),
                        "actual_mean": float(sc_ju.mean()),
                        "insample_roi": res_ju.portfolio_roi,
                        "oos_ev": res_ju.oos_mean_ev_mult,
                        "oos_roi": res_ju.oos_mean_ev_mult - 1.0,
                        "p_profit": res_ju.p_profit,
                        "p_2x": res_ju.p_2x,
                        "p_top_hit": res_ju.p_top_hit,
                        "cvar10_mult": res_ju.cvar_10_dollars / max(1e-9, res_ju.buyin_dollars),
                        "overlap": res_ju.mean_pairwise_overlap,
                        "uniq_sp": res_ju.unique_pitchers,
                        "uniq_stacks": res_ju.unique_primary_stacks,
                    }
                )
        print(
            f"  [{d_i:2d}/{len(clean_dates)}] {dt} ({n_games:2d}g, {len(elig):3d}p, "
            f"dupe={field_res.duplicate_rate:.2%}, mae={field_res.ownership_mae:.2%}): {time.perf_counter()-t0:.1f}s"
        )

    out_df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "data" / "backtest" / "joint_selector_2026_clean_benchmark.csv"
    out_df.to_csv(out_csv, index=False)

    summary = (
        out_df.groupby(["sleeve", "k_target", "method", "bankroll_dollars"], as_index=False)
        .agg(
            slates=("date", "nunique"),
            min_n_selected=("n_selected", "min"),
            avg_best=("actual_best", "mean"),
            avg_pct_ceil=("actual_pct_ceil", "mean"),
            avg_top3=("actual_top3_mean", "mean"),
            avg_in_roi=("insample_roi", "mean"),
            avg_oos_ev=("oos_ev", "mean"),
            avg_oos_roi=("oos_roi", "mean"),
            avg_p_profit=("p_profit", "mean"),
            avg_p_2x=("p_2x", "mean"),
            avg_p_top_hit=("p_top_hit", "mean"),
            avg_cvar10_mult=("cvar10_mult", "mean"),
            avg_overlap=("overlap", "mean"),
            avg_uniq_sp=("uniq_sp", "mean"),
            avg_uniq_stacks=("uniq_stacks", "mean"),
        )
        .sort_values(["sleeve", "bankroll_dollars"])
    )
    sum_csv = REPO_ROOT / "data" / "backtest" / "joint_selector_2026_clean_summary.csv"
    summary.to_csv(sum_csv, index=False)

    print(f"\nCompleted {len(clean_dates)}-slate clean pre-lock benchmark in {time.perf_counter() - t_all:.1f}s")
    print("\n=== Clean Pre-Lock Head-to-Head Summary (19 slates x 4 sleeves, K=150 MME / K=20 Small-SE) ===")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    run_benchmark()
