"""23-slate real-salary head-to-head benchmark: Joint Concave-Utility E[log(B+W)] vs Pure OOS-EV vs 2026 Legacy.

Runs on all 23 real-salary 2026 FanDuel MLB slates (data/backtest/player_games_with_salaries.csv.gz)
using our Phase 2 RTX 5070 4-regime GPU ensemble + OOS gate and Phase 3 stratified HiGHS pool
to sweep B multiples per sleeve tier (nickel_150, quarter_150, small_mid_gpp, se_20max) and lock
data-validated default B per sleeve.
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

SLEEVE_SPECS = (
    ("nickel_150", 0.05, 20),
    ("quarter_150", 0.25, 20),
    ("small_mid_gpp", 3.00, 20),
    ("se_20max", 5.00, 20),
)
B_MULTS = (0.5, 1.0, 1.5, 2.0, 4.0, 8.0)


def run_benchmark() -> pd.DataFrame:
    t_all = time.perf_counter()
    df_all = pd.read_csv(REPO_ROOT / "data" / "backtest" / "player_games_with_salaries.csv.gz")
    ceilings_df = pd.read_csv(REPO_ROOT / "data" / "backtest" / "portfolio_backtest_ceilings.csv")
    ceil_map = dict(zip(ceilings_df["date"].astype(str), ceilings_df["perfect_ceiling"].astype(float)))
    legacy_summary = pd.read_csv(REPO_ROOT / "data" / "backtest" / "portfolio_backtest_baseline_summary.csv")

    matched_dates = sorted(df_all.loc[df_all["salary_matched"] == True, "date"].astype(str).unique().tolist())
    print(f"Benchmarking {len(matched_dates)} real-salary 2026 slates on RTX 5070...")

    rows: List[Dict[str, object]] = []
    for d_i, dt in enumerate(matched_dates, start=1):
        t0 = time.perf_counter()
        slate = df_all[(df_all["date"].astype(str) == dt) & (df_all["salary_matched"] == True)].copy().reset_index(drop=True)
        slate["fd_player_id"] = slate["fd_player_id"].astype(str)
        slate["proj_fd_mean"] = pd.to_numeric(slate["proj_raw_bpp"], errors="coerce").fillna(0.0)
        slate["proj_market_anchored"] = pd.to_numeric(slate["proj_calibrated_config"], errors="coerce").fillna(slate["proj_fd_mean"])
        own = estimate_structural_ownership(slate, slate)
        slate["proj_fd_ownership"] = slate["fd_player_id"].map(own).fillna(0.005)

        n_games = count_slate_games(slate)
        prof = classify_slate_size(max(2, n_games))
        pool = build_stratified_candidate_pool(
            slate,
            target_pool_size=min(750, prof.target_pool_size),
            profile=prof,
            max_workers=4,
            seed=2027 + d_i,
        )
        elig = pool.eligible_players
        actual_pts = pd.to_numeric(elig["actual_fd_points"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        cand_actual_scores = actual_pts[pool.lineups_idx].sum(axis=1)
        ceil = ceil_map.get(dt, float(cand_actual_scores.max()))

        field_res = generate_mlb_field_fast(
            elig,
            candidate_lineups_idx=pool.lineups_idx,
            field_size=20_000,
            tier="quarter_150",
            seed=2027 + d_i,
        )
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
            oos_iters=4_000,
            retain_draws_per_regime=1_500,
            device="auto",
            base_seed=202700 + d_i * 100,
        )
        n_c = field_res.n_candidates
        cand_idx_eff = field_res.all_lineups_idx[:n_c]
        cand_actual_eff = actual_pts[cand_idx_eff].sum(axis=1)

        for sleeve_tier, fee, k_lu in SLEEVE_SPECS:
            pm = sim["payout_matrices"][sleeve_tier]
            oos_ev = getattr(sim["oos"], f"ev_{sleeve_tier}")[:n_c]

            # 1. Pure OOS-EV + Hard Caps
            cfg_ev = SleeveUtilityConfig(
                sleeve_tier=sleeve_tier,
                entry_fee=fee,
                n_lineups=k_lu,
                b_mult=2.0,
                max_pitcher_exposure=prof.max_pitcher_exposure,
                max_batter_exposure=prof.max_batter_exposure,
                max_stack_exposure=prof.max_stack_exposure,
                min_uniques=prof.min_uniques_mme,
                device="auto",
            )
            res_ev = select_portfolio_pure_ev(pm, oos_ev, cand_idx_eff, elig, cfg_ev)
            assert res_ev.n_selected == k_lu, f"{dt} {sleeve_tier} pure_oos_ev selected {res_ev.n_selected} != {k_lu}"
            sc_ev = cand_actual_eff[res_ev.selected_indices]
            rows.append(
                {
                    "date": dt,
                    "n_games": n_games,
                    "sleeve": sleeve_tier,
                    "method": "pure_oos_ev",
                    "b_mult": 0.0,
                    "n_selected": res_ev.n_selected,
                    "actual_best": float(sc_ev.max()),
                    "actual_pct_ceil": float(sc_ev.max() / max(1.0, ceil) * 100.0),
                    "actual_top3_mean": float(np.sort(sc_ev)[-3:].mean()),
                    "actual_mean": float(sc_ev.mean()),
                    "sim_roi": res_ev.portfolio_roi,
                    "oos_ev": res_ev.oos_mean_ev_mult,
                    "p_profit": res_ev.p_profit,
                    "p_2x": res_ev.p_2x,
                    "p_top_hit": res_ev.p_top_hit,
                    "cvar10_mult": res_ev.cvar_10_dollars / max(1e-9, res_ev.buyin_dollars),
                    "overlap": res_ev.mean_pairwise_overlap,
                    "uniq_sp": res_ev.unique_pitchers,
                    "uniq_stacks": res_ev.unique_primary_stacks,
                }
            )

            # 2. Joint Concave-Utility E[log(B + W)] sweep
            for bm in B_MULTS:
                cfg_ju = SleeveUtilityConfig(
                    sleeve_tier=sleeve_tier,
                    entry_fee=fee,
                    n_lineups=k_lu,
                    b_mult=bm,
                    max_pitcher_exposure=prof.max_pitcher_exposure,
                    max_batter_exposure=prof.max_batter_exposure,
                    max_stack_exposure=prof.max_stack_exposure,
                    min_uniques=prof.min_uniques_mme,
                    device="auto",
                )
                res_ju = select_portfolio_joint_utility(pm, oos_ev, cand_idx_eff, elig, cfg_ju)
                assert res_ju.n_selected == k_lu, f"{dt} {sleeve_tier} B={bm} selected {res_ju.n_selected} != {k_lu}"
                sc_ju = cand_actual_eff[res_ju.selected_indices]
                rows.append(
                    {
                        "date": dt,
                        "n_games": n_games,
                        "sleeve": sleeve_tier,
                        "method": f"joint_B{bm:g}",
                        "b_mult": bm,
                        "n_selected": res_ju.n_selected,
                        "actual_best": float(sc_ju.max()),
                        "actual_pct_ceil": float(sc_ju.max() / max(1.0, ceil) * 100.0),
                        "actual_top3_mean": float(np.sort(sc_ju)[-3:].mean()),
                        "actual_mean": float(sc_ju.mean()),
                        "sim_roi": res_ju.portfolio_roi,
                        "oos_ev": res_ju.oos_mean_ev_mult,
                        "p_profit": res_ju.p_profit,
                        "p_2x": res_ju.p_2x,
                        "p_top_hit": res_ju.p_top_hit,
                        "cvar10_mult": res_ju.cvar_10_dollars / max(1e-9, res_ju.buyin_dollars),
                        "overlap": res_ju.mean_pairwise_overlap,
                        "uniq_sp": res_ju.unique_pitchers,
                        "uniq_stacks": res_ju.unique_primary_stacks,
                    }
                )
        print(f"  [{d_i:2d}/{len(matched_dates)}] {dt} ({n_games:2d}g, {len(elig):3d}p): {time.perf_counter()-t0:.1f}s")

    out_df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "data" / "backtest" / "joint_selector_2026_benchmark.csv"
    out_df.to_csv(out_csv, index=False)

    summary = (
        out_df.groupby(["sleeve", "method", "b_mult"], as_index=False)
        .agg(
            slates=("date", "nunique"),
            min_n_selected=("n_selected", "min"),
            avg_best=("actual_best", "mean"),
            avg_pct_ceil=("actual_pct_ceil", "mean"),
            avg_top3=("actual_top3_mean", "mean"),
            avg_sim_roi=("sim_roi", "mean"),
            avg_oos_ev=("oos_ev", "mean"),
            avg_p_profit=("p_profit", "mean"),
            avg_p_2x=("p_2x", "mean"),
            avg_p_top_hit=("p_top_hit", "mean"),
            avg_cvar10_mult=("cvar10_mult", "mean"),
            avg_overlap=("overlap", "mean"),
            avg_uniq_sp=("uniq_sp", "mean"),
            avg_uniq_stacks=("uniq_stacks", "mean"),
        )
        .sort_values(["sleeve", "b_mult"])
    )
    sum_csv = REPO_ROOT / "data" / "backtest" / "joint_selector_2026_summary.csv"
    summary.to_csv(sum_csv, index=False)

    print(f"\nCompleted 23-slate benchmark in {time.perf_counter() - t_all:.1f}s")
    print("\n=== 2026 Legacy Baseline Reference (20-lineup portfolios, 23 slates) ===")
    print(legacy_summary.to_string(index=False))
    print("\n=== Phase 3 Head-to-Head Summary (23 slates x 4 sleeves) ===")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    run_benchmark()
