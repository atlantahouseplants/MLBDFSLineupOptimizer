"""Canonical 2027 FanDuel MLB DFS Pipeline (single entry point).

Consolidates all legacy 2026 paths into one verified end-to-end flow:
  ingest (FD/BPP/Props/Own/Stances/Weather)
    -> build_pool (Stratified HiGHS 2,000-3,000 uniques)
    -> gpu_ensemble_sim (RTX 5070 4-regime 50k/100k + 10k Market-Anchored OOS)
    -> select_portfolio (Per-Sleeve Fee-Scaled Joint Concave-Utility E[log(B+W)])
    -> deal_and_export ((Pitcher, PrimaryStack) stride deal, positional FD CSV, latest-start UTIL, grading CSV)
    -> qc_validate (portfolio_qc_mlb hard exit 0/1 gate)

Replaces the retired non-simulated ``scripts/build_dual_contest.py`` path.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from portfolio_qc_mlb import validate_portfolio_csv
from slate_optimizer.ingestion.aliases import load_alias_map
from slate_optimizer.ingestion.ballparkpal import BallparkPalLoader
from slate_optimizer.ingestion.fanduel import FanduelCSVLoader
from slate_optimizer.ingestion.mlb_lineups_api import (
    MLBGameLineupState,
    apply_three_state_starter_gate,
    fetch_mlb_slate_lineup_states,
)
from slate_optimizer.ingestion.mlb_props_api import (
    apply_mlb_props_blend,
    fetch_mlb_props_frame,
    load_mlb_props_csv,
)
from slate_optimizer.ingestion.ownership_vendor import import_vendor_ownership
from slate_optimizer.ingestion.preflight import run_preflight
from slate_optimizer.ingestion.slate_builder import build_player_dataset
from slate_optimizer.ingestion.vegas import VegasLoader
from slate_optimizer.optimizer.dataset import build_optimizer_dataset
from slate_optimizer.optimizer.export import (
    FANDUEL_UPLOAD_COLUMNS,
    _lineup_to_row,
    deal_sleeve_lineups_stride,
    extract_template_player_pool,
    lineup_pitcher_and_primary_stack,
    write_fanduel_template_positional,
    write_grading_portfolio_csv,
)
from slate_optimizer.optimizer.pool_builder import build_stratified_candidate_pool
from slate_optimizer.optimizer.slate_profiles import (
    ContestBucket,
    classify_slate_size,
    count_slate_games,
    parse_template_book,
)
from slate_optimizer.optimizer.stances import (
    apply_stances_to_dataset,
    apply_weather_flags_to_dataset,
    load_stances_csv,
    load_weather_flags_csv,
)
from slate_optimizer.projection.baseline import (
    ProjectionConfig,
    compute_baseline_projections,
    load_projection_config,
)
from slate_optimizer.simulation.field_generator_fast import generate_mlb_field_fast
from slate_optimizer.simulation.gpu_kernel import build_mlb_game_specs, run_mlb_ensemble_gpu
from slate_optimizer.simulation.joint_selector import (
    DEFAULT_BANKROLL_DOLLARS,
    DEFAULT_SELECTION_METHOD,
    SleeveUtilityConfig,
    select_portfolio,
)


def _ingest_backtest_slate(backtest_date: str) -> pd.DataFrame:
    bt_path = REPO_ROOT / "data" / "backtest" / "player_games_with_salaries.csv.gz"
    if not bt_path.exists():
        raise FileNotFoundError(f"Backtest dataset not found: {bt_path}")
    df_all = pd.read_csv(bt_path)
    slate = df_all[(df_all["date"].astype(str) == str(backtest_date)) & (df_all["salary_matched"] == True)].copy()
    if slate.empty:
        raise ValueError(f"No real-salary backtest rows found for date={backtest_date}")
    slate = slate.reset_index(drop=True)
    slate["fd_player_id"] = slate["fd_player_id"].astype(str).str.strip()
    slate["proj_fd_mean"] = pd.to_numeric(slate["proj_raw_bpp"], errors="coerce").fillna(0.0)
    slate["proj_market_anchored"] = pd.to_numeric(slate["proj_calibrated_config"], errors="coerce").fillna(
        slate["proj_fd_mean"]
    )
    slate["proj_fd_ceiling"] = slate["proj_fd_mean"] * 1.45
    return slate


def _ingest_template_dry_run_pool(template_path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Build a dry-run player dataset directly from a FanDuel template's embedded player table."""
    ref_df, id_to_token = extract_template_player_pool(template_path)
    if ref_df.empty:
        raise ValueError(f"Could not extract embedded player reference table from {template_path}")

    df = ref_df.copy()
    roles = df["player_type"].astype(str).str.lower()
    inj = df["injury_indicator"].fillna("").astype(str).str.upper().str.strip()
    is_out = inj.isin({"O", "OUT", "IL", "IL10", "IL15", "IL60", "SUSP", "NA"})
    df = df[(~is_out) & (df["salary"] > 0)].copy().reset_index(drop=True)

    # Pitchers: prefer FanDuel Probable Pitchers; fallback to top salary pitchers per team
    p_mask = df["player_type"] == "pitcher"
    prob_yes = p_mask & df["probable_pitcher"].fillna("").astype(str).str.upper().isin({"YES", "Y", "TRUE", "1"})
    if int(prob_yes.sum()) >= 4:
        keep_p = prob_yes
    else:
        top_p_idx = (
            df[p_mask]
            .sort_values("salary", ascending=False)
            .groupby("team_code", as_index=False)
            .head(1)
            .index
        )
        keep_p = df.index.isin(top_p_idx)

    # Batters: select top 9 per team by batting order / salary / FPPG so dry-run resembles a real lineup pool
    b_df = df[~p_mask].copy()
    b_df["_bo_sort"] = b_df["batting_order_position"].fillna(99)
    b_df["_rank_key"] = b_df["salary"] * 0.001 + b_df["fd_fppg"]
    top_b_idx = (
        b_df.sort_values(["team_code", "_bo_sort", "_rank_key"], ascending=[True, True, False])
        .groupby("team_code", as_index=False)
        .head(9)
        .index
    )
    keep_b = df.index.isin(top_b_idx)

    active = df[keep_p | keep_b].copy().reset_index(drop=True)
    is_p = active["player_type"] == "pitcher"
    sal = active["salary"].astype(float)
    fppg = pd.to_numeric(active["fd_fppg"], errors="coerce").fillna(0.0)

    # Blend salary-implied mean with FPPG for clean dry-run projections (clearly tagged non-BPP)
    sal_implied_p = np.clip(12.0 + (sal - 5500.0) * 0.0046, 16.0, 46.0)
    sal_implied_b = np.clip(5.2 + (sal - 2000.0) * 0.0034, 5.5, 16.5)
    base_p = np.where(fppg > 5.0, 0.55 * sal_implied_p + 0.45 * np.clip(fppg, 12.0, 48.0), sal_implied_p)
    base_b = np.where(fppg > 1.0, 0.55 * sal_implied_b + 0.45 * np.clip(fppg, 4.0, 17.0), sal_implied_b)
    active["proj_fd_mean"] = np.where(is_p, base_p, base_b)
    active["proj_market_anchored"] = active["proj_fd_mean"]
    active["proj_fd_ceiling"] = active["proj_fd_mean"] * 1.45
    active["bpp_innings"] = np.where(is_p, np.clip(4.6 + (sal - 6500.0) * 0.00035, 4.5, 6.6), np.nan)
    active["bpp_home_run_probability"] = np.where(~is_p, np.clip(0.04 + (sal - 2200.0) * 0.00006, 0.03, 0.24), np.nan)
    active["bpp_hit_probability"] = np.where(~is_p, 0.64, np.nan)
    active["is_confirmed_lineup"] = True
    return active, id_to_token


def _ingest_live_bpp_slate(
    bpp_dir: Path,
    slate_date: str,
    fanduel_csv: Optional[Path],
    template_path: Optional[Path],
    *,
    vegas_csv: Optional[Path] = None,
    skip_live_lineups: bool = False,
    skip_preflight: bool = False,
    lineup_states: Optional[Sequence[MLBGameLineupState]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, object]]:
    """Ingest a live BallparkPal slate with date-pinned loading, Vegas, preflight, and starter gate."""
    bundle = BallparkPalLoader(bpp_dir).load_date_pinned_bundle(slate_date)
    id_to_token: Dict[str, str] = {}
    fd_source_path: Optional[Path] = None
    if fanduel_csv is not None:
        fd_source_path = Path(fanduel_csv)
        fd_players = FanduelCSVLoader(fd_source_path).load().players
        if template_path is not None:
            _, id_to_token = extract_template_player_pool(template_path)
    elif template_path is not None:
        fd_source_path = Path(template_path)
        fd_players, id_to_token = extract_template_player_pool(template_path)
    else:
        raise ValueError("Provide --fanduel or --template alongside --bpp-dir.")

    # Load date-pinned vegas_lines_<date>.csv when present
    vegas_path: Optional[Path] = None
    if vegas_csv is not None:
        vegas_path = Path(vegas_csv)
    else:
        auto_vegas = Path(bpp_dir) / f"vegas_lines_{slate_date}.csv"
        if auto_vegas.exists():
            vegas_path = auto_vegas
    vegas_lines = VegasLoader(vegas_path).load() if vegas_path is not None and vegas_path.exists() else None

    # Enforce hard preflight gate before building projections/lineups
    preflight_report = run_preflight(
        fd_players,
        fd_path=fd_source_path,
        bpp_games=bundle.games if not bundle.games.empty else None,
        vegas_games=vegas_lines.games if vegas_lines is not None else None,
        expected_date=slate_date,
    )
    if not skip_preflight:
        preflight_report.raise_if_blocking()

    alias_path = REPO_ROOT / "config" / "player_aliases.json"
    alias_map = load_alias_map(alias_path) if alias_path.exists() else None

    combined, merge_diag = build_player_dataset(bundle, fd_players, alias_map=alias_map)

    if vegas_lines is not None and not vegas_lines.team_totals.empty:
        vegas_totals = vegas_lines.team_totals.drop_duplicates(
            subset=["team_code", "opponent_code"]
        )
        combined = combined.merge(
            vegas_totals,
            on=["team_code", "opponent_code"],
            how="left",
        )

    # Keep Regimes 1-2 (raw BPP) cleanly separated from Regimes 3-4 (calibrated market-anchored)
    raw_projs = compute_baseline_projections(combined, config=ProjectionConfig.raw_bpp())
    mkt_projs = compute_baseline_projections(combined, config=load_projection_config())

    dataset = build_optimizer_dataset(combined, raw_projs)
    dataset["proj_raw_bpp"] = dataset["proj_fd_mean"].astype(float)
    mkt_map = mkt_projs.set_index("fd_player_id")["proj_fd_mean"].to_dict()
    dataset["proj_market_anchored"] = (
        dataset["fd_player_id"].astype(str).map(mkt_map).fillna(dataset["proj_fd_mean"]).astype(float)
    )

    # Live MLB Stats API 3-state confirmed-lineup starter gate (doubleheader-safe)
    lineup_gate_summary: Dict[str, object] = {"status": "skipped"}
    states: Sequence[MLBGameLineupState] = []
    if lineup_states is not None:
        states = list(lineup_states)
        lineup_gate_summary = {"status": "injected", "games": len(states)}
    elif not skip_live_lineups:
        allowed_pks: Optional[List[int]] = None
        if "game_pk" in dataset.columns:
            pks = pd.to_numeric(dataset["game_pk"], errors="coerce").dropna()
            pks = pks[pks > 0]
            if not pks.empty:
                allowed_pks = sorted({int(x) for x in pks.tolist()})
        try:
            states = fetch_mlb_slate_lineup_states(
                game_date=date.fromisoformat(slate_date),
                allowed_game_pks=allowed_pks,
            )
            lineup_gate_summary = {"status": "live_fetched", "games": len(states)}
        except Exception as exc:
            warnings.warn(f"Live MLB Stats API lineup fetch failed ({exc}); proceeding without live starter gate.", stacklevel=2)
            lineup_gate_summary = {"status": f"error: {exc}", "games": 0}

    if states:
        dataset, gate_counts = apply_three_state_starter_gate(dataset, states)
        lineup_gate_summary["counts"] = gate_counts

    ingest_meta: Dict[str, object] = {
        "vegas_csv": str(vegas_path.resolve()) if vegas_path is not None else None,
        "vegas_games": int(len(vegas_lines.games)) if vegas_lines is not None else 0,
        "preflight_ok": preflight_report.ok,
        "preflight_warnings": [i.message for i in preflight_report.warnings],
        "merge_diagnostics": merge_diag.as_dict(),
        "lineup_gate": lineup_gate_summary,
    }
    return dataset, id_to_token, ingest_meta


def run_canonical_mlb_slate(
    *,
    slate_date: str,
    template_path: Optional[Path] = None,
    backtest_date: Optional[str] = None,
    bpp_dir: Optional[Path] = None,
    fanduel_csv: Optional[Path] = None,
    vegas_csv: Optional[Path] = None,
    props_csv: Optional[Path] = None,
    fetch_live_props: bool = False,
    vendor_own_csv: Optional[Path] = None,
    stances_csv: Optional[Path] = None,
    allow_unmatched_stances: bool = False,
    weather_flags_csv: Optional[Path] = None,
    skip_live_lineups: bool = False,
    skip_preflight: bool = False,
    lineup_states: Optional[Sequence[MLBGameLineupState]] = None,
    pool_size: Optional[int] = None,
    field_size: int = 50_000,
    total_draws: int = 50_000,
    oos_draws: int = 10_000,
    selection_method: str = DEFAULT_SELECTION_METHOD,
    bankroll_dollars: float = DEFAULT_BANKROLL_DOLLARS,
    b_mult_override: Optional[float] = None,
    device: str = "auto",
    out_dir: Path = REPO_ROOT / "output",
    export_dir: Path = REPO_ROOT / "exports",
    seed: int = 2027,
) -> Dict[str, object]:
    """Execute the full canonical 2027 MLB DFS pipeline and hard QC gate."""
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    export_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    # 1. INGEST
    id_to_token: Dict[str, str] = {}
    ingest_meta: Dict[str, object] = {}
    if backtest_date is not None:
        players_df = _ingest_backtest_slate(backtest_date)
        source_mode = f"backtest:{backtest_date}"
        if template_path is not None:
            _, id_to_token = extract_template_player_pool(template_path)
    elif bpp_dir is not None:
        players_df, id_to_token, ingest_meta = _ingest_live_bpp_slate(
            bpp_dir,
            slate_date,
            fanduel_csv,
            template_path,
            vegas_csv=vegas_csv,
            skip_live_lineups=skip_live_lineups,
            skip_preflight=skip_preflight,
            lineup_states=lineup_states,
        )
        source_mode = f"live_bpp:{bpp_dir.name}"
    elif template_path is not None:
        players_df, id_to_token = _ingest_template_dry_run_pool(template_path)
        source_mode = f"template_fppg_dry_run:{template_path.name}"
    else:
        raise ValueError("Specify one of --backtest-date, --bpp-dir, or --template.")

    # Sportsbook MLB props overlay (graceful fallback to Vegas market_ratio when absent)
    props_df = pd.DataFrame()
    if props_csv is not None:
        props_df = load_mlb_props_csv(props_csv)
    elif fetch_live_props:
        props_df = fetch_mlb_props_frame()
    players_df, props_stats = apply_mlb_props_blend(
        players_df,
        props_df,
        base_proj_col="proj_market_anchored" if "proj_market_anchored" in players_df.columns else "proj_fd_mean",
        out_proj_col="proj_market_anchored",
    )

    # Vendor-agnostic projected ownership with automatic structural-model fallback
    own_res = import_vendor_ownership(players_df, players_df, vendor_csv=vendor_own_csv)
    players_df["proj_fd_ownership"] = (
        players_df["fd_player_id"].astype(str).map(own_res.ownership.to_dict()).fillna(0.005)
    )

    # Stances (stances_YYYY-MM-DD.csv) and Weather Flags (weather_flags_YYYY-MM-DD.csv)
    stances = load_stances_csv(stances_csv) if stances_csv is not None else []
    players_df, matched_stances, unmatched_stances = apply_stances_to_dataset(players_df, stances)
    if unmatched_stances and not allow_unmatched_stances:
        raise ValueError(
            f"Unmatched stances rows ({len(unmatched_stances)}): {unmatched_stances}. "
            "Fix player names/team/pos or pass --allow-unmatched-stances to override."
        )
    wflags = load_weather_flags_csv(weather_flags_csv) if weather_flags_csv is not None else []
    players_df, weather_summary = apply_weather_flags_to_dataset(players_df, wflags)

    # Parse dynamic contest book from FanDuel template (or default 300-entry 2-sleeve book)
    if template_path is not None:
        buckets, total_template_entries = parse_template_book(template_path)
    else:
        buckets = [
            ContestBucket("sim-nickel-150", "Nickel 150-Max", 0.05, 150, "nickel_150", "nickel_150"),
            ContestBucket("sim-quarter-150", "Quarter 150-Max", 0.25, 150, "quarter_150", "quarter_150"),
        ]
        total_template_entries = 300

    n_games = count_slate_games(players_df)
    profile = classify_slate_size(max(2, n_games))
    t_ingest = time.perf_counter() - t_start

    # 2. BUILD STRATIFIED HIGHS CANDIDATE POOL
    pool = build_stratified_candidate_pool(
        players_df,
        target_pool_size=pool_size if pool_size is not None else profile.target_pool_size,
        profile=profile,
        max_workers=6,
        seed=seed,
    )
    elig_df = pool.eligible_players
    n_cand = len(pool.lineups)

    # 3. VECTORIZED FIELD + RTX 5070 4-REGIME GPU ENSEMBLE + 10K OOS GATE
    # Choose primary large-field tier from template book (default quarter_150)
    primary_tier = buckets[0].sleeve_tier if buckets else "quarter_150"
    field_res = generate_mlb_field_fast(
        elig_df,
        candidate_lineups_idx=pool.lineups_idx,
        field_size=int(field_size),
        tier=primary_tier,
        seed=seed,
    )
    # Build dedicated sharp-tier opponent fields (N=1,500-5,000) for small_mid_gpp and se_20max
    # rather than scoring them against a 50k Nickel field.
    sm_field = generate_mlb_field_fast(
        elig_df,
        candidate_lineups_idx=None,
        field_size=min(4_000, max(1_500, int(field_size))),
        tier="small_mid_gpp",
        seed=seed + 101,
    )
    se_field = generate_mlb_field_fast(
        elig_df,
        candidate_lineups_idx=None,
        field_size=min(2_000, max(1_500, int(field_size))),
        tier="se_20max",
        seed=seed + 202,
    )
    tier_opp_fields = {
        "small_mid_gpp": (sm_field.all_lineups_idx, sm_field.field_counts),
        "se_20max": (se_field.all_lineups_idx, se_field.field_counts),
    }

    raw_specs = build_mlb_game_specs(elig_df, proj_col="proj_fd_mean")
    mkt_specs = build_mlb_game_specs(elig_df, proj_col="proj_market_anchored")
    iters_per_regime = max(500, int(total_draws) // 4)
    retain_per_reg = min(2_500, iters_per_regime)

    sim_res = run_mlb_ensemble_gpu(
        field_res.all_lineups_idx,
        field_res.field_counts,
        raw_specs,
        mkt_specs,
        len(elig_df),
        n_candidates=field_res.n_candidates,
        iters_per_regime=iters_per_regime,
        oos_iters=int(oos_draws),
        retain_draws_per_regime=retain_per_reg,
        tier_opponent_fields=tier_opp_fields,
        player_projections=pd.to_numeric(elig_df["proj_market_anchored"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        device=device,
        base_seed=seed * 100,
    )

    # Rebuild LineupResult alignment strictly matching field_res.all_lineups_idx[:field_res.n_candidates]
    cand_n_eff = field_res.n_candidates
    cand_idx_eff = field_res.all_lineups_idx[:cand_n_eff]
    # Map sorted candidate tuple -> original LineupResult
    orig_map = {tuple(int(x) for x in np.sort(pool.lineups_idx[i])): pool.lineups[i] for i in range(n_cand)}
    cand_lineups_eff = [orig_map[tuple(int(x) for x in np.sort(cand_idx_eff[i]))] for i in range(cand_n_eff)]

    # 4. PER-SLEEVE JOINT CONCAVE-UTILITY SELECTION E[log(B + W)]
    stance_min_map = {pid: r.min_pct for pid, r in matched_stances.items() if r.min_pct > 0}
    stance_max_map = {pid: r.max_pct for pid, r in matched_stances.items()}

    buckets_by_sleeve: Dict[str, List[ContestBucket]] = defaultdict(list)
    for b in buckets:
        buckets_by_sleeve[b.sleeve_tier].append(b)

    sleeve_reports: Dict[str, Dict[str, object]] = {}
    contest_lineup_rows: Dict[str, List[List[str]]] = {}
    contest_lineup_meta: Dict[str, List[Tuple[int, str, float]]] = {}

    for sleeve_tier, s_buckets in buckets_by_sleeve.items():
        total_sleeve_entries = sum(b.n_entries for b in s_buckets)
        # Scale unique count cleanly on small/mid slates (never forcing bad stacks!)
        if sleeve_tier in ("nickel_150", "quarter_150"):
            n_unique_target = min(total_sleeve_entries, profile.max_mme_uniques, cand_n_eff)
        else:
            n_unique_target = min(total_sleeve_entries, cand_n_eff)
        # Ensure every single contest can be filled with 0 intra-contest duplicates
        max_single_contest = max(b.n_entries for b in s_buckets)
        n_unique_target = min(cand_n_eff, max(n_unique_target, max_single_contest))

        avg_fee = float(sum(b.entry_fee * b.n_entries for b in s_buckets) / max(1, total_sleeve_entries))
        cfg = SleeveUtilityConfig(
            sleeve_tier=sleeve_tier,
            entry_fee=avg_fee,
            n_lineups=n_unique_target,
            bankroll_dollars=None if b_mult_override is not None else float(bankroll_dollars),
            b_mult=b_mult_override,
            max_pitcher_exposure=profile.max_pitcher_exposure,
            max_batter_exposure=profile.max_batter_exposure,
            max_stack_exposure=profile.max_stack_exposure,
            min_uniques=profile.min_uniques_mme if n_unique_target > 20 else max(2, profile.min_uniques_mme),
            stance_min_exposures=stance_min_map,
            stance_max_exposures=stance_max_map,
            device=device,
        )
        pm = sim_res["payout_matrices"][sleeve_tier]
        in_ev = sim_res["ensemble"][f"ev_{sleeve_tier}"][:cand_n_eff]
        oos_ev = getattr(sim_res["oos"], f"ev_{sleeve_tier}")[:cand_n_eff]
        sel_res = select_portfolio(
            pm,
            oos_ev,
            cand_idx_eff,
            elig_df,
            cfg,
            method=selection_method,
            insample_ev_mult=in_ev,
        )

        sel_lineups = [cand_lineups_eff[i] for i in sel_res.selected_indices]
        sel_in_ev = [float(in_ev[i]) for i in sel_res.selected_indices]
        sel_oos = [float(oos_ev[i]) for i in sel_res.selected_indices]

        # 5a. Stride-deal by (Pitcher, PrimaryStack) using strictly IN-SAMPLE EV (zero OOS leakage!)
        c_counts = {b.contest_id: b.n_entries for b in s_buckets}
        dealt = deal_sleeve_lineups_stride(
            sel_lineups,
            c_counts,
            oos_evs=sel_in_ev,
            allow_repeat_across_contests=(n_unique_target < total_sleeve_entries) or profile.allow_cross_contest_repeat,
        )

        for b in s_buckets:
            idxs = dealt[b.contest_id]
            formatted_rows: List[List[str]] = []
            meta_list: List[Tuple[int, str, float]] = []
            for local_i in idxs:
                lu = sel_lineups[local_i]
                row_tokens = _lineup_to_row(lu.dataframe, enforce_latest_util=True, id_to_token=id_to_token)
                formatted_rows.append(row_tokens)
                meta_list.append((sel_res.selected_indices[local_i], sleeve_tier, sel_oos[local_i]))
            contest_lineup_rows[b.contest_id] = formatted_rows
            contest_lineup_meta[b.contest_id] = meta_list

        sleeve_reports[sleeve_tier] = {
            "method": sel_res.method,
            "contests": len(s_buckets),
            "total_entries": total_sleeve_entries,
            "unique_selected": sel_res.n_selected,
            "entry_fee": avg_fee,
            "b_mult": round(sel_res.b_mult, 2),
            "b_dollars": round(sel_res.b_dollars, 2),
            "buyin_dollars": round(sel_res.buyin_dollars, 2),
            "portfolio_roi": round(sel_res.portfolio_roi, 4),
            "oos_mean_ev": round(sel_res.oos_mean_ev_mult, 4),
            "p_profit": round(sel_res.p_profit, 4),
            "p_2x": round(sel_res.p_2x, 4),
            "p_top_hit": round(sel_res.p_top_hit, 4),
            "cvar_10_dollars": round(sel_res.cvar_10_dollars, 2),
            "mean_overlap": round(sel_res.mean_pairwise_overlap, 2),
            "unique_pitchers": sel_res.unique_pitchers,
            "unique_primary_stacks": sel_res.unique_primary_stacks,
            "stance_floors_met": sel_res.stance_floors_met,
            "stance_caps_respected": sel_res.stance_caps_respected,
        }

    # 5b. EXPORT POSITIONAL FANDUEL UPLOAD CSV + CANONICAL GRADING CSV
    upload_path = export_dir / f"fanduel_mlb_upload_{slate_date}.csv"
    grading_records: List[Dict[str, object]] = []
    bucket_by_cid = {b.contest_id: b for b in buckets}

    if template_path is not None:
        filled_n, total_entry_rows = write_fanduel_template_positional(
            template_path,
            upload_path,
            contest_lineup_rows,
        )
        # Walk template entry rows in exact order to build canonical grading CSV aligned 1:1
        cursors: Dict[str, int] = defaultdict(int)
        with open(template_path, newline="", encoding="utf-8-sig") as tfh:
            for row in csv.reader(tfh):
                if not row or not row[0].strip().strip('"').isdigit():
                    continue
                eid = row[0].strip().strip('"')
                cid = row[1].strip().strip('"')
                cur = cursors[cid]
                if cur >= len(contest_lineup_rows.get(cid, [])):
                    continue
                cursors[cid] += 1
                slots = contest_lineup_rows[cid][cur]
                cand_i, slv, oos_v = contest_lineup_meta[cid][cur]
                lu = cand_lineups_eff[cand_i]
                p_id, prim_st = lineup_pitcher_and_primary_stack(lu)
                p_rows = lu.dataframe[lu.dataframe["player_type"].str.lower() == "pitcher"]
                p_name = str(p_rows.iloc[0]["full_name"]) if not p_rows.empty else ""
                b = bucket_by_cid[cid]
                grading_records.append(
                    {
                        "entry_id": eid,
                        "contest_id": cid,
                        "contest_name": b.contest_name,
                        "entry_fee": b.entry_fee,
                        "sleeve": slv,
                        "P": slots[0],
                        "C/1B": slots[1],
                        "2B": slots[2],
                        "3B": slots[3],
                        "SS": slots[4],
                        "OF1": slots[5],
                        "OF2": slots[6],
                        "OF3": slots[7],
                        "UTIL": slots[8],
                        "salary": lu.total_salary,
                        "proj_mean": round(lu.total_projection, 2),
                        "oos_ev": round(oos_v, 4),
                        "pitcher_id": p_id,
                        "pitcher_name": p_name,
                        "primary_stack": prim_st,
                    }
                )
    else:
        # Standalone non-template export (e.g. backtest replay)
        out_rows: List[List[str]] = [["entry_id", "contest_id", "contest_name", "entry_fee"] + FANDUEL_UPLOAD_COLUMNS]
        eid_counter = 900000001
        for b in buckets:
            for cur, slots in enumerate(contest_lineup_rows.get(b.contest_id, [])):
                eid = str(eid_counter)
                eid_counter += 1
                out_rows.append([eid, b.contest_id, b.contest_name, f"{b.entry_fee:.2f}"] + slots)
                cand_i, slv, oos_v = contest_lineup_meta[b.contest_id][cur]
                lu = cand_lineups_eff[cand_i]
                p_id, prim_st = lineup_pitcher_and_primary_stack(lu)
                p_rows = lu.dataframe[lu.dataframe["player_type"].str.lower() == "pitcher"]
                p_name = str(p_rows.iloc[0]["full_name"]) if not p_rows.empty else ""
                grading_records.append(
                    {
                        "entry_id": eid,
                        "contest_id": b.contest_id,
                        "contest_name": b.contest_name,
                        "entry_fee": b.entry_fee,
                        "sleeve": slv,
                        "P": slots[0],
                        "C/1B": slots[1],
                        "2B": slots[2],
                        "3B": slots[3],
                        "SS": slots[4],
                        "OF1": slots[5],
                        "OF2": slots[6],
                        "OF3": slots[7],
                        "UTIL": slots[8],
                        "salary": lu.total_salary,
                        "proj_mean": round(lu.total_projection, 2),
                        "oos_ev": round(oos_v, 4),
                        "pitcher_id": p_id,
                        "pitcher_name": p_name,
                        "primary_stack": prim_st,
                    }
                )
        with open(upload_path, "w", newline="", encoding="utf-8") as ufh:
            csv.writer(ufh).writerows(out_rows)
        filled_n = len(grading_records)
        total_entry_rows = filled_n

    grading_path = write_grading_portfolio_csv(grading_records, out_dir / f"fd_portfolio_for_grading_{slate_date}.csv")
    players_out_path = out_dir / f"players_{slate_date}.csv"
    players_df.to_csv(players_out_path, index=False)

    # Persist GPU-scored candidate pool + float32 payout matrices with exact alignment keys
    # so the MLB Command Center UI (<2s Re-Balancer & Stress Tester) verifies 1:1 row/key parity on load.
    elig_pids = elig_df["fd_player_id"].astype(str).to_numpy()
    pool_rows: List[Dict[str, object]] = []
    lineup_keys: List[str] = []
    ens_res = sim_res["ensemble"]
    oos_res = sim_res["oos"]
    for ci in range(cand_n_eff):
        lu = cand_lineups_eff[ci]
        p_id, prim_st = lineup_pitcher_and_primary_stack(lu)
        p_rows = lu.dataframe[lu.dataframe["player_type"].str.lower() == "pitcher"]
        p_name = str(p_rows.iloc[0]["full_name"]) if not p_rows.empty else ""
        slots = _lineup_to_row(lu.dataframe, enforce_latest_util=True, id_to_token=id_to_token)
        lkey = "|".join(sorted(elig_pids[cand_idx_eff[ci]].tolist()))
        lineup_keys.append(lkey)
        pool_rows.append(
            {
                "cand_idx": ci,
                "lineup_key": lkey,
                "P": slots[0],
                "C/1B": slots[1],
                "2B": slots[2],
                "3B": slots[3],
                "SS": slots[4],
                "OF1": slots[5],
                "OF2": slots[6],
                "OF3": slots[7],
                "UTIL": slots[8],
                "salary": lu.total_salary,
                "proj_mean": round(lu.total_projection, 2),
                "pitcher_id": p_id,
                "pitcher_name": p_name,
                "primary_stack": prim_st,
                "win_pct": round(float(ens_res["win_pct"][ci]), 5),
                "top1_pct": round(float(ens_res["top1_pct"][ci]), 4),
                "cash21_pct": round(float(ens_res["cash21_pct"][ci]), 4),
                "ev_nickel_150": round(float(ens_res["ev_nickel_150"][ci]), 5),
                "ev_quarter_150": round(float(ens_res["ev_quarter_150"][ci]), 5),
                "ev_small_mid_gpp": round(float(ens_res["ev_small_mid_gpp"][ci]), 5),
                "ev_se_20max": round(float(ens_res["ev_se_20max"][ci]), 5),
                "oos_ev_nickel_150": round(float(oos_res.ev_nickel_150[ci]), 5),
                "oos_ev_quarter_150": round(float(oos_res.ev_quarter_150[ci]), 5),
                "oos_ev_small_mid_gpp": round(float(oos_res.ev_small_mid_gpp[ci]), 5),
                "oos_ev_se_20max": round(float(oos_res.ev_se_20max[ci]), 5),
            }
        )
    pool_out_path = out_dir / f"pool_{slate_date}.csv"
    pd.DataFrame(pool_rows).to_csv(pool_out_path, index=False)

    sim_npz_path = out_dir / f"sim_matrices_{slate_date}.npz"
    npz_payload: Dict[str, np.ndarray] = {
        "lineup_keys": np.asarray(lineup_keys, dtype="U256"),
        "cand_player_idx": cand_idx_eff.astype(np.int32),
        "player_ids": elig_pids.astype("U64"),
    }
    for curve_name, mat in sim_res["payout_matrices"].items():
        npz_payload[f"payout_{curve_name}"] = mat.astype(np.float32)
    np.savez_compressed(sim_npz_path, **npz_payload)

    # 6. HARD QC VALIDATOR GATE (portfolio_qc_mlb)
    qc_report = validate_portfolio_csv(
        upload_path,
        players_df=players_df,
        template_csv=template_path,
        stances_csv=stances_csv,
        weather_flags_csv=weather_flags_csv,
        allow_unmatched_stances=allow_unmatched_stances,
    )

    total_wall_s = time.perf_counter() - t_start
    resolved_template = str(Path(template_path).resolve()) if template_path is not None else None
    run_summary = {
        "slate_date": slate_date,
        "source_mode": source_mode,
        "template_csv": resolved_template,
        "ingest": ingest_meta,
        "n_games": n_games,
        "slate_profile": profile.name,
        "ownership_source": own_res.source_name,
        "props_matched": props_stats,
        "weather_summary": weather_summary,
        "unmatched_stances": unmatched_stances,
        "pool": {
            "n_candidates": cand_n_eff,
            "n_milp_seeds": pool.n_milp_seeds,
            "implied_total_floor": round(pool.implied_total_floor, 2),
            "excluded": pool.excluded_counts,
            "elapsed_s": round(pool.elapsed_s, 2),
        },
        "field": {
            "total_entries": field_res.total_entries,
            "unique_lineups": len(field_res.all_lineups_idx),
            "ownership_mae": round(field_res.ownership_mae, 4),
            "ownership_mae_warning": field_res.ownership_mae_warning,
            "elapsed_s": round(field_res.elapsed_s, 2),
        },
        "gpu_ensemble": {
            "device": sim_res["ensemble"]["device"],
            "total_draws": sim_res["ensemble"]["total_draws"],
            "oos_draws": sim_res["ensemble"]["oos_draws"],
            "peak_vram_mb": sim_res["ensemble"]["peak_vram_mb"],
            "elapsed_s": sim_res["ensemble"]["total_elapsed_s"],
            "field_too_weak_warning": sim_res["ensemble"]["field_too_weak_warning"],
            "field_realism_note": sim_res["ensemble"]["field_realism_note"],
        },
        "sleeves": sleeve_reports,
        "export": {
            "upload_csv": str(upload_path),
            "grading_csv": str(grading_path),
            "players_csv": str(players_out_path),
            "template_csv": resolved_template,
            "filled_entries": filled_n,
            "total_entry_rows": total_entry_rows,
        },
        "qc": {
            "passed": qc_report.passed,
            "hard_violations": qc_report.hard_violations,
            "warnings": qc_report.warnings,
        },
        "timings_s": {
            "ingest": round(t_ingest, 2),
            "pool": round(pool.elapsed_s, 2),
            "field": round(field_res.elapsed_s, 2),
            "gpu_sim": round(float(sim_res["ensemble"]["total_elapsed_s"]), 2),
            "total_wall": round(total_wall_s, 2),
        },
    }
    summary_path = out_dir / f"slate_run_{slate_date}_summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    run_summary["summary_json"] = str(summary_path)
    return run_summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical 2027 FanDuel MLB DFS pipeline.")
    ap.add_argument("--date", required=True, help="Slate date YYYY-MM-DD.")
    ap.add_argument("--template", type=Path, default=None, help="FanDuel entries-upload-template.csv.")
    ap.add_argument("--backtest-date", default=None, help="Replay a real-salary 2026 backtest date (YYYY-MM-DD).")
    ap.add_argument("--bpp-dir", type=Path, default=None, help="Directory with BallparkPal exports.")
    ap.add_argument("--fanduel", type=Path, default=None, help="Optional separate FanDuel players-list CSV.")
    ap.add_argument("--vegas-csv", type=Path, default=None, help="Optional Vegas lines CSV (defaults to bpp_dir/vegas_lines_<date>.csv).")
    ap.add_argument("--props-csv", type=Path, default=None, help="Optional saved MLB sportsbook props CSV.")
    ap.add_argument("--fetch-live-props", action="store_true", help="Fetch live props from fanduelapi.com/props/mlb.")
    ap.add_argument("--vendor-own", type=Path, default=None, help="Optional vendor projected-ownership CSV.")
    ap.add_argument("--stances", type=Path, default=None, help="Optional stances_YYYY-MM-DD.csv.")
    ap.add_argument("--allow-unmatched-stances", action="store_true", help="Allow unmatched stances rows without failing.")
    ap.add_argument("--weather-flags", type=Path, default=None, help="Optional weather_flags_YYYY-MM-DD.csv.")
    ap.add_argument("--skip-live-lineups", action="store_true", help="Skip live MLB Stats API lineup fetch (for offline/deterministic runs).")
    ap.add_argument("--skip-preflight", action="store_true", help="Bypass blocking preflight errors (debugging only).")
    ap.add_argument("--pool-size", type=int, default=None, help="Candidate pool size override.")
    ap.add_argument("--field-size", type=int, default=50_000, help="Simulated field size (50000 or 100000).")
    ap.add_argument("--draws", type=int, default=50_000, help="4-regime GPU ensemble draws (50000 or 100000).")
    ap.add_argument("--oos-draws", type=int, default=10_000, help="Unseen Market-Anchored + Shocks OOS gate draws.")
    ap.add_argument(
        "--selection-method",
        default=DEFAULT_SELECTION_METHOD,
        choices=["pure_ev", "joint_utility"],
        help="Portfolio selector (default: pure_ev, locked by clean 19-slate OOS benchmark).",
    )
    ap.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL_DOLLARS, help="Real dollar bankroll B for joint_utility E[log(B+W)].")
    ap.add_argument("--b-mult", type=float, default=None, help="Optional legacy buy-in multiple override for B.")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output")
    ap.add_argument("--export-dir", type=Path, default=REPO_ROOT / "exports")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)

    try:
        summary = run_canonical_mlb_slate(
            slate_date=args.date,
            template_path=args.template,
            backtest_date=args.backtest_date,
            bpp_dir=args.bpp_dir,
            fanduel_csv=args.fanduel,
            vegas_csv=args.vegas_csv,
            props_csv=args.props_csv,
            fetch_live_props=args.fetch_live_props,
            vendor_own_csv=args.vendor_own,
            stances_csv=args.stances,
            allow_unmatched_stances=args.allow_unmatched_stances,
            weather_flags_csv=args.weather_flags,
            skip_live_lineups=args.skip_live_lineups,
            skip_preflight=args.skip_preflight,
            pool_size=args.pool_size,
            field_size=args.field_size,
            total_draws=args.draws,
            oos_draws=args.oos_draws,
            selection_method=args.selection_method,
            bankroll_dollars=args.bankroll,
            b_mult_override=args.b_mult,
            device=args.device,
            out_dir=args.out_dir,
            export_dir=args.export_dir,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(
        f"=== MLB SLATE COMPLETE ({summary['slate_date']}, {summary['slate_profile']}, "
        f"{summary['n_games']}g) in {summary['timings_s']['total_wall']:.2f}s ==="
    )
    print(
        f"Pool: {summary['pool']['n_candidates']} uniques ({summary['pool']['n_milp_seeds']} MILP seeds) "
        f"in {summary['pool']['elapsed_s']}s | Field: {summary['field']['total_entries']:,} "
        f"(own_MAE={summary['field']['ownership_mae']*100:.2f}%, {summary['field']['elapsed_s']}s)"
    )
    print(
        f"GPU Ensemble ({summary['gpu_ensemble']['device']}): {summary['gpu_ensemble']['total_draws']:,} + "
        f"{summary['gpu_ensemble']['oos_draws']:,} OOS in {summary['gpu_ensemble']['elapsed_s']}s "
        f"| VRAM={summary['gpu_ensemble']['peak_vram_mb']} MB | {summary['gpu_ensemble']['field_realism_note']}"
    )
    for slv, rep in summary["sleeves"].items():
        print(
            f"  Sleeve [{slv}]: {rep['unique_selected']} uniques -> {rep['total_entries']} entries "
            f"(B={rep['b_mult']}x=${rep['b_dollars']}) | ROI={rep['portfolio_roi']:+.1%} "
            f"OOS_EV={rep['oos_mean_ev']:.3f} P(profit)={rep['p_profit']:.1%} "
            f"SPs={rep['unique_pitchers']} Stacks={rep['unique_primary_stacks']}"
        )
    print(f"Upload CSV : {summary['export']['upload_csv']}")
    print(f"Grading CSV: {summary['export']['grading_csv']}")
    qc_passed = bool(summary["qc"]["passed"])
    print(
        f"QC Gate    : {'PASS (0 violations)' if qc_passed else 'FAIL (' + str(len(summary['qc']['hard_violations'])) + ' violations)'}"
    )
    if not qc_passed:
        for v in summary["qc"]["hard_violations"][:15]:
            print(f"  [FAIL] {v}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
