"""23-slate real-salary FanDuel MLB portfolio backtest harness.

Evaluates lineup generation / selection strategies against actual 2026 MLB box scores
under exact FanDuel Classic constraints ($35,000 cap, exact position slot assignment,
max 4 hitters/team, 0 hitters vs own pitcher) and computes each slate's exact HiGHS
perfect legal lineup ceiling.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pulp import LpMaximize, LpProblem, lpSum

from slate_optimizer.optimizer.export import validate_fanduel_lineups
from slate_optimizer.optimizer.milp_backend import (
    active_solver_name,
    add_binary_var,
    add_continuous_unit_var,
    get_milp_solver,
    is_optimal_status,
    var_is_selected,
)
from slate_optimizer.optimizer.solver import (
    FANDUEL_ASSIGNMENT_SLOTS,
    MAX_HITTERS_PER_TEAM,
    SALARY_CAP,
    TOTAL_PLAYERS,
    LineupResult,
    _eligible_assignment_slots,
    generate_lineups,
)


@dataclass
class PerfectLineupResult:
    """Exact maximum-actual-points legal FanDuel MLB lineup for one slate."""

    date: str
    ceiling_points: float
    total_salary: int
    player_ids: List[str]
    player_names: List[str]
    solve_seconds: float
    dataframe: pd.DataFrame


@dataclass
class PortfolioBacktestReport:
    """Per-slate and aggregate results across real-salary 2026 MLB backtest slates."""

    per_slate: pd.DataFrame
    summary: pd.DataFrame
    ceilings: pd.DataFrame
    solver_name: str
    total_elapsed_seconds: float


def classify_prelock_slates(
    joined_df: pd.DataFrame,
    min_pregame_share: float = 0.50,
) -> Tuple[List[str], List[str]]:
    """Split matched backtest dates into ``(clean_prelock_dates, postlock_dates)``."""
    sm = joined_df[joined_df["salary_matched"].fillna(False).astype(bool)]
    clean: List[str] = []
    postlock: List[str] = []
    for dt, grp in sm.groupby(sm["date"].astype(str), sort=True):
        if "pregame_snapshot" not in grp.columns:
            clean.append(str(dt))
            continue
        share = float((grp["pregame_snapshot"] == True).mean())  # noqa: E712
        if share >= float(min_pregame_share):
            clean.append(str(dt))
        else:
            postlock.append(str(dt))
    return clean, postlock


def prepare_backtest_slate_pool(
    joined_df: pd.DataFrame,
    date: str,
    proj_col: str = "proj_calibrated_config",
    *,
    pitcher_max_exposure: float = 0.45,
    batter_max_exposure: float = 0.55,
    starters_only: bool = True,
    non_oracle_starters: bool = False,
    mask_postlock_vegas: bool = True,
) -> pd.DataFrame:
    """Build a solver-ready FanDuel MLB pool for one historical backtest date.

    - When ``mask_postlock_vegas=True`` (default), masks all ``vegas_*`` columns to NaN
      on any row where ``pregame_snapshot != True`` (preventing in-play Vegas leakage).
    - When ``non_oracle_starters=True``, avoids peeking at ``actual_started``: keeps all
      pre-lock confirmed/projected starters (``is_confirmed_lineup`` or ``bpp_points_fd > 0``)
      and scores players who did not actually play as ``0.0`` actual points.
    """
    mask = (
        (joined_df["date"].astype(str) == str(date))
        & (joined_df["in_fd_slate"].fillna(False).astype(bool))
        & (joined_df["salary_matched"].fillna(False).astype(bool))
        & (pd.to_numeric(joined_df["salary"], errors="coerce").fillna(0) > 0)
    )
    if non_oracle_starters:
        # Non-oracle starter pool: never filter on post-game actual_started!
        is_conf = (
            joined_df["is_confirmed_lineup"].fillna(False).astype(bool)
            if "is_confirmed_lineup" in joined_df.columns
            else pd.Series(False, index=joined_df.index)
        )
        has_bpp = pd.to_numeric(joined_df.get("bpp_points_fd"), errors="coerce").fillna(0.0) > 0.0
        mask &= is_conf | has_bpp
    elif starters_only and "actual_started" in joined_df.columns:
        mask &= joined_df["actual_started"].fillna(False).astype(bool)

    pool = joined_df.loc[mask].copy().reset_index(drop=True)
    if pool.empty:
        return pool

    # Mask post-lock Vegas columns to NaN so in-play lines never leak into backtests
    if mask_postlock_vegas and "pregame_snapshot" in pool.columns:
        postlock_m = pool["pregame_snapshot"] != True  # noqa: E712
        if bool(postlock_m.any()):
            for col in [c for c in pool.columns if c.startswith("vegas_")]:
                pool.loc[postlock_m, col] = np.nan
            # Also fall back to raw BPP on post-lock rows if proj_col used leaked Vegas
            if "proj_raw_bpp" in pool.columns and proj_col in pool.columns and proj_col != "proj_raw_bpp":
                pool.loc[postlock_m, proj_col] = pool.loc[postlock_m, "proj_raw_bpp"]

    pool["fd_player_id"] = pool["fd_player_id"].astype(str).str.strip()
    pool["player_type"] = pool["player_type"].astype(str).str.lower().str.strip()
    pool["team_code"] = pool["team_code"].astype(str).str.upper().str.strip()
    pool["opponent_code"] = pool["opponent_code"].astype(str).str.upper().str.strip()
    pool["salary"] = pd.to_numeric(pool["salary"], errors="coerce").fillna(0).astype(int)
    pool["actual_fd_points"] = pd.to_numeric(pool["actual_fd_points"], errors="coerce").fillna(0.0)

    if proj_col in pool.columns:
        proj_vals = pd.to_numeric(pool[proj_col], errors="coerce")
    else:
        proj_vals = pd.to_numeric(pool.get("bpp_points_fd"), errors="coerce")
    fallback = pd.to_numeric(pool.get("bpp_points_fd"), errors="coerce").fillna(0.0)
    pool["proj_fd_mean"] = proj_vals.fillna(fallback).fillna(0.0)

    pool["stack_key"] = pool["team_code"]
    pool["game_key"] = [
        "_vs_".join(sorted([t, o])) for t, o in zip(pool["team_code"], pool["opponent_code"])
    ]
    pool["default_max_exposure"] = np.where(
        pool["player_type"] == "pitcher",
        float(pitcher_max_exposure),
        float(batter_max_exposure),
    )
    # Deduplicate any accidental duplicate fd_player_id (e.g. two-way listing collisions)
    pool = pool.sort_values("proj_fd_mean", ascending=False).drop_duplicates("fd_player_id").reset_index(drop=True)
    return pool


def solve_perfect_mlb_lineup(
    slate_pool: pd.DataFrame,
    date: str = "",
    salary_cap: int = SALARY_CAP,
) -> Optional[PerfectLineupResult]:
    """Solve the exact maximum-actual-points legal FanDuel MLB lineup via HiGHS/MILP."""
    if slate_pool.empty or len(slate_pool) < TOTAL_PLAYERS:
        return None

    t0 = time.perf_counter()
    pool = slate_pool.reset_index(drop=True).copy()
    prob = LpProblem(f"perfect_mlb_{date}", LpMaximize)
    x = {idx: add_binary_var(prob, f"p_{idx}") for idx in pool.index}

    # Objective: maximize realized FanDuel points
    prob += lpSum(float(pool.at[idx, "actual_fd_points"]) * x[idx] for idx in x)
    # Salary cap & total roster size
    prob += lpSum(int(pool.at[idx, "salary"]) * x[idx] for idx in x) <= int(salary_cap)
    prob += lpSum(x.values()) == TOTAL_PLAYERS

    # Exact FanDuel slot assignment
    slot_vars: Dict[Tuple[int, str], object] = {}
    for idx, row in pool.iterrows():
        elig = _eligible_assignment_slots(row)
        if not elig:
            prob += x[idx] == 0
            continue
        p_slots = []
        for slot in elig:
            v = add_continuous_unit_var(prob, f"s_{idx}_{slot}")
            slot_vars[(idx, slot)] = v
            p_slots.append(v)
        prob += lpSum(p_slots) == x[idx]

    for slot in FANDUEL_ASSIGNMENT_SLOTS:
        vars_for_slot = [v for (_, s), v in slot_vars.items() if s == slot]
        if not vars_for_slot:
            return None
        prob += lpSum(vars_for_slot) == 1

    is_pitcher = pool["player_type"].str.lower() == "pitcher"
    is_batter = ~is_pitcher
    prob += lpSum(x[idx] for idx in pool.index[is_pitcher]) == 1
    prob += lpSum(x[idx] for idx in pool.index[is_batter]) == TOTAL_PLAYERS - 1

    # Max 4 hitters per team
    for team in pool.loc[is_batter, "team_code"].unique():
        t_idxs = pool.index[is_batter & (pool["team_code"] == team)]
        if len(t_idxs) > MAX_HITTERS_PER_TEAM:
            prob += lpSum(x[idx] for idx in t_idxs) <= MAX_HITTERS_PER_TEAM

    # Zero opposing hitters against selected pitcher
    for p_idx in pool.index[is_pitcher]:
        opp = str(pool.at[p_idx, "opponent_code"] or "")
        if not opp:
            continue
        opp_bats = pool.index[is_batter & (pool["team_code"] == opp)]
        if len(opp_bats) > 0:
            prob += lpSum(x[j] for j in opp_bats) <= (1 - x[p_idx]) * min(len(opp_bats), MAX_HITTERS_PER_TEAM)

    status = prob.solve(get_milp_solver(msg=False, time_limit=30))
    elapsed = time.perf_counter() - t0
    if not is_optimal_status(status):
        return None

    chosen = [idx for idx, var in x.items() if var_is_selected(var)]
    if len(chosen) != TOTAL_PLAYERS:
        return None

    lu_df = pool.loc[chosen].copy().reset_index(drop=True)
    return PerfectLineupResult(
        date=str(date),
        ceiling_points=float(lu_df["actual_fd_points"].sum()),
        total_salary=int(lu_df["salary"].sum()),
        player_ids=lu_df["fd_player_id"].astype(str).tolist(),
        player_names=lu_df["full_name"].astype(str).tolist(),
        solve_seconds=elapsed,
        dataframe=lu_df,
    )


def validate_backtest_lineups(
    lineups: Sequence[LineupResult],
    salary_cap: int = SALARY_CAP,
) -> List[str]:
    """Audit FanDuel MLB Classic hard invariants on a list of LineupResults."""
    errors: List[str] = []
    seen: set[frozenset[str]] = set()
    for i, lu in enumerate(lineups, start=1):
        ldf = lu.dataframe
        ids = frozenset(ldf["fd_player_id"].astype(str))
        if len(ldf) != TOTAL_PLAYERS or len(ids) != TOTAL_PLAYERS:
            errors.append(f"lineup {i}: expected 9 distinct players, got {len(ids)}")
        if int(ldf["salary"].sum()) > salary_cap:
            errors.append(f"lineup {i}: salary {int(ldf['salary'].sum())} > {salary_cap}")
        is_p = ldf["player_type"].astype(str).str.lower() == "pitcher"
        if int(is_p.sum()) != 1:
            errors.append(f"lineup {i}: expected 1 pitcher, got {int(is_p.sum())}")
        else:
            p_opp = str(ldf.loc[is_p, "opponent_code"].iloc[0])
            batters = ldf.loc[~is_p]
            if p_opp and (batters["team_code"].astype(str) == p_opp).any():
                errors.append(f"lineup {i}: batter facing own pitcher ({p_opp})")
            if not batters.empty and int(batters["team_code"].value_counts().max()) > MAX_HITTERS_PER_TEAM:
                errors.append(f"lineup {i}: >{MAX_HITTERS_PER_TEAM} hitters from one team")
        if ids in seen:
            errors.append(f"lineup {i}: duplicate lineup")
        seen.add(ids)

    for num, msg in validate_fanduel_lineups(lineups):
        errors.append(f"lineup {num}: slot assignment failed ({msg})")
    return errors


def score_lineups_against_actuals(
    lineups: Sequence[LineupResult],
    slate_pool: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate realized actual box-score FanDuel points for each generated lineup."""
    actual_map = dict(
        zip(
            slate_pool["fd_player_id"].astype(str),
            pd.to_numeric(slate_pool["actual_fd_points"], errors="coerce").fillna(0.0),
        )
    )
    rows: List[Dict[str, object]] = []
    for idx, lu in enumerate(lineups, start=1):
        ldf = lu.dataframe
        pids = ldf["fd_player_id"].astype(str).tolist()
        actual_pts = float(sum(actual_map.get(pid, 0.0) for pid in pids))
        batters = ldf[ldf["player_type"].astype(str).str.lower() != "pitcher"]
        tc = batters["team_code"].value_counts() if not batters.empty else pd.Series(dtype=int)
        top_team = str(tc.index[0]) if not tc.empty else ""
        top_size = int(tc.iloc[0]) if not tc.empty else 0
        pitchers = ldf[ldf["player_type"].astype(str).str.lower() == "pitcher"]
        p_name = str(pitchers["full_name"].iloc[0]) if not pitchers.empty else ""
        rows.append(
            {
                "lineup_id": idx,
                "actual_points": actual_pts,
                "proj_points": float(lu.total_projection),
                "salary": int(lu.total_salary),
                "pitcher": p_name,
                "primary_stack_team": top_team,
                "primary_stack_size": top_size,
                "stacks_dropped": bool(lu.stacks_dropped),
            }
        )
    return pd.DataFrame(rows)


StrategyBuilder = Callable[[pd.DataFrame, int], List[LineupResult]]


def default_stacked_builder(
    proj_col: str,
    *,
    randomness: float = 0.06,
    min_uniques: int = 2,
    stack_rotation: Optional[List[Optional[Tuple[int, ...]]]] = None,
    allow_stack_fallback: bool = True,
) -> StrategyBuilder:
    """Baseline stacked MILP builder for comparing projection/selection regimes."""
    rotation = stack_rotation or [(4, 3, 1), (4, 2, 2), (3, 3, 2)]

    def _build(slate_pool: pd.DataFrame, num_lineups: int) -> List[LineupResult]:
        pool = slate_pool.copy()
        if proj_col in pool.columns:
            proj = pd.to_numeric(pool[proj_col], errors="coerce")
            pool["proj_fd_mean"] = proj.fillna(pool["proj_fd_mean"]).fillna(0.0)
        return generate_lineups(
            pool,
            num_lineups=num_lineups,
            salary_cap=SALARY_CAP,
            stack_rotation=list(rotation),
            randomness=randomness,
            min_uniques=min_uniques,
            allow_stack_fallback=allow_stack_fallback,
        )

    return _build


def _evaluate_single_slate_default(
    args: Tuple[str, pd.DataFrame, List[Tuple[str, str]], int],
) -> Tuple[Optional[Dict[str, object]], List[Dict[str, object]]]:
    """Worker entrypoint for parallel per-slate baseline evaluation."""
    slate_date, base_pool, strategy_specs, num_lineups = args
    if len(base_pool) < TOTAL_PLAYERS:
        return None, []

    perfect = solve_perfect_mlb_lineup(base_pool, date=slate_date)
    if perfect is None:
        return None, []

    ceiling_row = {
        "date": slate_date,
        "pool_players": len(base_pool),
        "pool_pitchers": int((base_pool["player_type"] == "pitcher").sum()),
        "pool_teams": int(base_pool["team_code"].nunique()),
        "perfect_ceiling": round(perfect.ceiling_points, 2),
        "perfect_salary": perfect.total_salary,
        "perfect_solve_s": round(perfect.solve_seconds, 4),
    }

    per_slate_rows: List[Dict[str, object]] = []
    for strat_name, proj_col in strategy_specs:
        builder = default_stacked_builder(proj_col)
        t0 = time.perf_counter()
        lineups = builder(base_pool, num_lineups)
        solve_s = time.perf_counter() - t0
        violations = validate_backtest_lineups(lineups)
        scored = score_lineups_against_actuals(lineups, base_pool)
        if scored.empty:
            continue
        pts = scored["actual_points"].to_numpy(dtype=float)
        best_pts = float(pts.max())
        per_slate_rows.append(
            {
                "date": slate_date,
                "strategy": strat_name,
                "lineups": len(scored),
                "violations": len(violations),
                "stacks_dropped": int(scored["stacks_dropped"].sum()),
                "mean_actual": float(pts.mean()),
                "median_actual": float(np.median(pts)),
                "p90_actual": float(np.percentile(pts, 90)),
                "best_actual": best_pts,
                "perfect_ceiling": perfect.ceiling_points,
                "best_pct_ceiling": best_pts / perfect.ceiling_points if perfect.ceiling_points > 0 else 0.0,
                "mean_pct_ceiling": float(pts.mean()) / perfect.ceiling_points if perfect.ceiling_points > 0 else 0.0,
                "solve_seconds": solve_s,
            }
        )
    return ceiling_row, per_slate_rows


def run_portfolio_backtest(
    joined_df: pd.DataFrame,
    strategies: Optional[Dict[str, StrategyBuilder]] = None,
    *,
    num_lineups: int = 20,
    dates: Optional[Sequence[str]] = None,
    max_workers: int = 1,
    non_oracle_starters: bool = False,
) -> PortfolioBacktestReport:
    """Run real-salary portfolio backtest across matched 2026 dates with clean pre-lock separation."""
    t_start = time.perf_counter()
    solver_name = active_solver_name()

    default_specs: Optional[List[Tuple[str, str]]] = None
    if strategies is None:
        default_specs = [
            ("calibrated_config", "proj_calibrated_config"),
            ("raw_bpp", "proj_raw_bpp"),
            ("legacy_2026_dashboard", "proj_legacy_dashboard"),
        ]
        strategies = {name: default_stacked_builder(col) for name, col in default_specs}

    clean_dates, postlock_dates = classify_prelock_slates(joined_df)
    clean_set = set(clean_dates)
    matched_dates = sorted(
        joined_df.loc[joined_df["salary_matched"].fillna(False).astype(bool), "date"]
        .astype(str)
        .unique()
    )
    if dates is not None:
        allowed = {str(d) for d in dates}
        matched_dates = [d for d in matched_dates if d in allowed]

    ceiling_rows: List[Dict[str, object]] = []
    per_slate_rows: List[Dict[str, object]] = []

    if default_specs is not None and max_workers > 1 and len(matched_dates) > 1:
        tasks = [
            (
                slate_date,
                prepare_backtest_slate_pool(
                    joined_df,
                    slate_date,
                    proj_col="proj_calibrated_config",
                    non_oracle_starters=non_oracle_starters,
                ),
                default_specs,
                num_lineups,
            )
            for slate_date in matched_dates
        ]
        workers = min(max_workers, len(tasks), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for c_row, s_rows in ex.map(_evaluate_single_slate_default, tasks):
                if c_row is not None:
                    c_row["slate_timing"] = "clean_prelock" if str(c_row["date"]) in clean_set else "postlock"
                    ceiling_rows.append(c_row)
                for sr in s_rows:
                    sr["slate_timing"] = "clean_prelock" if str(sr["date"]) in clean_set else "postlock"
                per_slate_rows.extend(s_rows)
    else:
        for slate_date in matched_dates:
            base_pool = prepare_backtest_slate_pool(
                joined_df,
                slate_date,
                proj_col="proj_calibrated_config",
                non_oracle_starters=non_oracle_starters,
            )
            if len(base_pool) < TOTAL_PLAYERS:
                continue

            perfect = solve_perfect_mlb_lineup(base_pool, date=slate_date)
            if perfect is None:
                continue

            timing_lbl = "clean_prelock" if slate_date in clean_set else "postlock"
            ceiling_rows.append(
                {
                    "date": slate_date,
                    "slate_timing": timing_lbl,
                    "pool_players": len(base_pool),
                    "pool_pitchers": int((base_pool["player_type"] == "pitcher").sum()),
                    "pool_teams": int(base_pool["team_code"].nunique()),
                    "perfect_ceiling": round(perfect.ceiling_points, 2),
                    "perfect_salary": perfect.total_salary,
                    "perfect_solve_s": round(perfect.solve_seconds, 4),
                }
            )

            for strat_name, builder in strategies.items():
                t0 = time.perf_counter()
                lineups = builder(base_pool, num_lineups)
                solve_s = time.perf_counter() - t0
                violations = validate_backtest_lineups(lineups)
                scored = score_lineups_against_actuals(lineups, base_pool)

                if scored.empty:
                    continue
                pts = scored["actual_points"].to_numpy(dtype=float)
                best_pts = float(pts.max())
                per_slate_rows.append(
                    {
                        "date": slate_date,
                        "slate_timing": timing_lbl,
                        "strategy": strat_name,
                        "lineups": len(scored),
                        "violations": len(violations),
                        "stacks_dropped": int(scored["stacks_dropped"].sum()),
                        "mean_actual": float(pts.mean()),
                        "median_actual": float(np.median(pts)),
                        "p90_actual": float(np.percentile(pts, 90)),
                        "best_actual": best_pts,
                        "perfect_ceiling": perfect.ceiling_points,
                        "best_pct_ceiling": best_pts / perfect.ceiling_points if perfect.ceiling_points > 0 else 0.0,
                        "mean_pct_ceiling": float(pts.mean()) / perfect.ceiling_points if perfect.ceiling_points > 0 else 0.0,
                        "solve_seconds": solve_s,
                    }
                )

    per_slate_df = pd.DataFrame(per_slate_rows)
    ceilings_df = pd.DataFrame(ceiling_rows)

    summary_rows: List[Dict[str, object]] = []
    if not per_slate_df.empty:
        subsets_iter: List[Tuple[str, pd.DataFrame]] = [("all", per_slate_df)]
        if "slate_timing" in per_slate_df.columns:
            for lbl in ("clean_prelock", "postlock"):
                sub = per_slate_df[per_slate_df["slate_timing"] == lbl]
                if not sub.empty:
                    subsets_iter.append((lbl, sub))
        for subset_lbl, sub_df in subsets_iter:
            for strat_name, grp in sub_df.groupby("strategy", sort=False):
                summary_rows.append(
                    {
                        "subset": subset_lbl,
                        "strategy": strat_name,
                        "slates": len(grp),
                        "total_lineups": int(grp["lineups"].sum()),
                        "total_violations": int(grp["violations"].sum()),
                        "stacks_dropped": int(grp["stacks_dropped"].sum()),
                        "avg_mean_actual": round(float(grp["mean_actual"].mean()), 2),
                        "avg_p90_actual": round(float(grp["p90_actual"].mean()), 2),
                        "avg_best_actual": round(float(grp["best_actual"].mean()), 2),
                        "avg_ceiling": round(float(grp["perfect_ceiling"].mean()), 2),
                        "avg_best_pct_ceiling": round(float(grp["best_pct_ceiling"].mean()) * 100.0, 2),
                        "avg_mean_pct_ceiling": round(float(grp["mean_pct_ceiling"].mean()) * 100.0, 2),
                        "total_solve_s": round(float(grp["solve_seconds"].sum()), 2),
                        "ms_per_lineup": round(
                            1000.0 * float(grp["solve_seconds"].sum()) / max(1, int(grp["lineups"].sum())),
                            1,
                        ),
                    }
                )
    summary_df = pd.DataFrame(summary_rows)
    return PortfolioBacktestReport(
        per_slate=per_slate_df,
        summary=summary_df,
        ceilings=ceilings_df,
        solver_name=solver_name,
        total_elapsed_seconds=time.perf_counter() - t_start,
    )


__all__ = [
    "PerfectLineupResult",
    "PortfolioBacktestReport",
    "StrategyBuilder",
    "classify_prelock_slates",
    "default_stacked_builder",
    "prepare_backtest_slate_pool",
    "run_portfolio_backtest",
    "score_lineups_against_actuals",
    "solve_perfect_mlb_lineup",
    "validate_backtest_lineups",
]
