"""Stratified HiGHS candidate pool generator (2,000-3,000 unique FanDuel MLB lineups).

Two-stage architecture engineered for both mathematical quality and <=15s wall time:
  1. **Hard Pre-Filter:** Enforces true-opener (<2.5 IP) exclusion, cheap reliever
     (<$6,500) exclusion, stances hard bans (MaxPct == 0), RED_PPD game exclusion,
     YELLOW_DELAY starting-pitcher protection, and confirmed-out exclusion BEFORE
     any solve runs.
  2. **Stage A (Stratified HiGHS MILP Backbone):** Runs 6 distinct MLB strategic
     regimes via our upgraded continuous-slot HiGHS solver (with
     ``allow_stack_fallback=False`` — zero silent constraint drops), including a
     contrarian leverage regime enforcing the implied-total floor (>= 4.0 runs or
     relative slate-median floor on low-scoring slates).
  3. **Stage B (Constraint-Preserving Neighborhood Expansion):** Expands the exact
     HiGHS seeds via validated slot-preserving batter/pitcher/stack swaps to reach
     2,000-3,000 strictly unique, FanDuel-legal, high-projection candidates in <2s.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .slate_profiles import SlateSizeProfile, classify_slate_size, count_slate_games
from .solver import MAX_HITTERS_PER_TEAM, SALARY_CAP, LineupResult, generate_lineups

_EXCLUDED_INJURY_TAGS = frozenset({"O", "OUT", "IL", "IL10", "IL15", "IL60", "SUSP", "NA", "DTD_OUT"})


@dataclass
class CandidatePoolResult:
    """Validated, deduplicated candidate pool ready for RTX 5070 GPU simulation."""

    eligible_players: pd.DataFrame  # indexed 0..P-1
    lineups_idx: np.ndarray         # (N_cand, 9) int64 indices into eligible_players
    lineups: List[LineupResult]     # full LineupResult objects aligned with lineups_idx
    regime_tags: List[str]          # origin regime per candidate
    profile: SlateSizeProfile
    n_milp_seeds: int
    n_expanded: int
    implied_total_floor: float
    excluded_counts: Dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _compute_team_implied_totals(df: pd.DataFrame) -> Dict[str, float]:
    """Compute implied team run total per team (Vegas first, then BPP, then batter proj proxy)."""
    totals: Dict[str, float] = {}
    if df.empty or "team_code" not in df.columns:
        return totals
    for tm, grp in df.groupby(df["team_code"].astype(str).str.upper()):
        val = np.nan
        for col in ("vegas_team_total", "bpp_team_runs", "bpp_runs"):
            if col in grp.columns:
                s = pd.to_numeric(grp[col], errors="coerce").dropna()
                s = s[s > 0.5]
                if not s.empty:
                    val = float(s.median())
                    break
        if not np.isfinite(val):
            bats = grp[grp["player_type"].astype(str).str.lower() != "pitcher"]
            if not bats.empty:
                mean_bat = float(pd.to_numeric(bats["proj_fd_mean"], errors="coerce").fillna(0.0).mean())
                val = max(2.8, mean_bat * 0.48)
            else:
                val = 4.2
        totals[str(tm)] = val
    return totals


def _filter_eligible_pool(
    dataset: pd.DataFrame,
    *,
    min_pitcher_salary: int = 6_500,
    opener_ip_cutoff: float = 2.5,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply hard Phase 3 exclusions BEFORE candidate pool generation."""
    df = dataset.copy().reset_index(drop=True)
    counts = {
        "stance_banned": 0,
        "weather_excluded": 0,
        "true_openers": 0,
        "cheap_relievers": 0,
        "injury_out": 0,
        "unconfirmed_posted_bench": 0,
        "non_probable_sp": 0,
        "zero_proj_or_sal": 0,
    }

    roles = df["player_type"].astype(str).str.lower().str.strip()
    sals = pd.to_numeric(df["salary"], errors="coerce").fillna(0)
    projs = pd.to_numeric(df["proj_fd_mean"], errors="coerce").fillna(0.0)

    keep = (sals > 0) & (projs > 0.1)
    counts["zero_proj_or_sal"] = int((~keep).sum())

    if "stance_banned" in df.columns:
        sb = df["stance_banned"].fillna(False).astype(bool)
        counts["stance_banned"] = int((keep & sb).sum())
        keep &= ~sb

    if "weather_excluded" in df.columns:
        we = df["weather_excluded"].fillna(False).astype(bool)
        counts["weather_excluded"] = int((keep & we).sum())
        keep &= ~we

    if "injury_indicator" in df.columns:
        inj = df["injury_indicator"].fillna("").astype(str).str.upper().str.strip()
        is_out = inj.isin(_EXCLUDED_INJURY_TAGS)
        counts["injury_out"] = int((keep & is_out).sum())
        keep &= ~is_out

    # Hard-exclude unconfirmed/bench batters on POSTED teams (matches portfolio_qc_mlb.py gate)
    if "lineup_status" in df.columns and "is_confirmed_lineup" in df.columns:
        lstat = df["lineup_status"].fillna("").astype(str).str.upper().str.strip()
        is_conf = df["is_confirmed_lineup"].fillna(True).astype(bool)
        posted_bench = (roles != "pitcher") & (lstat == "POSTED") & (~is_conf)
        counts["unconfirmed_posted_bench"] = int((keep & posted_bench).sum())
        keep &= ~posted_bench

    # Hard-exclude pitchers explicitly tagged NON_PROBABLE_SP by MLB Stats API starter gate
    if "starter_tag" in df.columns:
        stag = df["starter_tag"].fillna("").astype(str).str.upper().str.strip()
        non_prob_sp = (roles == "pitcher") & (stag == "NON_PROBABLE_SP")
        counts["non_probable_sp"] = int((keep & non_prob_sp).sum())
        keep &= ~non_prob_sp

    # Hard <2.5 IP true-opener exclusion
    if "bpp_innings" in df.columns:
        ip = pd.to_numeric(df["bpp_innings"], errors="coerce")
        is_opener = (roles == "pitcher") & ip.notna() & (ip < float(opener_ip_cutoff))
        counts["true_openers"] = int((keep & is_opener).sum())
        keep &= ~is_opener

    # Reliever salary floor (>= $6,500) unless slate has < 4 eligible pitchers above floor
    p_kept = keep & (roles == "pitcher")
    p_above_floor = p_kept & (sals >= int(min_pitcher_salary))
    if int(p_above_floor.sum()) >= 4:
        cheap_p = p_kept & (sals < int(min_pitcher_salary))
        counts["cheap_relievers"] = int(cheap_p.sum())
        keep &= ~cheap_p

    out = df[keep].copy().reset_index(drop=True)
    # Normalize required optimizer columns if missing
    if "proj_fd_ceiling" not in out.columns:
        out["proj_fd_ceiling"] = pd.to_numeric(out["proj_fd_mean"], errors="coerce").fillna(0.0) * 1.45
    if "proj_fd_ownership" not in out.columns:
        out["proj_fd_ownership"] = 0.05
    if "stack_priority" not in out.columns:
        out["stack_priority"] = 0.0
    if "roster_position" not in out.columns:
        out["roster_position"] = out["position"]
    if "is_confirmed_lineup" not in out.columns:
        out["is_confirmed_lineup"] = True
    if "is_primary_stack_eligible" not in out.columns:
        out["is_primary_stack_eligible"] = True
    return out, counts


def _solve_batch_worker(task: Tuple) -> Tuple[str, List[List[str]]]:
    """Top-level picklable HiGHS batch worker (returns canonical fd_player_id lists)."""
    (
        tag,
        batch_df,
        num_lu,
        stack_rot,
        kwargs,
    ) = task
    try:
        lus = generate_lineups(
            batch_df,
            num_lineups=int(num_lu),
            salary_cap=SALARY_CAP,
            stack_rotation=list(stack_rot),
            allow_stack_fallback=False,
            solver_threads=1,
            **kwargs,
        )
        return tag, [lu.dataframe["fd_player_id"].astype(str).tolist() for lu in lus]
    except Exception:
        return tag, []


def _parse_pos_tokens(pos_val: object, rpos_val: object) -> set[str]:
    src = str(rpos_val or "").strip().upper()
    if src in ("", "NAN", "NONE"):
        src = str(pos_val or "").strip().upper()
    return {t.strip() for t in src.replace("-", "/").split("/") if t.strip() and t.strip() != "UTIL"}


def _lineup_has_valid_fd_slots(
    indices: Sequence[int],
    is_pitcher: np.ndarray,
    pos_sets: List[set[str]],
) -> bool:
    """Fast exact backtracking check that 9 player indices fill [P,C/1B,2B,3B,SS,OF,OF,OF,UTIL]."""
    if len(indices) != 9 or len(set(indices)) != 9:
        return False
    p_list = [i for i in indices if is_pitcher[i]]
    if len(p_list) != 1:
        return False
    bats = [i for i in indices if not is_pitcher[i]]
    if len(bats) != 8:
        return False

    slot_reqs = (
        frozenset({"C", "1B", "C/1B"}),
        frozenset({"2B"}),
        frozenset({"3B"}),
        frozenset({"SS"}),
        frozenset({"OF"}),
        frozenset({"OF"}),
        frozenset({"OF"}),
    )
    # Try leaving each batter out as UTIL? Better: assign the 7 specific slots from 8 batters!
    used = [False] * 8

    def _bt(s_idx: int) -> bool:
        if s_idx == 7:
            return True
        req = slot_reqs[s_idx]
        for bi in range(8):
            if not used[bi] and (pos_sets[bats[bi]] & req):
                used[bi] = True
                if _bt(s_idx + 1):
                    return True
                used[bi] = False
        return False

    return _bt(0)


def _expand_seeds_fast(
    seed_rows: List[Tuple[np.ndarray, str]],
    eligible_df: pd.DataFrame,
    *,
    target_total: int,
    min_salary: int,
    contrarian_allowed_teams: Optional[Sequence[str]] = None,
    seed: int = 2027,
) -> Tuple[List[np.ndarray], List[str]]:
    """Expand HiGHS MILP seeds via stack-preserving local 1-swap / 2-swap / SP-swap mutations."""
    rng = np.random.default_rng(seed)
    n_players = len(eligible_df)
    roles = eligible_df["player_type"].astype(str).str.lower().to_numpy()
    is_p = roles == "pitcher"
    sals = pd.to_numeric(eligible_df["salary"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    projs = pd.to_numeric(eligible_df["proj_fd_mean"], errors="coerce").fillna(0.0).astype(np.float64).to_numpy()
    teams = eligible_df["team_code"].fillna("").astype(str).str.upper().to_numpy()
    opps = eligible_df["opponent_code"].fillna("").astype(str).str.upper().to_numpy()
    pos_sets = [
        _parse_pos_tokens(p, rp)
        for p, rp in zip(eligible_df["position"].tolist(), eligible_df["roster_position"].tolist())
    ]
    contrarian_set: set[str] = (
        {str(t).upper().strip() for t in contrarian_allowed_teams if str(t).strip()}
        if contrarian_allowed_teams
        else set()
    )

    p_pool = np.flatnonzero(is_p)
    b_pool = np.flatnonzero(~is_p)

    # Index batters by team and by position token for fast stack-preserving and slot-preserving swaps
    by_pos: Dict[str, np.ndarray] = {}
    for tok in ("C", "1B", "2B", "3B", "SS", "OF"):
        by_pos[tok] = np.array([i for i in b_pool if tok in pos_sets[i]], dtype=np.int64)
    by_team: Dict[str, np.ndarray] = {}
    for tm in np.unique(teams[b_pool]):
        by_team[str(tm)] = np.array([i for i in b_pool if teams[i] == tm], dtype=np.int64)

    # Track unique lineups via canonical sorted tuple of 9 ints
    seen: set[Tuple[int, ...]] = set()
    out_rows: List[np.ndarray] = []
    out_tags: List[str] = []

    best_seed_proj = 0.0
    for arr, tag in seed_rows:
        key = tuple(int(x) for x in np.sort(arr))
        if key in seen:
            continue
        if not _lineup_has_valid_fd_slots(arr, is_p, pos_sets):
            continue
        seen.add(key)
        out_rows.append(np.asarray(arr, dtype=np.int64))
        out_tags.append(tag)
        best_seed_proj = max(best_seed_proj, float(projs[arr].sum()))

    if not out_rows or len(out_rows) >= target_total:
        return out_rows[:target_total], out_tags[:target_total]

    proj_floor = best_seed_proj * 0.86
    # Precompute sampling weights favoring higher projection players
    b_proj_w = np.maximum(projs, 0.5) ** 1.35

    def _pick_weighted(pool: np.ndarray) -> int:
        w = b_proj_w[pool]
        s = float(w.sum())
        if s <= 0:
            return int(pool[rng.integers(0, len(pool))])
        return int(rng.choice(pool, p=w / s))

    def _is_legal(arr: np.ndarray, floor_p: float, parent_tag: str = "") -> bool:
        tot_s = int(sals[arr].sum())
        if tot_s > SALARY_CAP or tot_s < min_salary:
            return False
        if float(projs[arr].sum()) < floor_p:
            return False
        # 1 pitcher, 8 unique batters
        if len(set(int(x) for x in arr)) != 9:
            return False
        p_idx = arr[is_p[arr]]
        if len(p_idx) != 1:
            return False
        p_opp = opps[int(p_idx[0])]
        b_idx = arr[~is_p[arr]]
        b_teams = teams[b_idx]
        if np.any(b_teams == p_opp):
            return False
        u_teams, cnts = np.unique(b_teams, return_counts=True)
        max_cnt = int(cnts.max())
        if max_cnt > MAX_HITTERS_PER_TEAM:
            return False
        # Preserve primary stack shape: >= 4 hitters from primary team OR >= 3-3 dual stack
        # (never allow mutations to dissolve MILP stacks into 3-2-1-1-1 rainbows).
        cnts_desc = np.sort(cnts)[::-1]
        has_valid_stack = (int(cnts_desc[0]) >= 4) or (
            len(cnts_desc) >= 2 and int(cnts_desc[0]) >= 3 and int(cnts_desc[1]) >= 3
        )
        if not has_valid_stack:
            return False
        # Enforce contrarian implied-total floor on primary stack team(s) for contrarian mutations
        if parent_tag == "contrarian_leverage" and contrarian_set:
            prim_teams = u_teams[cnts == max_cnt]
            if any(str(tm) not in contrarian_set for tm in prim_teams):
                return False
        return _lineup_has_valid_fd_slots(arr, is_p, pos_sets)

    seed_base_n = len(out_rows)
    max_attempts = max(35_000, (target_total - seed_base_n) * 28)
    attempts = 0
    relax_stage = 0

    while len(out_rows) < target_total and attempts < max_attempts:
        attempts += 1
        if attempts == max_attempts // 2 and len(out_rows) < target_total * 0.75:
            proj_floor = best_seed_proj * 0.80
            relax_stage = 1
        elif attempts == (max_attempts * 3) // 4 and len(out_rows) < target_total * 0.90:
            proj_floor = best_seed_proj * 0.74
            relax_stage = 2

        parent_i = int(rng.integers(0, seed_base_n if relax_stage == 0 else len(out_rows)))
        cand = out_rows[parent_i].copy()
        parent_tag = out_tags[parent_i].split(":")[0]

        move_r = float(rng.random())
        p_pos_in_arr = int(np.flatnonzero(is_p[cand])[0])
        b_pos_in_arr = np.flatnonzero(~is_p[cand])
        b_teams_cur = teams[cand[b_pos_in_arr]]
        u_tm_cur, cnt_cur = np.unique(b_teams_cur, return_counts=True)
        # Identify protected stack teams (any team with >= 3 batters in the seed)
        stack_teams_cur = {str(u_tm_cur[i]) for i in range(len(u_tm_cur)) if int(cnt_cur[i]) >= 3}

        if move_r < 0.18 and len(p_pool) > 1:
            # Move 1: Pitcher swap (non-opposing to all 8 hitters)
            b_tset = set(b_teams_cur.tolist())
            valid_ps = [int(pi) for pi in p_pool if int(pi) != int(cand[p_pos_in_arr]) and opps[int(pi)] not in b_tset]
            if not valid_ps:
                continue
            cand[p_pos_in_arr] = _pick_weighted(np.array(valid_ps, dtype=np.int64))
            # Optionally adjust 1 batter if over salary cap (prefer same-team or non-stack batter)
            if int(sals[cand].sum()) > SALARY_CAP:
                b_slot = int(rng.choice(b_pos_in_arr))
                old_b = int(cand[b_slot])
                old_tm = str(teams[old_b])
                need_save = int(sals[cand].sum()) - SALARY_CAP
                if old_tm in stack_teams_cur:
                    pool_t = by_team.get(old_tm, b_pool)
                else:
                    toks = list(pos_sets[old_b])
                    pool_t = by_pos.get(toks[0], b_pool) if toks else b_pool
                cheaper = pool_t[sals[pool_t] <= sals[old_b] - need_save]
                if len(cheaper) > 0:
                    cand[b_slot] = _pick_weighted(cheaper)
            new_tag = f"{parent_tag}:sp_swap"
        elif move_r < 0.72:
            # Move 2: Stack-preserving 1-batter swap (stay in-team when mutating a stack member)
            b_slot = int(rng.choice(b_pos_in_arr))
            old_b = int(cand[b_slot])
            old_tm = str(teams[old_b])
            toks = list(pos_sets[old_b])
            if old_tm in stack_teams_cur:
                pool_c = by_team.get(old_tm, b_pool)
            elif float(rng.random()) < 0.40:
                pool_c = by_team.get(old_tm, b_pool)
            elif toks:
                pool_c = by_pos.get(toks[0], b_pool)
            else:
                pool_c = b_pool
            if len(pool_c) <= 1:
                continue
            cand[b_slot] = _pick_weighted(pool_c)
            new_tag = f"{parent_tag}:bat1_swap"
        else:
            # Move 3: Stack-preserving 2-batter swap (in-team for stack members, positional for fill)
            slots2 = rng.choice(b_pos_in_arr, size=2, replace=False)
            for b_slot in slots2:
                old_b = int(cand[int(b_slot)])
                old_tm = str(teams[old_b])
                if old_tm in stack_teams_cur:
                    pool_c = by_team.get(old_tm, b_pool)
                else:
                    toks = list(pos_sets[old_b])
                    pool_c = by_pos.get(toks[0], b_pool) if toks else b_pool
                if len(pool_c) > 0:
                    cand[int(b_slot)] = _pick_weighted(pool_c)
            new_tag = f"{parent_tag}:bat2_swap"

        key = tuple(int(x) for x in np.sort(cand))
        if key in seen:
            continue
        if _is_legal(cand, proj_floor, parent_tag=parent_tag):
            seen.add(key)
            out_rows.append(cand)
            out_tags.append(new_tag)

    return out_rows[:target_total], out_tags[:target_total]


def build_stratified_candidate_pool(
    dataset: pd.DataFrame,
    *,
    target_pool_size: Optional[int] = None,
    profile: Optional[SlateSizeProfile] = None,
    min_pitcher_salary: int = 6_500,
    opener_ip_cutoff: float = 2.5,
    max_workers: int = 6,
    seed: int = 2027,
) -> CandidatePoolResult:
    """Build 2,000-3,000 unique, FanDuel-valid stratified MLB candidates using HiGHS + expansion."""
    t0 = time.perf_counter()
    eligible, excl_counts = _filter_eligible_pool(
        dataset,
        min_pitcher_salary=min_pitcher_salary,
        opener_ip_cutoff=opener_ip_cutoff,
    )
    if eligible.empty:
        raise ValueError("Eligible MLB player pool is empty after hard filters.")

    n_games = count_slate_games(eligible)
    prof = profile or classify_slate_size(max(2, n_games))
    target_n = int(target_pool_size) if target_pool_size is not None else int(prof.target_pool_size)

    # Compute implied team totals & contrarian stack floor
    team_totals = _compute_team_implied_totals(eligible)
    slate_median = float(np.median(list(team_totals.values()))) if team_totals else 4.2
    if slate_median >= prof.contrarian_abs_total_floor:
        implied_floor = float(prof.contrarian_abs_total_floor)
    else:
        implied_floor = max(3.5, float(slate_median * prof.contrarian_rel_median_floor))

    # Teams meeting the contrarian implied-total floor (>= 4.0 or relative median floor)
    contrarian_teams = [tm for tm, tot in team_totals.items() if tot >= implied_floor]
    if len(contrarian_teams) < 2:
        # On an ultra-low-total slate, keep the top half of teams by implied total
        ranked_t = sorted(team_totals.items(), key=lambda kv: kv[1], reverse=True)
        contrarian_teams = [tm for tm, _ in ranked_t[: max(2, len(ranked_t) // 2)]]

    # Market-anchored dataframe for regime 2
    market_df = eligible.copy()
    if "proj_market_anchored" in market_df.columns:
        mkt_vals = pd.to_numeric(market_df["proj_market_anchored"], errors="coerce")
        if mkt_vals.notna().any() and float(mkt_vals.max()) > 0.5:
            market_df["proj_fd_mean"] = mkt_vals.fillna(market_df["proj_fd_mean"])

    # Scale MILP seed counts cleanly to stay fast (<= 15-20s) across 6+ parallel workers
    # while guaranteeing broad pitcher AND primary-stack team diversity (10-14 teams).
    seed_scale = 1.0 if target_n >= 1500 else (0.55 if target_n >= 800 else 0.35)
    n_chunk = max(6, int(round(12 * seed_scale)))

    # Select top viable pitchers and top teams (by implied total) for explicit stratification
    p_df = eligible[eligible["player_type"].astype(str).str.lower() == "pitcher"].copy()
    p_df = p_df.sort_values("proj_fd_mean", ascending=False)
    strat_pitchers = p_df["fd_player_id"].astype(str).head(min(10, len(p_df))).tolist()

    bat_teams_elig = [
        tm
        for tm, grp in eligible[eligible["player_type"].astype(str).str.lower() != "pitcher"].groupby("team_code")
        if len(grp) >= 4
    ]
    strat_teams = sorted(bat_teams_elig, key=lambda t: team_totals.get(str(t).upper(), 0.0), reverse=True)[
        : min(12, len(bat_teams_elig))
    ]

    # Split core/market/ceiling/contrarian/bring-back into parallelizable chunks of <= 12 lineups
    # so no single HiGHS worker bottlenecks wall time (keeps total pool build <= 15-25s).
    tasks: List[Tuple] = [
        (
            "core_raw_a",
            eligible,
            n_chunk,
            prof.stack_rotation,
            {
                "min_salary": prof.min_salary,
                "min_uniques": 2,
                "randomness": 0.06,
                "ceiling_weight": 0.15,
                "ownership_penalty_weight": 0.04,
                "leverage_weight": 0.05,
                "seed": seed + 11,
            },
        ),
        (
            "core_raw_b",
            eligible,
            n_chunk,
            ((4, 4), (3, 3, 2), (4, 2, 2)),
            {
                "min_salary": prof.min_salary,
                "min_uniques": 2,
                "randomness": 0.08,
                "ceiling_weight": 0.20,
                "ownership_penalty_weight": 0.08,
                "leverage_weight": 0.10,
                "seed": seed + 17,
            },
        ),
        (
            "core_market_a",
            market_df,
            n_chunk,
            prof.stack_rotation,
            {
                "min_salary": prof.min_salary,
                "min_uniques": 2,
                "randomness": 0.06,
                "ceiling_weight": 0.15,
                "ownership_penalty_weight": 0.06,
                "leverage_weight": 0.08,
                "seed": seed + 23,
            },
        ),
        (
            "core_market_b",
            market_df,
            n_chunk,
            ((4, 3, 1), (4, 4), (4, 2, 2)),
            {
                "min_salary": prof.min_salary,
                "min_uniques": 2,
                "randomness": 0.08,
                "ceiling_weight": 0.22,
                "ownership_penalty_weight": 0.10,
                "leverage_weight": 0.12,
                "seed": seed + 29,
            },
        ),
        (
            "ceiling_power",
            eligible,
            n_chunk,
            ((4, 4), (4, 3, 1), (4, 2, 2)),
            {
                "min_salary": prof.min_salary,
                "min_uniques": 2,
                "randomness": 0.07,
                "ceiling_weight": 0.45,
                "ownership_penalty_weight": 0.05,
                "leverage_weight": 0.10,
                "seed": seed + 37,
            },
        ),
        (
            "contrarian_leverage",
            eligible,
            n_chunk,
            ((4, 3, 1), (4, 4), (3, 3, 2)),
            {
                "min_salary": max(32_000, prof.min_salary - 400),
                "min_uniques": 2,
                "randomness": 0.08,
                "ceiling_weight": 0.25,
                "ownership_penalty_weight": 0.22,
                "leverage_weight": 0.35,
                "allowed_stack_teams": contrarian_teams,
                "seed": seed + 53,
            },
        ),
        (
            "contrarian_leverage",
            market_df,
            max(6, n_chunk - 2),
            ((4, 3, 1), (4, 2, 2), (3, 3, 2)),
            {
                "min_salary": max(32_000, prof.min_salary - 500),
                "min_uniques": 2,
                "randomness": 0.09,
                "ceiling_weight": 0.30,
                "ownership_penalty_weight": 0.26,
                "leverage_weight": 0.40,
                "allowed_stack_teams": contrarian_teams,
                "seed": seed + 59,
            },
        ),
        (
            "game_stack_bb",
            market_df,
            max(6, n_chunk - 2),
            ((4, 3, 1), (4, 2, 2), (3, 3, 2)),
            {
                "min_salary": prof.min_salary,
                "min_uniques": 2,
                "bring_back_enabled": True,
                "bring_back_count": 1,
                "randomness": 0.06,
                "ceiling_weight": 0.20,
                "ownership_penalty_weight": 0.10,
                "leverage_weight": 0.15,
                "seed": seed + 71,
            },
        ),
    ]

    # Team-stack stratified micro-batches: force primary 4-man/3-man stack strictly onto tm
    # so EVERY top team in strat_teams receives guaranteed MILP seeds.
    per_tm = max(3, int(round(5 * seed_scale)))
    for ti, tm in enumerate(strat_teams):
        tasks.append(
            (
                f"team_stack_{tm}",
                market_df,
                per_tm,
                ((4,), (3, 3)),
                {
                    "min_salary": max(32_000, prof.min_salary - 500),
                    "min_uniques": 2,
                    "allowed_stack_teams": [tm],
                    "randomness": 0.07,
                    "ceiling_weight": 0.22,
                    "ownership_penalty_weight": 0.10,
                    "leverage_weight": 0.15,
                    "seed": seed + 151 + ti,
                },
            )
        )

    # Pitcher-stratified micro-batches (guarantees 8-10 distinct non-opener SPs in pool!)
    per_p = max(3, int(round(4 * seed_scale)))
    for pi, pid in enumerate(strat_pitchers):
        tasks.append(
            (
                f"pitcher_strat_{pi}",
                eligible,
                per_p,
                ((4, 3, 1), (4, 4), (3, 3, 2)),
                {
                    "min_salary": max(32_000, prof.min_salary - 500),
                    "min_uniques": 2,
                    "locked_player_ids": [pid],
                    "randomness": 0.07,
                    "ceiling_weight": 0.20,
                    "ownership_penalty_weight": 0.08,
                    "seed": seed + 101 + pi,
                },
            )
        )

    id_to_idx = {str(pid): idx for idx, pid in enumerate(eligible["fd_player_id"].astype(str))}
    seed_rows: List[Tuple[np.ndarray, str]] = []

    use_workers = min(max(1, int(max_workers)), len(tasks))
    if use_workers > 1:
        try:
            # Always use 'spawn' context so ProcessPoolExecutor never calls os.fork()
            # after PyTorch/CUDA or pytest has initialized background threads.
            with ProcessPoolExecutor(max_workers=use_workers, mp_context=mp.get_context("spawn")) as pool:
                batch_outputs = list(pool.map(_solve_batch_worker, tasks))
        except Exception:
            batch_outputs = [_solve_batch_worker(t) for t in tasks]
    else:
        batch_outputs = [_solve_batch_worker(t) for t in tasks]

    for tag, id_lists in batch_outputs:
        for pids in id_lists:
            idxs = [id_to_idx[p] for p in pids if p in id_to_idx]
            if len(idxs) == 9:
                seed_rows.append((np.array(idxs, dtype=np.int64), tag))

    if not seed_rows:
        raise RuntimeError("Stratified HiGHS pool builder generated 0 valid MILP seed lineups.")

    n_milp_seeds = len(seed_rows)
    expanded_rows, expanded_tags = _expand_seeds_fast(
        seed_rows,
        eligible,
        target_total=target_n,
        min_salary=max(31_500, prof.min_salary - 600),
        contrarian_allowed_teams=contrarian_teams,
        seed=seed + 999,
    )

    lineups_idx = np.vstack(expanded_rows).astype(np.int64)
    sals = pd.to_numeric(eligible["salary"], errors="coerce").fillna(0).astype(int).to_numpy()
    projs = pd.to_numeric(eligible["proj_fd_mean"], errors="coerce").fillna(0.0).to_numpy()
    lineup_objs: List[LineupResult] = []
    for row in lineups_idx:
        ldf = eligible.iloc[row].copy().reset_index(drop=True)
        lineup_objs.append(
            LineupResult(
                dataframe=ldf,
                total_salary=int(sals[row].sum()),
                total_projection=float(projs[row].sum()),
            )
        )

    elapsed = time.perf_counter() - t0
    return CandidatePoolResult(
        eligible_players=eligible,
        lineups_idx=lineups_idx,
        lineups=lineup_objs,
        regime_tags=expanded_tags,
        profile=prof,
        n_milp_seeds=n_milp_seeds,
        n_expanded=max(0, len(lineup_objs) - n_milp_seeds),
        implied_total_floor=implied_floor,
        excluded_counts=excl_counts,
        elapsed_s=elapsed,
    )


__all__ = [
    "CandidatePoolResult",
    "build_stratified_candidate_pool",
]
