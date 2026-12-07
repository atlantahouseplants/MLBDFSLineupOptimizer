"""Fast vectorized Pitcher-first FanDuel MLB GPP field generator (50k-100k lineups in <=4s).

Replaces the legacy 1,000-lineup pandas loop (which had 30% pure random lineups and
produced +259% fake ROI) with a realistic, tier-aware NumPy generator:
  1. Kills the uniform-random tier completely.
  2. Samples Pitchers first (enforcing a >= $6,500 reliever/opener floor and excluding
     true openers < 2.5 IP) before constructing correlated non-opposing batter stacks.
  3. Builds slot-valid [P, C/1B, 2B, 3B, SS, OF, OF, OF, UTIL] rosters natively (no
     slow backtracking), enforcing $35,000 cap, tier salary floor, tier projection
     floor, max 4 hitters/team, and 0 hitters facing own pitcher.
  4. Runs a fast 2-pass pilot ownership-raking calibration so realized field ownership
     tracks target Own% (flags if MAE > 2.0%).
  5. Deduplicates via vectorized ``np.unique`` and merges candidate lineups at rows
     ``0..N_cand-1`` with exact ``field_counts`` for GPU duplicate-split EV scoring.
  6. Supports ``config/field_profile_<tier>.json`` auto-calibrated from 2027 FD contest CSVs.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_FIELD_PROFILE_DIR = Path(__file__).resolve().parents[3] / "config"

# Exact FanDuel MLB Classic slot order
MLB_SLOT_NAMES: Tuple[str, ...] = ("P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL")


@dataclass
class MLBFieldTierProfile:
    """Contest-tier field construction parameters (overridable via JSON in 2027)."""

    tier: str = "quarter_150"
    sharp_pct: float = 0.25
    rec_pct: float = 0.60
    loose_pct: float = 0.15
    sharp_stack_prob: float = 0.92
    rec_stack_prob: float = 0.74
    loose_stack_prob: float = 0.45
    sharp_min_salary: int = 33_500
    rec_min_salary: int = 32_700
    loose_min_salary: int = 31_500
    sharp_max_pct_off_optimal: float = 0.14
    rec_max_pct_off_optimal: float = 0.21
    loose_max_pct_off_optimal: float = 0.28
    min_pitcher_salary: int = 6_500
    opener_ip_cutoff: float = 2.5
    max_ownership_mae_warn: float = 0.020
    field_too_weak_roi_threshold: float = 0.50

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


CANONICAL_FIELD_TIERS: Dict[str, MLBFieldTierProfile] = {
    "nickel_150": MLBFieldTierProfile(
        tier="nickel_150",
        sharp_pct=0.15,
        rec_pct=0.65,
        loose_pct=0.20,
        sharp_min_salary=33_200,
        rec_min_salary=32_400,
        loose_min_salary=31_000,
        sharp_max_pct_off_optimal=0.15,
        rec_max_pct_off_optimal=0.22,
        loose_max_pct_off_optimal=0.30,
    ),
    "quarter_150": MLBFieldTierProfile(
        tier="quarter_150",
        sharp_pct=0.25,
        rec_pct=0.60,
        loose_pct=0.15,
        sharp_min_salary=33_500,
        rec_min_salary=32_700,
        loose_min_salary=31_500,
        sharp_max_pct_off_optimal=0.14,
        rec_max_pct_off_optimal=0.21,
        loose_max_pct_off_optimal=0.27,
    ),
    "small_mid_gpp": MLBFieldTierProfile(
        tier="small_mid_gpp",
        sharp_pct=0.38,
        rec_pct=0.52,
        loose_pct=0.10,
        sharp_min_salary=33_800,
        rec_min_salary=33_000,
        loose_min_salary=32_000,
        sharp_max_pct_off_optimal=0.12,
        rec_max_pct_off_optimal=0.18,
        loose_max_pct_off_optimal=0.24,
    ),
    "se_20max": MLBFieldTierProfile(
        tier="se_20max",
        sharp_pct=0.45,
        rec_pct=0.47,
        loose_pct=0.08,
        sharp_min_salary=33_900,
        rec_min_salary=33_100,
        loose_min_salary=32_200,
        sharp_max_pct_off_optimal=0.11,
        rec_max_pct_off_optimal=0.17,
        loose_max_pct_off_optimal=0.22,
    ),
}


def load_field_tier_profile(
    tier: str = "quarter_150",
    config_dir: Path | str = DEFAULT_FIELD_PROFILE_DIR,
) -> MLBFieldTierProfile:
    """Load auto-calibrated ``config/field_profile_<tier>.json`` if present, else tier prior."""
    base = CANONICAL_FIELD_TIERS.get(tier, CANONICAL_FIELD_TIERS["quarter_150"])
    path = Path(config_dir) / f"field_profile_{tier}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                known = set(base.to_dict().keys())
                merged = {**base.to_dict(), **{k: v for k, v in data.items() if k in known}}
                return MLBFieldTierProfile(**merged)
        except Exception:
            pass
    return base


@dataclass
class FastFieldResult:
    """Deduplicated contest lineup universe ready for RTX 5070 GPU scoring."""

    all_lineups_idx: np.ndarray  # (N_unique, 9) global player indices into players_df
    field_counts: np.ndarray  # (N_unique,) exact entry multiplicity (cand rows 0..n_cand-1 >= 1)
    n_candidates: int
    total_entries: int
    player_ids: List[str]
    target_ownership: np.ndarray
    realized_ownership: np.ndarray
    ownership_mae: float
    ownership_mae_warning: bool
    avg_field_salary: float
    avg_field_proj: float
    tier: str
    elapsed_s: float


def check_field_too_weak(mean_candidate_roi: float, threshold: float = 0.50) -> Tuple[bool, str]:
    """Return ``(is_too_weak, message)`` guarding against unrealistically weak opponent fields."""
    if float(mean_candidate_roi) > float(threshold):
        return (
            True,
            f"FIELD_TOO_WEAK: mean candidate pool ROI is {mean_candidate_roi:+.1%} (>{threshold:+.0%} limit). "
            "Tighten field projection floor / sharp mix before trusting EV magnitudes.",
        )
    return False, f"Field realism OK: mean candidate ROI {mean_candidate_roi:+.1%} (<= {threshold:+.0%})."


def _parse_pos_set(pos_text: object, roster_text: object) -> set[str]:
    src = str(roster_text or "").strip().upper()
    if src in ("", "NAN", "NONE"):
        src = str(pos_text or "").strip().upper()
    tokens = {t.strip() for t in src.replace("-", "/").split("/") if t.strip() and t.strip() != "UTIL"}
    return tokens


def _estimate_optimal_mlb_proj(
    salaries: np.ndarray,
    projections: np.ndarray,
    slot_pools: Dict[str, np.ndarray],
    salary_cap: int = 35_000,
    seed: int = 17,
) -> float:
    """Fast randomized optimal FanDuel MLB projection estimate (<15ms, no MILP needed)."""
    rng = np.random.default_rng(seed)
    slots = ["P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL"]
    shortlists: Dict[str, np.ndarray] = {}
    for s_key, idxs in slot_pools.items():
        if len(idxs) == 0:
            shortlists[s_key] = idxs
            continue
        val = projections[idxs] / np.maximum(1.0, salaries[idxs] / 1000.0)
        top_p = idxs[np.argsort(-projections[idxs])[:12]]
        top_v = idxs[np.argsort(-val)[:12]]
        shortlists[s_key] = np.unique(np.concatenate([top_p, top_v]))

    best = 0.0
    n_trials = 3000
    cand = np.empty((n_trials, 9), dtype=np.int64)
    for col_i, s_key in enumerate(slots):
        pool = shortlists[s_key]
        if len(pool) == 0:
            return 125.0
        cand[:, col_i] = pool[rng.integers(0, len(pool), size=n_trials)]

    tot_sal = salaries[cand].sum(axis=1)
    valid = tot_sal <= salary_cap
    cand_v = cand[valid]
    if len(cand_v) > 0:
        sc = np.sort(cand_v, axis=1)
        no_dupes = np.all(sc[:, 1:] != sc[:, :-1], axis=1)
        cand_v = cand_v[no_dupes]
        if len(cand_v) > 0:
            best = float(projections[cand_v].sum(axis=1).max())
    return best * 1.03 if best > 0 else 125.0


def _sample_batch_mlb(
    *,
    batch_size: int,
    rng: np.random.Generator,
    p_pool: np.ndarray,
    p_weights: np.ndarray,
    slot_pools: Dict[str, np.ndarray],
    h_weights: np.ndarray,
    team_slot_pools: Dict[int, Dict[int, np.ndarray]],
    team_hitters: Dict[int, np.ndarray],
    stack_team_ids: np.ndarray,
    stack_team_probs: np.ndarray,
    salaries: np.ndarray,
    projections: np.ndarray,
    team_id: np.ndarray,
    opp_id: np.ndarray,
    salary_cap: int,
    min_salary: int,
    proj_floor: float,
    stack_prob: float,
    salary_bias_exp: float,
    proj_bias_alpha: float,
) -> np.ndarray:
    """Vectorized generation of one batch of legal, Pitcher-first MLB lineups."""
    # Compute sampling probabilities per slot
    sal_factor = np.power(np.clip(salaries.astype(np.float64) / 3500.0, 0.5, 3.5), salary_bias_exp)
    proj_norm = projections.astype(np.float64) / max(1.0, float(np.mean(projections[projections > 0])))
    proj_factor = np.clip(1.0 + proj_bias_alpha * (proj_norm - 1.0), 0.35, 2.5)

    eff_p_w = p_weights[p_pool] * proj_factor[p_pool]
    eff_p_w = np.maximum(eff_p_w, 1e-9)
    eff_p_p = eff_p_w / eff_p_w.sum()

    eff_h_w = h_weights * sal_factor * proj_factor
    eff_h_w = np.maximum(eff_h_w, 1e-9)

    def _slot_probs(idxs: np.ndarray) -> np.ndarray:
        w = eff_h_w[idxs]
        s = w.sum()
        return (w / s) if s > 0 else np.full(len(idxs), 1.0 / len(idxs))

    cand = np.empty((batch_size, 9), dtype=np.int64)
    # 1. Pitcher FIRST (enforces >= $6,500 reliever floor & no <2.5 IP openers)
    cand[:, 0] = rng.choice(p_pool, size=batch_size, p=eff_p_p)

    # 2. Base hitter slot draws in exact FanDuel MLB slot order: [C/1B, 2B, 3B, SS, OF1, OF2, OF3, UTIL]
    slot_keys = ("C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL")
    cached_probs = {k: _slot_probs(slot_pools[k]) for k in ("C/1B", "2B", "3B", "SS", "OF", "UTIL")}
    for col_i, sk in enumerate(slot_keys, start=1):
        cand[:, col_i] = rng.choice(slot_pools[sk], size=batch_size, p=cached_probs[sk])

    # 3. Correlated non-opposing MLB stacks (4-3-1, 4-4, 4-2-2, 3-3-2)
    n_stack = int(batch_size * np.clip(stack_prob, 0.0, 1.0))
    if n_stack > 0 and len(stack_team_ids) >= 2:
        p_opp = opp_id[cand[:n_stack, 0]]
        # Choose primary stack team T1 (resample any collision with pitcher's opponent)
        t1 = rng.choice(stack_team_ids, size=n_stack, p=stack_team_probs)
        collide = t1 == p_opp
        if np.any(collide):
            t1[collide] = rng.choice(stack_team_ids, size=int(collide.sum()), p=stack_team_probs)
        # Secondary stack team T2 (distinct from T1 and pitcher's opponent)
        t2 = rng.choice(stack_team_ids, size=n_stack, p=stack_team_probs)
        bad2 = (t2 == t1) | (t2 == p_opp)
        if np.any(bad2):
            t2[bad2] = rng.choice(stack_team_ids, size=int(bad2.sum()), p=stack_team_probs)

        # Stack shape mix: 45% (4,3), 20% (4,2), 20% (3,3), 15% (4,4)
        u_shape = rng.random(n_stack)
        sz1 = np.where(u_shape < 0.80, 4, 3)
        sz2 = np.where(u_shape < 0.45, 3, np.where(u_shape < 0.65, 2, np.where(u_shape < 0.80, 4, 3)))

        def _inject_team_stack(rows_mask: np.ndarray, t_id: int, target_sizes: np.ndarray) -> None:
            if len(rows_mask) == 0:
                return
            tslots = team_slot_pools.get(t_id)
            if not tslots:
                return
            # Available slot columns (1..8) where this team has eligible hitters
            avail_cols = [c for c in range(1, 9) if c in tslots and len(tslots[c]) > 0]
            if len(avail_cols) < 2:
                return
            # Group by target stack size (2, 3, or 4)
            for sz in (2, 3, 4):
                sub_rows = rows_mask[target_sizes == sz]
                if len(sub_rows) == 0:
                    continue
                k = min(sz, len(avail_cols))
                # Pick k slot columns per lineup (weighted slightly toward UTIL/OF/infield availability)
                col_choices = np.array(avail_cols, dtype=np.int64)
                # Fast vectorized per-column assignment using a few random column permutations
                n_perm = min(6, len(sub_rows))
                chunks = np.array_split(sub_rows, n_perm)
                for ch in chunks:
                    if len(ch) == 0:
                        continue
                    chosen_cols = rng.choice(col_choices, size=k, replace=False)
                    for col in chosen_cols:
                        elig = tslots[int(col)]
                        cand[ch, int(col)] = rng.choice(elig, size=len(ch), p=_slot_probs(elig))

        for t_id in stack_team_ids:
            m1 = np.flatnonzero((t1 == t_id) & (t1 != p_opp))
            if len(m1) > 0:
                _inject_team_stack(m1, int(t_id), sz1[m1])
            m2 = np.flatnonzero((t2 == t_id) & (t2 != t1) & (t2 != p_opp))
            if len(m2) > 0:
                _inject_team_stack(m2, int(t_id), sz2[m2])

    # 4. Vectorized hard FanDuel MLB validity checks
    # 4a. Salary bounds
    tot_sal = salaries[cand].sum(axis=1)
    valid = (tot_sal >= min_salary) & (tot_sal <= salary_cap)
    # 4b. Projection floor
    tot_proj = projections[cand].sum(axis=1)
    valid &= tot_proj >= proj_floor

    cand_v = cand[valid]
    if len(cand_v) == 0:
        return cand_v

    # 4c. Zero duplicate players within lineup
    sorted_c = np.sort(cand_v, axis=1)
    no_dupes = np.all(sorted_c[:, 1:] != sorted_c[:, :-1], axis=1)
    cand_v = cand_v[no_dupes]
    if len(cand_v) == 0:
        return cand_v

    # 4d. Zero opposing hitters vs own pitcher
    hit_teams = team_id[cand_v[:, 1:]]
    pit_opp = opp_id[cand_v[:, 0]][:, None]
    no_vs_p = np.all(hit_teams != pit_opp, axis=1)
    cand_v = cand_v[no_vs_p]
    if len(cand_v) == 0:
        return cand_v

    # 4e. Max 4 hitters from any one team (FanDuel MLB hard cap)
    ht_sorted = np.sort(team_id[cand_v[:, 1:]], axis=1)
    ok_max4 = np.all(ht_sorted[:, 4:] != ht_sorted[:, :-4], axis=1)
    return cand_v[ok_max4]


def generate_mlb_field_fast(
    players_df: pd.DataFrame,
    candidate_lineups_idx: Optional[np.ndarray] = None,
    *,
    field_size: int = 50_000,
    tier: str = "quarter_150",
    profile: Optional[MLBFieldTierProfile] = None,
    salary_cap: int = 35_000,
    seed: int = 2027,
    calibrate_ownership: bool = True,
) -> FastFieldResult:
    """Generate a realistic, ownership-calibrated, deduplicated FanDuel MLB contest field.

    Parameters
    ----------
    players_df : pd.DataFrame
        Slate player table indexed ``0..P-1`` with ``fd_player_id``, ``player_type``,
        ``position``/``roster_position``, ``team_code``, ``opponent_code``, ``salary``,
        ``proj_fd_mean``, and ``proj_fd_ownership``.
    candidate_lineups_idx : np.ndarray, optional
        Shape ``(N_cand, 9)`` integer indices into ``players_df``. Prepended strictly at
        rows ``0..N_cand-1`` of ``all_lineups_idx`` with ``field_counts[:N_cand]`` reflecting
        ``1 + (# matching field duplicates)``.
    """
    t0 = time.perf_counter()
    prof = profile or load_field_tier_profile(tier)
    df = players_df.reset_index(drop=True).copy()
    n_players = len(df)
    player_ids = df["fd_player_id"].astype(str).tolist()

    roles = df["player_type"].astype(str).str.lower().to_numpy()
    salaries = pd.to_numeric(df["salary"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    projections = pd.to_numeric(df["proj_fd_mean"], errors="coerce").fillna(0.0).astype(np.float32).to_numpy()
    raw_own = pd.to_numeric(df.get("proj_fd_ownership", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if raw_own.size and float(raw_own.max()) > 1.5:
        raw_own = raw_own / 100.0
    target_own = np.clip(raw_own, 0.001, 0.70)

    bpp_ip = (
        pd.to_numeric(df["bpp_innings"], errors="coerce").fillna(5.0).to_numpy(dtype=np.float64)
        if "bpp_innings" in df.columns
        else np.full(n_players, 5.0, dtype=np.float64)
    )

    teams_str = df["team_code"].fillna("").astype(str).str.upper().tolist()
    opps_str = df["opponent_code"].fillna("").astype(str).str.upper().tolist()
    uniq_teams = sorted(set(teams_str + opps_str) - {""})
    tm_to_id = {t: i for i, t in enumerate(uniq_teams)}
    team_id = np.array([tm_to_id.get(t, -1) for t in teams_str], dtype=np.int16)
    opp_id = np.array([tm_to_id.get(o, -2) for o in opps_str], dtype=np.int16)

    # Playable pitcher pool: salary >= min_pitcher_salary ($6,500) & not true opener (<2.5 IP)
    is_p = (roles == "pitcher") & (projections > 0.5) & (salaries > 0)
    p_strict = is_p & (salaries >= int(prof.min_pitcher_salary)) & (bpp_ip >= float(prof.opener_ip_cutoff))
    p_pool = np.flatnonzero(p_strict if int(p_strict.sum()) >= 4 else is_p).astype(np.int64)
    if len(p_pool) == 0:
        raise ValueError("No eligible pitchers available to generate MLB field.")

    # Playable hitter slot pools
    pos_col = df["position"].tolist() if "position" in df.columns else [""] * n_players
    rpos_col = df["roster_position"].tolist() if "roster_position" in df.columns else [""] * n_players

    slot_lists: Dict[str, List[int]] = {k: [] for k in ("C/1B", "2B", "3B", "SS", "OF", "UTIL")}
    team_slot_lists: Dict[int, Dict[int, List[int]]] = {}
    team_hitter_lists: Dict[int, List[int]] = {}

    for i in range(n_players):
        if roles[i] == "pitcher" or projections[i] <= 0.1 or salaries[i] <= 0:
            continue
        pos_set = _parse_pos_set(pos_col[i], rpos_col[i])
        if not pos_set:
            continue
        elig_cols: List[int] = []
        if pos_set & {"C", "1B", "C/1B"}:
            slot_lists["C/1B"].append(i); elig_cols.append(1)
        if "2B" in pos_set:
            slot_lists["2B"].append(i); elig_cols.append(2)
        if "3B" in pos_set:
            slot_lists["3B"].append(i); elig_cols.append(3)
        if "SS" in pos_set:
            slot_lists["SS"].append(i); elig_cols.append(4)
        if "OF" in pos_set:
            slot_lists["OF"].append(i); elig_cols.extend([5, 6, 7])
        if elig_cols:
            slot_lists["UTIL"].append(i); elig_cols.append(8)
            tid = int(team_id[i])
            if tid >= 0:
                team_hitter_lists.setdefault(tid, []).append(i)
                ts = team_slot_lists.setdefault(tid, {})
                for c in elig_cols:
                    ts.setdefault(c, []).append(i)

    slot_pools = {k: np.array(v, dtype=np.int64) for k, v in slot_lists.items()}
    slot_pools["P"] = p_pool
    for req in ("C/1B", "2B", "3B", "SS", "OF", "UTIL"):
        if len(slot_pools[req]) == 0:
            raise ValueError(f"No eligible hitters for FanDuel MLB slot {req}.")

    team_slot_pools = {
        tid: {c: np.array(v, dtype=np.int64) for c, v in cols.items()}
        for tid, cols in team_slot_lists.items()
    }
    team_hitters = {tid: np.array(v, dtype=np.int64) for tid, v in team_hitter_lists.items()}

    # Teams capable of forming at least a 3-man stack
    stack_tids = [tid for tid, arr in team_hitters.items() if len(arr) >= 4]
    stack_team_ids = np.array(stack_tids, dtype=np.int16)
    stack_w = np.array([float(target_own[team_hitters[tid]].sum()) for tid in stack_tids], dtype=np.float64)
    stack_w = np.maximum(stack_w, 1e-6)
    stack_team_probs = stack_w / stack_w.sum()

    # Estimate optimal projection quickly for tier projection floors
    opt_proj = _estimate_optimal_mlb_proj(salaries, projections, slot_pools, salary_cap=salary_cap, seed=seed)

    # Normalize target ownership budgets cleanly for calibration target (100% P / 800% H)
    norm_target = target_own.copy()
    p_sum = float(norm_target[p_pool].sum())
    if p_sum > 0:
        norm_target[p_pool] *= 1.0 / p_sum
    h_mask = (roles != "pitcher") & (projections > 0.1) & (salaries > 0)
    h_sum = float(norm_target[h_mask].sum())
    if h_sum > 0:
        norm_target[h_mask] *= 8.0 / h_sum

    p_weights = norm_target.copy()
    h_weights = norm_target.copy()
    rng = np.random.default_rng(seed)

    tier_specs = [
        ("sharp", prof.sharp_pct, prof.sharp_stack_prob, prof.sharp_min_salary, opt_proj * (1.0 - prof.sharp_max_pct_off_optimal), 0.25, 0.30),
        ("rec", prof.rec_pct, prof.rec_stack_prob, prof.rec_min_salary, opt_proj * (1.0 - prof.rec_max_pct_off_optimal), 0.15, 0.10),
        ("loose", prof.loose_pct, prof.loose_stack_prob, prof.loose_min_salary, opt_proj * (1.0 - prof.loose_max_pct_off_optimal), 0.05, 0.0),
    ]
    w_tot = sum(s[1] for s in tier_specs) or 1.0
    tier_specs = [(a, w / w_tot, c, d, e, f, g) for (a, w, c, d, e, f, g) in tier_specs]

    # Fast 2-pass pilot ownership raking so realized field ownership tightly tracks target Own%
    if calibrate_ownership and field_size >= 2_000:
        for _rake in range(2):
            pilot_chunks = []
            for _, frac, s_prob, m_sal, p_flr, sal_b, pr_b in tier_specs:
                b = max(3000, int(12_000 * frac))
                res = _sample_batch_mlb(
                    batch_size=b,
                    rng=rng,
                    p_pool=p_pool,
                    p_weights=p_weights,
                    slot_pools=slot_pools,
                    h_weights=h_weights,
                    team_slot_pools=team_slot_pools,
                    team_hitters=team_hitters,
                    stack_team_ids=stack_team_ids,
                    stack_team_probs=stack_team_probs,
                    salaries=salaries,
                    projections=projections,
                    team_id=team_id,
                    opp_id=opp_id,
                    salary_cap=salary_cap,
                    min_salary=m_sal,
                    proj_floor=p_flr,
                    stack_prob=s_prob,
                    salary_bias_exp=sal_b,
                    proj_bias_alpha=pr_b,
                )
                if len(res) > 0:
                    pilot_chunks.append(res)
            if not pilot_chunks:
                break
            pilot = np.vstack(pilot_chunks)
            counts_p = np.bincount(pilot.ravel(), minlength=n_players).astype(np.float64) / float(len(pilot))
            # Multiplicative damped raking on pitchers, hitters, and team stack weights
            p_ratio = np.clip((norm_target[p_pool] + 1e-4) / (counts_p[p_pool] + 1e-4), 0.30, 3.2)
            p_weights[p_pool] *= np.power(p_ratio, 0.70)
            h_idx = np.flatnonzero(h_mask)
            h_ratio = np.clip((norm_target[h_idx] + 1e-4) / (counts_p[h_idx] + 1e-4), 0.30, 3.2)
            h_weights[h_idx] *= np.power(h_ratio, 0.65)
            if len(stack_team_ids) > 0:
                t_adj = []
                for tid in stack_team_ids:
                    arr = team_hitters[int(tid)]
                    tgt_t = float(norm_target[arr].sum()) + 1e-3
                    real_t = float(counts_p[arr].sum()) + 1e-3
                    t_adj.append(np.clip(tgt_t / real_t, 0.4, 2.5) ** 0.55)
                stack_team_probs = stack_team_probs * np.array(t_adj, dtype=np.float64)
                stack_team_probs /= stack_team_probs.sum()

    # Deduplicate candidate_lineups_idx up front by canonical sorted 9-player key (preserving first-seen order)
    # so all_lineups_idx never holds duplicate 9-player sets that would corrupt duplicate-split EV.
    dedup_cand_idx: Optional[np.ndarray] = None
    if candidate_lineups_idx is not None and len(candidate_lineups_idx) > 0:
        raw_cand = np.asarray(candidate_lineups_idx, dtype=np.int64)
        cand_sorted_be = np.ascontiguousarray(np.sort(raw_cand, axis=1).astype(">i4"))
        row_dtype_c = np.dtype((np.void, cand_sorted_be.dtype.itemsize * 9))
        _, first_pos = np.unique(cand_sorted_be.view(row_dtype_c).ravel(), return_index=True)
        first_pos = np.sort(first_pos)
        dedup_cand_idx = raw_cand[first_pos]

    # Main vectorized generation loop per tier
    n_cand = len(dedup_cand_idx) if dedup_cand_idx is not None else 0
    target_field_n = max(1, int(field_size) - n_cand)
    collected: List[np.ndarray] = []

    for _, frac, s_prob, m_sal, p_flr, sal_b, pr_b in tier_specs:
        need_tier = int(round(target_field_n * frac))
        if need_tier <= 0:
            continue
        got_tier = 0
        tier_chunks: List[np.ndarray] = []
        for round_i in range(35):
            if got_tier >= need_tier:
                break
            # Gently relax only if struggling after 15 rounds (e.g. tight 2-game slate)
            cur_min_sal = m_sal if round_i < 15 else max(28_000, m_sal - 1_500)
            cur_floor = p_flr if round_i < 15 else p_flr * 0.88
            rem = need_tier - got_tier
            bsz = int(min(120_000, max(12_000, rem * 4)))
            batch = _sample_batch_mlb(
                batch_size=bsz,
                rng=rng,
                p_pool=p_pool,
                p_weights=p_weights,
                slot_pools=slot_pools,
                h_weights=h_weights,
                team_slot_pools=team_slot_pools,
                team_hitters=team_hitters,
                stack_team_ids=stack_team_ids,
                stack_team_probs=stack_team_probs,
                salaries=salaries,
                projections=projections,
                team_id=team_id,
                opp_id=opp_id,
                salary_cap=salary_cap,
                min_salary=cur_min_sal,
                proj_floor=cur_floor,
                stack_prob=s_prob,
                salary_bias_exp=sal_b,
                proj_bias_alpha=pr_b,
            )
            if len(batch) > 0:
                take = batch[:rem]
                tier_chunks.append(take)
                got_tier += len(take)
        if tier_chunks:
            collected.append(np.vstack(tier_chunks))

    if not collected:
        raise RuntimeError("Vectorized MLB field generator produced 0 valid lineups.")
    gen_field = np.vstack(collected)[:target_field_n]

    # Measure realized field ownership & average salary/projection
    realized_counts = np.bincount(gen_field.ravel(), minlength=n_players).astype(np.float64)
    realized_own = realized_counts / float(len(gen_field))
    active_mask = np.zeros(n_players, dtype=bool)
    active_mask[p_pool] = True
    active_mask[h_mask] = True
    own_mae = float(np.mean(np.abs(realized_own[active_mask] - norm_target[active_mask])))
    own_mae_warn = own_mae > float(prof.max_ownership_mae_warn)
    avg_sal = float(salaries[gen_field].sum(axis=1).mean())
    avg_proj = float(projections[gen_field].sum(axis=1).mean())

    # Fast C-level deduplication via np.unique on sorted canonical 9-player int32 keys
    sorted_field = np.sort(gen_field.astype(np.int32), axis=1)
    uniq_field, uniq_counts = np.unique(sorted_field, axis=0, return_counts=True)

    if dedup_cand_idx is not None and len(dedup_cand_idx) > 0:
        cand_idx = dedup_cand_idx
        cand_sorted = np.sort(cand_idx.astype(np.int32), axis=1)
        # Convert to big-endian >i4 so unsigned byte order of np.void matches exact numeric int32 order
        # (critical when n_players > 256, where little-endian byte order diverges from numeric order).
        row_dtype = np.dtype((np.void, 4 * 9))
        uf_view = np.ascontiguousarray(uniq_field.astype(">i4")).view(row_dtype).ravel()
        cs_view = np.ascontiguousarray(cand_sorted.astype(">i4")).view(row_dtype).ravel()

        pos = np.searchsorted(uf_view, cs_view)
        in_bounds = pos < len(uf_view)
        matched = np.zeros(len(cand_idx), dtype=bool)
        matched[in_bounds] = uf_view[pos[in_bounds]] == cs_view[in_bounds]

        cand_counts = np.ones(len(cand_idx), dtype=np.int64)
        keep_field = np.ones(len(uniq_field), dtype=bool)
        for c_i in np.flatnonzero(matched):
            f_pos = int(pos[c_i])
            if keep_field[f_pos]:
                cand_counts[c_i] += int(uniq_counts[f_pos])
                keep_field[f_pos] = False

        rem_field = uniq_field[keep_field].astype(np.int64)
        rem_counts = uniq_counts[keep_field].astype(np.int64)
        all_lineups = np.vstack([cand_idx, rem_field]) if len(rem_field) > 0 else cand_idx.copy()
        all_counts = np.concatenate([cand_counts, rem_counts]) if len(rem_counts) > 0 else cand_counts
    else:
        all_lineups = uniq_field.astype(np.int64)
        all_counts = uniq_counts.astype(np.int64)

    elapsed = time.perf_counter() - t0
    return FastFieldResult(
        all_lineups_idx=all_lineups,
        field_counts=all_counts,
        n_candidates=n_cand,
        total_entries=int(all_counts.sum()),
        player_ids=player_ids,
        target_ownership=norm_target,
        realized_ownership=realized_own,
        ownership_mae=own_mae,
        ownership_mae_warning=own_mae_warn,
        avg_field_salary=avg_sal,
        avg_field_proj=avg_proj,
        tier=prof.tier,
        elapsed_s=elapsed,
    )


__all__ = [
    "CANONICAL_FIELD_TIERS",
    "DEFAULT_FIELD_PROFILE_DIR",
    "FastFieldResult",
    "MLBFieldTierProfile",
    "MLB_SLOT_NAMES",
    "check_field_too_weak",
    "generate_mlb_field_fast",
    "load_field_tier_profile",
]
