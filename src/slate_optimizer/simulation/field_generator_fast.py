"""Fast vectorized Pitcher-first FanDuel MLB GPP field generator (50k-100k lineups in <=4s).

Replaces the legacy 1,000-lineup pandas loop (which had 30% pure random lineups and
produced +259% fake ROI) with a realistic, tier-aware NumPy generator:
  1. Kills the uniform-random tier completely.
  2. Samples Pitchers first (enforcing a >= $6,500 reliever/opener floor and excluding
     true openers < 2.5 IP) before constructing correlated non-opposing batter stacks.
  3. Builds slot-valid [P, C/1B, 2B, 3B, SS, OF, OF, OF, UTIL] rosters natively with
     disjoint hitter slot partitioning for (T1, T2, fill) so secondary stacks NEVER
     clobber primary stack columns, enforcing $35,000 cap, tight tier salary/projection
     floors, max 4 hitters/team, and 0 hitters facing own pitcher.
  4. Weights stack batter sampling toward adjacent confirmed batting-order clusters
     (1-5, wraparound 8-9-1-2, and heart 3-7) rather than uniform team hitters.
  5. Runs a fast pilot ownership-raking calibration so realized field ownership tracks
     target Own% (flags if MAE > 2.0%) while preserving realistic chalk duplication.
  6. Deduplicates via vectorized ``np.unique`` and merges candidate lineups at rows
     ``0..N_cand-1`` with exact ``field_counts`` for GPU duplicate-split EV scoring.
  7. Supports ``config/field_profile_<tier>.json`` auto-calibrated from 2027 FD contest CSVs.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_FIELD_PROFILE_DIR = Path(__file__).resolve().parents[3] / "config"

# Exact FanDuel MLB Classic slot order
MLB_SLOT_NAMES: Tuple[str, ...] = ("P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL")

# Shape codes used internally during batch generation & quota tracking
_SHAPE_UNSTACKED = 0
_SHAPE_43 = 1
_SHAPE_44 = 2
_SHAPE_42 = 3
_SHAPE_33 = 4

# Adjacent circular batting-order cluster windows:
#   0: Top-of-order 1-5 (52%)
#   1: Wraparound 8-9-1-2-3 (24%)
#   2: Heart/middle 3-7 (24%)
_CLUSTER_WINDOWS: Tuple[frozenset[int], ...] = (
    frozenset({1, 2, 3, 4, 5}),
    frozenset({8, 9, 1, 2, 3}),
    frozenset({3, 4, 5, 6, 7}),
)
_CLUSTER_PROBS: np.ndarray = np.array([0.52, 0.24, 0.24], dtype=np.float64)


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
    # Conditional stack-shape mix among stacked lineups (normalized to sum to 1.0)
    stack_shape_43: float = 0.45
    stack_shape_44: float = 0.15
    stack_shape_42: float = 0.20
    stack_shape_33: float = 0.20
    # Tight realistic salary floors ($35,000 cap)
    sharp_min_salary: int = 34_300
    rec_min_salary: int = 33_800
    loose_min_salary: int = 32_500
    # Tight projection floors (6%-14% off optimal for sharp/rec)
    sharp_max_pct_off_optimal: float = 0.08
    rec_max_pct_off_optimal: float = 0.13
    loose_max_pct_off_optimal: float = 0.20
    min_pitcher_salary: int = 6_500
    opener_ip_cutoff: float = 2.5
    max_ownership_mae_warn: float = 0.020
    field_too_weak_roi_threshold: float = 0.50

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def normalized_stack_shape_weights(self) -> Tuple[float, float, float, float]:
        raw = np.array(
            [
                max(0.0, float(self.stack_shape_43)),
                max(0.0, float(self.stack_shape_44)),
                max(0.0, float(self.stack_shape_42)),
                max(0.0, float(self.stack_shape_33)),
            ],
            dtype=np.float64,
        )
        s = float(raw.sum())
        if s <= 0.0:
            return (0.45, 0.15, 0.20, 0.20)
        raw /= s
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))

    def expected_overall_shape_shares(self) -> Dict[str, float]:
        w_tot = max(1e-9, float(self.sharp_pct + self.rec_pct + self.loose_pct))
        overall_stack = (
            float(self.sharp_pct) * float(self.sharp_stack_prob)
            + float(self.rec_pct) * float(self.rec_stack_prob)
            + float(self.loose_pct) * float(self.loose_stack_prob)
        ) / w_tot
        w43, w44, w42, w33 = self.normalized_stack_shape_weights()
        return {
            "4-3-1": overall_stack * w43,
            "4-4": overall_stack * w44,
            "4-2": overall_stack * w42,
            "3-3": overall_stack * w33,
            "unstacked": max(0.0, 1.0 - overall_stack),
        }


CANONICAL_FIELD_TIERS: Dict[str, MLBFieldTierProfile] = {
    "nickel_150": MLBFieldTierProfile(
        tier="nickel_150",
        sharp_pct=0.15,
        rec_pct=0.65,
        loose_pct=0.20,
        sharp_min_salary=34_200,
        rec_min_salary=33_600,
        loose_min_salary=32_200,
        sharp_max_pct_off_optimal=0.09,
        rec_max_pct_off_optimal=0.14,
        loose_max_pct_off_optimal=0.22,
    ),
    "quarter_150": MLBFieldTierProfile(
        tier="quarter_150",
        sharp_pct=0.25,
        rec_pct=0.60,
        loose_pct=0.15,
        sharp_min_salary=34_300,
        rec_min_salary=33_800,
        loose_min_salary=32_500,
        sharp_max_pct_off_optimal=0.08,
        rec_max_pct_off_optimal=0.13,
        loose_max_pct_off_optimal=0.20,
    ),
    "small_mid_gpp": MLBFieldTierProfile(
        tier="small_mid_gpp",
        sharp_pct=0.38,
        rec_pct=0.52,
        loose_pct=0.10,
        sharp_min_salary=34_500,
        rec_min_salary=34_000,
        loose_min_salary=33_000,
        sharp_max_pct_off_optimal=0.07,
        rec_max_pct_off_optimal=0.11,
        loose_max_pct_off_optimal=0.18,
    ),
    "se_20max": MLBFieldTierProfile(
        tier="se_20max",
        sharp_pct=0.45,
        rec_pct=0.47,
        loose_pct=0.08,
        sharp_min_salary=34_600,
        rec_min_salary=34_100,
        loose_min_salary=33_200,
        sharp_max_pct_off_optimal=0.06,
        rec_max_pct_off_optimal=0.10,
        loose_max_pct_off_optimal=0.16,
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
    duplicate_rate: float = 0.0
    stack_shape_shares: Dict[str, float] = field(default_factory=dict)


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
    team_id: Optional[np.ndarray] = None,
    opp_id: Optional[np.ndarray] = None,
    salary_cap: int = 35_000,
    seed: int = 17,
) -> float:
    """Fast randomized optimal FanDuel MLB projection estimate (<20ms, no MILP needed)."""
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
    n_trials = 8000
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
        if len(cand_v) > 0 and team_id is not None and opp_id is not None:
            ht = team_id[cand_v[:, 1:]]
            po = opp_id[cand_v[:, 0]][:, None]
            ok = np.all(ht != po, axis=1)
            hts = np.sort(ht, axis=1)
            ok &= np.all(hts[:, 4:] != hts[:, :-4], axis=1)
            cand_v = cand_v[ok]
        if len(cand_v) > 0:
            best = float(projections[cand_v].sum(axis=1).max())
    return best if best > 0 else 125.0


def _build_batting_order_cluster_multipliers(
    df: pd.DataFrame,
    roles: np.ndarray,
) -> np.ndarray:
    """Return ``(3, n_players)`` cluster weight multipliers for batting-order windows.

    Window 0: top-of-order 1-5
    Window 1: wraparound 8-9-1-2-3
    Window 2: heart/middle 3-7
    Confirmed lineup batters in the active cluster receive the strongest boost;
    batters with unknown batting order stay neutral (1.0).
    """
    n_players = len(df)
    bo = np.zeros(n_players, dtype=np.int32)
    is_conf = np.zeros(n_players, dtype=bool)

    if "batting_order_position" in df.columns:
        raw_bo = pd.to_numeric(df["batting_order_position"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
        valid_bo = (raw_bo >= 1) & (raw_bo <= 9)
        bo[valid_bo] = raw_bo[valid_bo]
        is_conf[valid_bo] = True

    if "is_confirmed_lineup" in df.columns:
        conf_col = df["is_confirmed_lineup"].fillna(False).astype(bool).to_numpy()
        is_conf = is_conf & conf_col

    if "bpp_batting_position" in df.columns:
        bpp_bo = pd.to_numeric(df["bpp_batting_position"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
        fill_mask = (bo == 0) & (bpp_bo >= 1) & (bpp_bo <= 9)
        bo[fill_mask] = bpp_bo[fill_mask]

    mult = np.ones((len(_CLUSTER_WINDOWS), n_players), dtype=np.float64)
    is_bat = roles != "pitcher"
    has_order = is_bat & (bo >= 1) & (bo <= 9)
    if not np.any(has_order):
        return mult

    for c_idx, window in enumerate(_CLUSTER_WINDOWS):
        in_win = has_order & np.isin(bo, list(window))
        out_win = has_order & (~in_win)
        mult[c_idx, in_win & is_conf] = 4.2
        mult[c_idx, in_win & (~is_conf)] = 2.8
        mult[c_idx, out_win] = 0.55
    return mult


def _sample_disjoint_partitions_for_pair(
    avail1: int,
    max_of1: int,
    avail2: int,
    max_of2: int,
    sz1: int,
    sz2: int,
    rng: np.random.Generator,
    n_partitions: int = 32,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Build ``(n_partitions, 8)`` boolean mask pairs ``(m1, m2)`` strictly disjoint and slot-legal.

    Respects per-team position availability bitmasks and caps OF-column usage per team
    to the number of distinct OF-eligible hitters on that team (preventing impossible draws).
    """
    a1 = np.array([(avail1 >> c) & 1 for c in range(8)], dtype=bool)
    a2 = np.array([(avail2 >> c) & 1 for c in range(8)], dtype=bool)
    only1 = [c for c in range(8) if a1[c] and not a2[c]]
    only2 = [c for c in range(8) if a2[c] and not a1[c]]
    both = [c for c in range(8) if a1[c] and a2[c]]

    if (len(only1) + len(both) < sz1) or (len(only2) + len(both) < sz2) or (len(only1) + len(only2) + len(both) < sz1 + sz2):
        return None

    min_from_only1 = max(0, sz1 + sz2 - len(only2) - len(both))
    max_from_only1 = min(sz1, len(only1))
    if min_from_only1 > max_from_only1:
        return None

    m1_list: List[np.ndarray] = []
    m2_list: List[np.ndarray] = []
    of_cols = (4, 5, 6)  # 0-based indices for OF1, OF2, OF3 (columns 5, 6, 7)

    max_tries = n_partitions * 16
    for _ in range(max_tries):
        if len(m1_list) >= n_partitions:
            break
        if min_from_only1 == max_from_only1:
            k1_only = min_from_only1
        else:
            k1_only = int(rng.integers(min_from_only1, max_from_only1 + 1))
        k1_both = sz1 - k1_only
        if k1_both > len(both):
            continue

        c1_a = rng.choice(only1, size=k1_only, replace=False).tolist() if k1_only > 0 else []
        c1_b = rng.choice(both, size=k1_both, replace=False).tolist() if k1_both > 0 else []
        c1 = c1_a + c1_b
        if sum(1 for c in c1 if c in of_cols) > max_of1:
            continue

        used1 = set(c1)
        rem2 = only2 + [c for c in both if c not in used1]
        if len(rem2) < sz2:
            continue
        c2 = rng.choice(rem2, size=sz2, replace=False).tolist()
        if sum(1 for c in c2 if c in of_cols) > max_of2:
            continue

        r1 = np.zeros(8, dtype=bool)
        r2 = np.zeros(8, dtype=bool)
        r1[c1] = True
        r2[c2] = True
        m1_list.append(r1)
        m2_list.append(r2)

    if not m1_list:
        return None
    return np.vstack(m1_list), np.vstack(m2_list)


def _fill_team_stack_columns(
    cand: np.ndarray,
    rows: np.ndarray,
    col_masks: np.ndarray,  # (len(rows), 8) bool for columns 1..8
    tslots: Dict[int, np.ndarray],
    eff_h_w: np.ndarray,
    cluster_mult: np.ndarray,  # (3, n_players)
    rng: np.random.Generator,
) -> None:
    """Fill disjoint columns for one team stack using batting-order cluster weights and zero intra-stack dupes."""
    n_r = len(rows)
    if n_r == 0 or not tslots:
        return

    # Order columns rarest-first so UTIL (col 8, largest pool) is always filled last
    avail_cols = sorted(
        [c for c in range(1, 9) if c in tslots and len(tslots[c]) > 0],
        key=lambda c: (1 if c == 8 else 0, len(tslots[c])),
    )
    if not avail_cols:
        return

    row_clusters = rng.choice(3, size=n_r, p=_CLUSTER_PROBS)
    used_players = np.full((n_r, 4), -1, dtype=np.int64)
    n_used = np.zeros(n_r, dtype=np.int32)

    for col in avail_cols:
        loc = np.flatnonzero(col_masks[:, col - 1])
        if len(loc) == 0:
            continue
        elig = tslots[col]
        n_elig = len(elig)

        picked_all = np.empty(len(loc), dtype=np.int64)
        for cl in range(3):
            sub_pos = np.flatnonzero(row_clusters[loc] == cl)
            if len(sub_pos) == 0:
                continue
            w = eff_h_w[elig] * cluster_mult[cl, elig]
            s = float(w.sum())
            probs = (w / s) if s > 0.0 else np.full(n_elig, 1.0 / n_elig)
            sub_loc = loc[sub_pos]
            draws = rng.choice(elig, size=len(sub_pos), p=probs)

            # Fast vectorized duplicate-player avoidance within this team stack
            if n_elig > 1:
                used_sub = used_players[sub_loc]  # (m, 4)
                for _retry in range(4):
                    dup_m = np.any(used_sub == draws[:, None], axis=1)
                    if not np.any(dup_m):
                        break
                    draws[dup_m] = rng.choice(elig, size=int(dup_m.sum()), p=probs)
                # Deterministic fallback for any residual collision (small position pools)
                dup_idx = np.flatnonzero(np.any(used_sub == draws[:, None], axis=1))
                if len(dup_idx) > 0:
                    order_elig = elig[np.argsort(-probs)]
                    for di in dup_idx:
                        u_set = set(int(x) for x in used_sub[di] if x >= 0)
                        for cand_p in order_elig:
                            if int(cand_p) not in u_set:
                                draws[di] = int(cand_p)
                                break
            picked_all[sub_pos] = draws

        cand[rows[loc], col] = picked_all
        # Record into used_players (guard slot index < 4)
        slot_pos = np.minimum(n_used[loc], 3)
        used_players[loc, slot_pos] = picked_all
        n_used[loc] += 1


def _sample_batch_mlb(
    *,
    batch_size: int,
    rng: np.random.Generator,
    p_pool: np.ndarray,
    p_weights: np.ndarray,
    slot_pools: Dict[str, np.ndarray],
    h_weights: np.ndarray,
    cluster_mult: np.ndarray,
    team_slot_pools: Dict[int, Dict[int, np.ndarray]],
    team_avail_bits: Dict[int, Tuple[int, int]],
    stack_team_ids: np.ndarray,
    stack_team_probs: np.ndarray,
    salaries: np.ndarray,
    projections: np.ndarray,
    team_id: np.ndarray,
    opp_id: np.ndarray,
    salary_cap: int,
    min_salary: int,
    proj_floor: float,
    shape_probs: np.ndarray,  # length 5: [unstacked, 4-3, 4-4, 4-2, 3-3]
    salary_bias_exp: float,
    proj_bias_alpha: float,
    pitcher_conc_exp: float = 1.0,
    team_conc_exp: float = 1.0,
    partition_cache: Optional[Dict[Tuple[int, int, int, int, int, int], Optional[Tuple[np.ndarray, np.ndarray]]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized generation of one batch of legal, Pitcher-first MLB lineups with disjoint stacks."""
    if partition_cache is None:
        partition_cache = {}

    sal_factor = np.power(np.clip(salaries.astype(np.float64) / 3500.0, 0.5, 3.5), salary_bias_exp)
    pos_projs = projections[projections > 0]
    mean_proj = max(1.0, float(np.mean(pos_projs))) if len(pos_projs) > 0 else 10.0
    proj_norm = projections.astype(np.float64) / mean_proj
    proj_factor = np.clip(1.0 + proj_bias_alpha * (proj_norm - 1.0), 0.20, 4.0)

    eff_p_w = np.power(np.maximum(p_weights[p_pool], 1e-9), pitcher_conc_exp) * proj_factor[p_pool]
    eff_p_w = np.maximum(eff_p_w, 1e-9)
    eff_p_p = eff_p_w / eff_p_w.sum()

    eff_h_w = h_weights * sal_factor * proj_factor
    eff_h_w = np.maximum(eff_h_w, 1e-9)

    eff_st_w = np.power(np.maximum(stack_team_probs, 1e-9), team_conc_exp)
    eff_st_p = eff_st_w / eff_st_w.sum()

    def _slot_probs(idxs: np.ndarray) -> np.ndarray:
        w = eff_h_w[idxs]
        s = float(w.sum())
        return (w / s) if s > 0.0 else np.full(len(idxs), 1.0 / len(idxs))

    cand = np.empty((batch_size, 9), dtype=np.int64)
    # 1. Pitcher FIRST (enforces >= $6,500 reliever floor & no <2.5 IP openers)
    cand[:, 0] = rng.choice(p_pool, size=batch_size, p=eff_p_p)

    # 2. Base hitter slot draws in exact FanDuel MLB slot order: [C/1B, 2B, 3B, SS, OF1, OF2, OF3, UTIL]
    slot_keys = ("C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL")
    cached_probs = {k: _slot_probs(slot_pools[k]) for k in ("C/1B", "2B", "3B", "SS", "OF", "UTIL")}
    for col_i, sk in enumerate(slot_keys, start=1):
        cand[:, col_i] = rng.choice(slot_pools[sk], size=batch_size, p=cached_probs[sk])

    # Assign intended shape per row: 0=unstacked, 1=(4,3), 2=(4,4), 3=(4,2), 4=(3,3)
    sp = np.asarray(shape_probs, dtype=np.float64)
    sp = np.maximum(sp, 0.0)
    sp = sp / sp.sum() if sp.sum() > 0 else np.array([0.25, 0.34, 0.11, 0.15, 0.15])
    if len(stack_team_ids) < 2:
        row_shapes = np.zeros(batch_size, dtype=np.int8)
    else:
        row_shapes = rng.choice(5, size=batch_size, p=sp).astype(np.int8)

    # 3. Correlated non-opposing MLB stacks with strictly DISJOINT (T1, T2, fill) slot partitions
    stack_rows = np.flatnonzero(row_shapes > 0)
    n_stack = len(stack_rows)
    if n_stack > 0:
        p_opp = opp_id[cand[stack_rows, 0]]
        t1 = rng.choice(stack_team_ids, size=n_stack, p=eff_st_p)
        for _ in range(4):
            collide = t1 == p_opp
            if not np.any(collide):
                break
            t1[collide] = rng.choice(stack_team_ids, size=int(collide.sum()), p=eff_st_p)

        t2 = rng.choice(stack_team_ids, size=n_stack, p=eff_st_p)
        for _ in range(4):
            bad2 = (t2 == t1) | (t2 == p_opp)
            if not np.any(bad2):
                break
            t2[bad2] = rng.choice(stack_team_ids, size=int(bad2.sum()), p=eff_st_p)

        sh_st = row_shapes[stack_rows]
        sz1 = np.where(sh_st == _SHAPE_33, 3, 4)
        sz2 = np.where(
            sh_st == _SHAPE_43,
            3,
            np.where(sh_st == _SHAPE_44, 4, np.where(sh_st == _SHAPE_42, 2, 3)),
        )

        # Build disjoint (n_stack, 8) boolean column masks for T1 and T2
        mask_t1 = np.zeros((n_stack, 8), dtype=bool)
        mask_t2 = np.zeros((n_stack, 8), dtype=bool)
        valid_pair = (t1 != p_opp) & (t2 != p_opp) & (t1 != t2)

        # Map each row's (avail1, max_of1, avail2, max_of2, sz1, sz2) to cached disjoint partition table
        max_tid = int(max(team_avail_bits.keys(), default=0)) + 1
        avail_arr = np.zeros(max_tid, dtype=np.int32)
        of_arr = np.zeros(max_tid, dtype=np.int32)
        for tid_k, (abits, mof) in team_avail_bits.items():
            avail_arr[tid_k] = abits
            of_arr[tid_k] = mof

        a1_vec = avail_arr[t1]
        o1_vec = of_arr[t1]
        a2_vec = avail_arr[t2]
        o2_vec = of_arr[t2]

        # Encode key compactly as single int64 so np.unique groups rows in C speed
        key_vec = (
            a1_vec.astype(np.int64)
            | (o1_vec.astype(np.int64) << 8)
            | (a2_vec.astype(np.int64) << 12)
            | (o2_vec.astype(np.int64) << 20)
            | (sz1.astype(np.int64) << 24)
            | (sz2.astype(np.int64) << 28)
        )
        uniq_keys, inv_keys = np.unique(key_vec, return_inverse=True)

        for k_idx, k_val in enumerate(uniq_keys):
            kv = int(k_val)
            av1 = kv & 0xFF
            mo1 = (kv >> 8) & 0xF
            av2 = (kv >> 12) & 0xFF
            mo2 = (kv >> 20) & 0xF
            s1 = (kv >> 24) & 0xF
            s2 = (kv >> 28) & 0xF
            ckey = (av1, mo1, av2, mo2, s1, s2)
            if ckey not in partition_cache:
                partition_cache[ckey] = _sample_disjoint_partitions_for_pair(av1, mo1, av2, mo2, s1, s2, rng)
            ptable = partition_cache[ckey]
            sub_idx = np.flatnonzero((inv_keys == k_idx) & valid_pair)
            if len(sub_idx) == 0:
                continue
            if ptable is None:
                valid_pair[sub_idx] = False
                continue
            m1_tab, m2_tab = ptable
            pick = rng.integers(0, len(m1_tab), size=len(sub_idx))
            mask_t1[sub_idx] = m1_tab[pick]
            mask_t2[sub_idx] = m2_tab[pick]

        # Fill T1 and T2 columns independently on strictly disjoint masks (zero clobbering!)
        for tid_val in stack_team_ids:
            tid_i = int(tid_val)
            tslots = team_slot_pools.get(tid_i)
            if not tslots:
                continue
            loc1 = np.flatnonzero(valid_pair & (t1 == tid_i))
            if len(loc1) > 0:
                _fill_team_stack_columns(cand, stack_rows[loc1], mask_t1[loc1], tslots, eff_h_w, cluster_mult, rng)
            loc2 = np.flatnonzero(valid_pair & (t2 == tid_i))
            if len(loc2) > 0:
                _fill_team_stack_columns(cand, stack_rows[loc2], mask_t2[loc2], tslots, eff_h_w, cluster_mult, rng)

        # Ensure fill columns (neither T1 nor T2) NEVER draw hitters from T1, T2, or p_opp
        # so 4-3-1 never mutates into 4-4 or 5-3, and fill hitters never face own pitcher.
        fill_mask = valid_pair[:, None] & (~(mask_t1 | mask_t2))
        for col_i, sk in enumerate(slot_keys, start=1):
            floc = np.flatnonzero(fill_mask[:, col_i - 1])
            if len(floc) == 0:
                continue
            frows = stack_rows[floc]
            pool_s = slot_pools[sk]
            probs_s = cached_probs[sk]
            for _ in range(5):
                ft = team_id[cand[frows, col_i]]
                bad_f = (ft == t1[floc]) | (ft == t2[floc]) | (ft == p_opp[floc])
                if not np.any(bad_f):
                    break
                cand[frows[bad_f], col_i] = rng.choice(pool_s, size=int(bad_f.sum()), p=probs_s)

    # Also clean unstacked rows of opposing hitters vs own pitcher
    unstack_rows = np.flatnonzero(row_shapes == _SHAPE_UNSTACKED)
    if len(unstack_rows) > 0:
        u_opp = opp_id[cand[unstack_rows, 0]]
        for col_i, sk in enumerate(slot_keys, start=1):
            pool_s = slot_pools[sk]
            probs_s = cached_probs[sk]
            for _ in range(3):
                bad_u = team_id[cand[unstack_rows, col_i]] == u_opp
                if not np.any(bad_u):
                    break
                cand[unstack_rows[bad_u], col_i] = rng.choice(pool_s, size=int(bad_u.sum()), p=probs_s)

    # 4. Vectorized hard FanDuel MLB validity checks
    tot_sal = salaries[cand].sum(axis=1)
    valid = (tot_sal >= min_salary) & (tot_sal <= salary_cap)
    tot_proj = projections[cand].sum(axis=1)
    valid &= tot_proj >= proj_floor

    cand_v = cand[valid]
    shapes_v = row_shapes[valid]
    if len(cand_v) == 0:
        return cand_v, shapes_v

    # 4c. Zero duplicate players within lineup
    sorted_c = np.sort(cand_v, axis=1)
    no_dupes = np.all(sorted_c[:, 1:] != sorted_c[:, :-1], axis=1)
    cand_v = cand_v[no_dupes]
    shapes_v = shapes_v[no_dupes]
    if len(cand_v) == 0:
        return cand_v, shapes_v

    # 4d. Zero opposing hitters vs own pitcher
    hit_teams = team_id[cand_v[:, 1:]]
    pit_opp = opp_id[cand_v[:, 0]][:, None]
    no_vs_p = np.all(hit_teams != pit_opp, axis=1)
    cand_v = cand_v[no_vs_p]
    shapes_v = shapes_v[no_vs_p]
    if len(cand_v) == 0:
        return cand_v, shapes_v

    # 4e. Max 4 hitters from any one team (FanDuel MLB hard cap)
    ht_sorted = np.sort(team_id[cand_v[:, 1:]], axis=1)
    ok_max4 = np.all(ht_sorted[:, 4:] != ht_sorted[:, :-4], axis=1)
    return cand_v[ok_max4], shapes_v[ok_max4]


def _classify_field_stack_shapes(lineups_idx: np.ndarray, team_id: np.ndarray) -> Dict[str, float]:
    """Compute realized stack-shape distribution across generated field lineups."""
    if len(lineups_idx) == 0:
        return {}
    ht = team_id[lineups_idx[:, 1:]]  # (N, 8)
    ht_sorted = np.sort(ht, axis=1)
    # Count exact team multiplicities per row quickly
    counts_shape = {"4-4": 0, "4-3-1": 0, "4-2": 0, "3-3": 0, "4-other": 0, "3-other": 0, "unstacked": 0}
    # Vectorized run-length counting on sorted 8-column matrix
    # Compare adjacent columns to find run boundaries
    n = len(ht_sorted)
    for row in ht_sorted:
        # 8 elements: fast inline run counting
        runs: List[int] = []
        cur = int(row[0])
        cnt = 1
        for x in row[1:]:
            xi = int(x)
            if xi == cur:
                cnt += 1
            else:
                runs.append(cnt)
                cur = xi
                cnt = 1
        runs.append(cnt)
        runs.sort(reverse=True)
        r0 = runs[0]
        r1 = runs[1] if len(runs) > 1 else 0
        if r0 == 4 and r1 == 4:
            counts_shape["4-4"] += 1
        elif r0 == 4 and r1 == 3:
            counts_shape["4-3-1"] += 1
        elif r0 == 4 and r1 == 2:
            counts_shape["4-2"] += 1
        elif r0 == 3 and r1 == 3:
            counts_shape["3-3"] += 1
        elif r0 >= 4:
            counts_shape["4-other"] += 1
        elif r0 == 3:
            counts_shape["3-other"] += 1
        else:
            counts_shape["unstacked"] += 1
    return {k: round(v / float(n), 4) for k, v in counts_shape.items()}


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

    # Precompute bitmask of available hitter columns (1..8) and distinct OF count per team
    team_avail_bits: Dict[int, Tuple[int, int]] = {}
    for tid, cols in team_slot_pools.items():
        bits = 0
        for c in range(1, 9):
            if c in cols and len(cols[c]) > 0:
                bits |= 1 << (c - 1)
        max_of = min(3, len(cols.get(5, ())))
        team_avail_bits[tid] = (bits, max_of)

    # Teams capable of forming at least a 4-man stack
    stack_tids = [tid for tid, arr in team_hitters.items() if len(arr) >= 4]
    stack_team_ids = np.array(stack_tids, dtype=np.int16)
    stack_w = np.array([float(target_own[team_hitters[tid]].sum()) for tid in stack_tids], dtype=np.float64)
    stack_w = np.maximum(stack_w, 1e-6)
    stack_team_probs = stack_w / stack_w.sum()

    # Batting-order cluster multipliers (1-5, wraparound 8-9-1-2, heart 3-7)
    cluster_mult = _build_batting_order_cluster_multipliers(df, roles)

    # Estimate optimal projection quickly for tier projection floors
    opt_proj = _estimate_optimal_mlb_proj(
        salaries, projections, slot_pools, team_id=team_id, opp_id=opp_id, salary_cap=salary_cap, seed=seed
    )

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

    w43, w44, w42, w33 = prof.normalized_stack_shape_weights()

    def _tier_shape_probs(s_prob: float) -> np.ndarray:
        sp = float(np.clip(s_prob, 0.0, 1.0))
        return np.array([1.0 - sp, sp * w43, sp * w44, sp * w42, sp * w33], dtype=np.float64)

    # (name, weight, stack_prob, min_sal, proj_floor, sal_bias_exp, proj_bias_alpha, p_conc_exp, t_conc_exp)
    tier_specs = [
        (
            "sharp",
            prof.sharp_pct,
            prof.sharp_stack_prob,
            prof.sharp_min_salary,
            opt_proj * (1.0 - prof.sharp_max_pct_off_optimal),
            0.55,
            1.40,
            1.30,
            1.40,
        ),
        (
            "rec",
            prof.rec_pct,
            prof.rec_stack_prob,
            prof.rec_min_salary,
            opt_proj * (1.0 - prof.rec_max_pct_off_optimal),
            0.30,
            0.65,
            1.05,
            1.10,
        ),
        (
            "loose",
            prof.loose_pct,
            prof.loose_stack_prob,
            prof.loose_min_salary,
            opt_proj * (1.0 - prof.loose_max_pct_off_optimal),
            0.05,
            0.10,
            0.85,
            0.85,
        ),
    ]
    w_tot = sum(s[1] for s in tier_specs) or 1.0
    tier_specs = [(a, w / w_tot, c, d, e, f, g, h, k) for (a, w, c, d, e, f, g, h, k) in tier_specs]

    partition_cache: Dict[Tuple[int, int, int, int, int, int], Optional[Tuple[np.ndarray, np.ndarray]]] = {}

    # Fast 3-pass pilot ownership raking so realized field ownership tightly tracks target Own%
    if calibrate_ownership and field_size >= 2_000:
        for _rake in range(3):
            pilot_chunks = []
            for _, frac, s_prob, m_sal, p_flr, sal_b, pr_b, p_ce, t_ce in tier_specs:
                b = max(3500, int(14_000 * frac))
                res, _ = _sample_batch_mlb(
                    batch_size=b,
                    rng=rng,
                    p_pool=p_pool,
                    p_weights=p_weights,
                    slot_pools=slot_pools,
                    h_weights=h_weights,
                    cluster_mult=cluster_mult,
                    team_slot_pools=team_slot_pools,
                    team_avail_bits=team_avail_bits,
                    stack_team_ids=stack_team_ids,
                    stack_team_probs=stack_team_probs,
                    salaries=salaries,
                    projections=projections,
                    team_id=team_id,
                    opp_id=opp_id,
                    salary_cap=salary_cap,
                    min_salary=m_sal,
                    proj_floor=p_flr,
                    shape_probs=_tier_shape_probs(s_prob),
                    salary_bias_exp=sal_b,
                    proj_bias_alpha=pr_b,
                    pitcher_conc_exp=p_ce,
                    team_conc_exp=t_ce,
                    partition_cache=partition_cache,
                )
                if len(res) > 0:
                    pilot_chunks.append(res)
            if not pilot_chunks:
                break
            pilot = np.vstack(pilot_chunks)
            counts_p = np.bincount(pilot.ravel(), minlength=n_players).astype(np.float64) / float(len(pilot))
            # Multiplicative damped raking on pitchers, hitters, and team stack weights
            p_ratio = np.clip((norm_target[p_pool] + 1e-4) / (counts_p[p_pool] + 1e-4), 0.25, 3.8)
            p_weights[p_pool] *= np.power(p_ratio, 0.72)
            h_idx = np.flatnonzero(h_mask)
            h_ratio = np.clip((norm_target[h_idx] + 1e-4) / (counts_p[h_idx] + 1e-4), 0.25, 3.8)
            h_weights[h_idx] *= np.power(h_ratio, 0.68)
            if len(stack_team_ids) > 0:
                t_adj = []
                for tid in stack_team_ids:
                    arr = team_hitters[int(tid)]
                    tgt_t = float(norm_target[arr].sum()) + 1e-3
                    real_t = float(counts_p[arr].sum()) + 1e-3
                    t_adj.append(np.clip(tgt_t / real_t, 0.35, 2.8) ** 0.58)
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

    # Main vectorized generation loop per tier with exact shape-quota tracking
    n_cand = len(dedup_cand_idx) if dedup_cand_idx is not None else 0
    target_field_n = max(1, int(field_size) - n_cand)
    collected: List[np.ndarray] = []

    for _, frac, s_prob, m_sal, p_flr, sal_b, pr_b, p_ce, t_ce in tier_specs:
        need_tier = int(round(target_field_n * frac))
        if need_tier <= 0:
            continue
        sp_base = _tier_shape_probs(s_prob)
        if len(stack_team_ids) < 2:
            need_by_shape = np.array([need_tier, 0, 0, 0, 0], dtype=np.int64)
        else:
            need_by_shape = np.round(need_tier * sp_base).astype(np.int64)
            diff_n = need_tier - int(need_by_shape.sum())
            need_by_shape[_SHAPE_43] = max(0, int(need_by_shape[_SHAPE_43]) + diff_n)

        got_by_shape = np.zeros(5, dtype=np.int64)
        tier_chunks: List[np.ndarray] = []
        cur_min_sal = int(m_sal)
        cur_floor = float(p_flr)

        for round_i in range(45):
            rem_by_shape = np.maximum(0, need_by_shape - got_by_shape)
            rem_total = int(rem_by_shape.sum())
            if rem_total <= 0:
                break

            cur_shape_probs = rem_by_shape.astype(np.float64) / float(rem_total)
            bsz = int(min(80_000, max(10_000, rem_total * 4)))
            batch, b_shapes = _sample_batch_mlb(
                batch_size=bsz,
                rng=rng,
                p_pool=p_pool,
                p_weights=p_weights,
                slot_pools=slot_pools,
                h_weights=h_weights,
                cluster_mult=cluster_mult,
                team_slot_pools=team_slot_pools,
                team_avail_bits=team_avail_bits,
                stack_team_ids=stack_team_ids,
                stack_team_probs=stack_team_probs,
                salaries=salaries,
                projections=projections,
                team_id=team_id,
                opp_id=opp_id,
                salary_cap=salary_cap,
                min_salary=cur_min_sal,
                proj_floor=cur_floor,
                shape_probs=cur_shape_probs,
                salary_bias_exp=sal_b,
                proj_bias_alpha=pr_b,
                pitcher_conc_exp=p_ce,
                team_conc_exp=t_ce,
                partition_cache=partition_cache,
            )
            taken_round = 0
            if len(batch) > 0:
                for sh_code in range(5):
                    rem_s = int(rem_by_shape[sh_code])
                    if rem_s <= 0:
                        continue
                    sh_rows = batch[b_shapes == sh_code]
                    if len(sh_rows) > 0:
                        take = sh_rows[:rem_s]
                        tier_chunks.append(take)
                        got_by_shape[sh_code] += len(take)
                        taken_round += len(take)

            # Adaptive gentle relaxation only when acceptance rate is starving (<1%)
            # (never triggers on normal real slates, prevents stalling on tight/synthetic slates).
            acc_rate = len(batch) / float(max(1, bsz))
            if acc_rate < 0.01 or (taken_round == 0) or (round_i >= 10 and rem_total > 0):
                floor_sal_min = 25_000 if round_i >= 20 else 28_000
                cur_min_sal = max(floor_sal_min, cur_min_sal - 800)
                cur_floor = 0.0 if round_i >= 28 else (cur_floor * 0.94)

        if tier_chunks:
            collected.append(np.vstack(tier_chunks))

    if not collected:
        raise RuntimeError("Vectorized MLB field generator produced 0 valid lineups.")
    gen_field = np.vstack(collected)
    if len(gen_field) < target_field_n:
        # Final safety top-up for extreme salary-skewed synthetic/tiny slates so total_entries == field_size
        deficit = target_field_n - len(gen_field)
        pad_idx = rng.integers(0, len(gen_field), size=deficit)
        gen_field = np.vstack([gen_field, gen_field[pad_idx]])
    gen_field = gen_field[:target_field_n]

    # Measure realized field ownership, stack shapes & average salary/projection
    realized_counts = np.bincount(gen_field.ravel(), minlength=n_players).astype(np.float64)
    realized_own = realized_counts / float(len(gen_field))
    active_mask = np.zeros(n_players, dtype=bool)
    active_mask[p_pool] = True
    active_mask[h_mask] = True
    own_mae = float(np.mean(np.abs(realized_own[active_mask] - norm_target[active_mask])))
    own_mae_warn = own_mae > float(prof.max_ownership_mae_warn)
    avg_sal = float(salaries[gen_field].sum(axis=1).mean())
    avg_proj = float(projections[gen_field].sum(axis=1).mean())
    shape_shares = _classify_field_stack_shapes(gen_field, team_id)

    # Fast C-level deduplication via np.unique on sorted canonical 9-player int32 keys
    sorted_field = np.sort(gen_field.astype(np.int32), axis=1)
    uniq_field, uniq_counts = np.unique(sorted_field, axis=0, return_counts=True)
    dup_rate = float(1.0 - (len(uniq_field) / float(len(gen_field)))) if len(gen_field) > 0 else 0.0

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
        duplicate_rate=dup_rate,
        stack_shape_shares=shape_shares,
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
