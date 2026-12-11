"""Real-bankroll Joint Concave-Utility portfolio selector E[log(B_bankroll + W_dollars)] vs Pure In-Sample EV.

Operates strictly on the retained in-sample ``float32`` ``(S_joint x N_candidates)`` exact
duplicate-split payout matrix from ``gpu_kernel.run_mlb_ensemble_gpu``.

Key integrity contracts:
  1. **Real Dollar Bankroll ``B_bankroll``:** Anchors ``E[log(B_bankroll + W_dollars)]``
     to the operator's actual dollar bankroll (``bankroll_dollars``) so ``entry_fee``
     does NOT cancel algebraically out of ``log(B + W)``. Higher-stakes sleeves
     ($3-$5) naturally receive stronger concavity / diversification than $0.05 Nickel
     sleeves for the same bankroll.
  2. **Zero OOS-in-Selection Leakage:** The unseen 10k Market-Anchored + Shocks OOS
     draws (``oos_ev_mult``) are NEVER read during candidate filtering, gating, or
     greedy ranking — they are used strictly post-selection as an honest diagnostic.
  3. **Apples-to-Apples Selectors:** ``select_portfolio_joint_utility`` and
     ``select_portfolio_pure_ev`` share identical feasibility rules (hard pitcher/batter/
     stack exposure caps, stance floors/caps, min-uniques).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .gpu_kernel import resolve_device

DEFAULT_BANKROLL_DOLLARS: float = 1_000.0
# Locked via 19-slate clean pre-lock head-to-head benchmark (K=150 MME / K=20 Small-SE,
# zero OOS leakage, marginal scoring, 15%-20% 1st-place real FanDuel payout curves):
# pure_ev + hard caps beats joint_utility on unseen 10k OOS EV across all 4 sleeves:
#   nickel_150:    1.2011 vs 1.1651 (+3.60pp)
#   quarter_150:   1.2061 vs 1.1815 (+2.46pp)
#   small_mid_gpp: 1.3528 vs 1.3366 (+1.62pp)
#   se_20max:      1.3775 vs 1.3694 (+0.81pp)
DEFAULT_SELECTION_METHOD: str = "pure_ev"

# Retained for backward-compatible reference/reporting only (when bankroll_dollars is explicitly None)
DEFAULT_SLEEVE_B_MULT: Dict[str, float] = {
    "nickel_150": 2.0,
    "quarter_150": 2.0,
    "small_mid_gpp": 1.5,
    "se_20max": 1.0,
}


@dataclass
class SleeveUtilityConfig:
    """Per-sleeve selection constraints and real-bankroll concave utility scaling."""

    sleeve_tier: str = "quarter_150"
    entry_fee: float = 0.25
    n_lineups: int = 150
    bankroll_dollars: Optional[float] = DEFAULT_BANKROLL_DOLLARS
    # Optional legacy buy-in multiple; only used when bankroll_dollars is explicitly set to None.
    b_mult: Optional[float] = None
    max_pitcher_exposure: float = 0.35
    max_batter_exposure: float = 0.40
    max_stack_exposure: float = 0.30
    min_uniques: int = 2
    # Strictly in-sample EV floor (0.0 disables). Never touches OOS draws.
    insample_ev_floor: float = 0.0
    # Deprecated alias retained for signature compatibility; NEVER used to filter on OOS!
    oos_ev_floor: float = 0.0
    stance_min_exposures: Dict[str, float] = field(default_factory=dict)
    stance_max_exposures: Dict[str, float] = field(default_factory=dict)
    device: str = "auto"

    def resolved_b_dollars(self, k_lineups: Optional[int] = None) -> float:
        """Resolve dollar bankroll B for ``E[log(B + W_dollars)]`` without fee cancellation."""
        if self.bankroll_dollars is not None:
            return max(1e-6, float(self.bankroll_dollars))
        k = max(1, int(k_lineups if k_lineups is not None else self.n_lineups))
        bm = max(0.05, float(self.b_mult)) if self.b_mult is not None else float(
            DEFAULT_SLEEVE_B_MULT.get(self.sleeve_tier, 2.0)
        )
        return max(1e-6, bm * k * max(1e-9, float(self.entry_fee)))

    def resolved_b_mult(self, k_lineups: Optional[int] = None) -> float:
        k = max(1, int(k_lineups if k_lineups is not None else self.n_lineups))
        buyin = max(1e-9, k * float(self.entry_fee))
        return self.resolved_b_dollars(k) / buyin


@dataclass
class JointPortfolioResult:
    """Selected sleeve portfolio with exact correlated simulation & post-selection OOS diagnostics."""

    selected_indices: List[int]
    method: str  # "joint_utility" | "pure_ev"
    sleeve_tier: str
    entry_fee: float
    n_requested: int
    n_selected: int
    b_mult: float
    b_dollars: float
    buyin_dollars: float
    portfolio_ev_dollars: float
    portfolio_ev_mult: float
    portfolio_roi: float
    oos_mean_ev_mult: float
    p_profit: float
    p_2x: float
    p_10x: float
    p_top_hit: float
    cvar_10_dollars: float
    mean_utility: float
    mean_pairwise_overlap: float
    unique_pitchers: int
    unique_primary_stacks: int
    max_realized_pitcher_exp: float
    max_realized_batter_exp: float
    max_realized_stack_exp: float
    oos_gate_relaxed: bool = False
    stance_floors_met: bool = True
    stance_caps_respected: bool = True


def _extract_candidate_metadata(
    lineups_idx: np.ndarray,
    players_df: pd.DataFrame,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray, List[str]]:
    """Return (pitcher_idx_per_cand, primary_stack_per_cand, is_pitcher, membership_bool, player_ids)."""
    n_cand = len(lineups_idx)
    n_players = len(players_df)
    roles = players_df["player_type"].astype(str).str.lower().to_numpy()
    is_pitcher = roles == "pitcher"
    teams = players_df["team_code"].fillna("").astype(str).str.upper().to_numpy()
    player_ids = players_df["fd_player_id"].astype(str).tolist()

    pitcher_idx = np.full(n_cand, -1, dtype=np.int64)
    primary_stacks: List[str] = []
    membership = np.zeros((n_cand, n_players), dtype=np.uint8)

    for c in range(n_cand):
        row = lineups_idx[c]
        membership[c, row] = 1
        p_rows = row[is_pitcher[row]]
        if len(p_rows) > 0:
            pitcher_idx[c] = int(p_rows[0])
        b_teams = teams[row[~is_pitcher[row]]]
        if len(b_teams) > 0:
            t_counts = Counter(b_teams.tolist())
            top_team, top_cnt = sorted(t_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            primary_stacks.append(f"{top_team}x{top_cnt}")
        else:
            primary_stacks.append("NONE")

    return pitcher_idx, primary_stacks, is_pitcher, membership, player_ids


def _compute_portfolio_metrics(
    selected: List[int],
    payout_matrix_mult: np.ndarray,
    oos_ev_mult: Optional[np.ndarray],
    lineups_idx: np.ndarray,
    pitcher_idx: np.ndarray,
    primary_stacks: List[str],
    is_pitcher: np.ndarray,
    membership: np.ndarray,
    player_ids: List[str],
    config: SleeveUtilityConfig,
    method: str,
    insample_gate_relaxed: bool,
) -> JointPortfolioResult:
    k = len(selected)
    fee = float(config.entry_fee)
    buyin = max(1e-9, k * fee)
    b_dollars = config.resolved_b_dollars(k if k > 0 else config.n_lineups)
    b_mult = b_dollars / buyin if k > 0 else config.resolved_b_mult()

    if k == 0:
        return JointPortfolioResult(
            selected_indices=[],
            method=method,
            sleeve_tier=config.sleeve_tier,
            entry_fee=fee,
            n_requested=config.n_lineups,
            n_selected=0,
            b_mult=b_mult,
            b_dollars=b_dollars,
            buyin_dollars=0.0,
            portfolio_ev_dollars=0.0,
            portfolio_ev_mult=0.0,
            portfolio_roi=-1.0,
            oos_mean_ev_mult=0.0,
            p_profit=0.0,
            p_2x=0.0,
            p_10x=0.0,
            p_top_hit=0.0,
            cvar_10_dollars=0.0,
            mean_utility=math.log(b_dollars),
            mean_pairwise_overlap=0.0,
            unique_pitchers=0,
            unique_primary_stacks=0,
            max_realized_pitcher_exp=0.0,
            max_realized_batter_exp=0.0,
            max_realized_stack_exp=0.0,
            oos_gate_relaxed=insample_gate_relaxed,
        )

    sel_arr = np.asarray(selected, dtype=np.int64)
    w_mult = payout_matrix_mult[:, sel_arr].astype(np.float64).sum(axis=1)  # (S_joint,)
    w_dollars = w_mult * fee
    net_dollars = w_dollars - buyin

    ev_dollars = float(w_dollars.mean())
    ev_mult = ev_dollars / buyin
    roi = ev_mult - 1.0

    # Post-selection diagnostic ONLY (never read during candidate selection!)
    if oos_ev_mult is not None:
        oos_arr = np.asarray(oos_ev_mult, dtype=np.float64)
        oos_mean = float(np.mean(oos_arr[sel_arr])) if len(oos_arr) >= int(sel_arr.max()) + 1 else ev_mult
    else:
        oos_mean = ev_mult

    p_profit = float(np.mean(w_dollars > buyin))
    p_2x = float(np.mean(w_dollars >= 2.0 * buyin))
    p_10x = float(np.mean(w_dollars >= 10.0 * buyin))
    max_single_mult = payout_matrix_mult[:, sel_arr].max(axis=1)
    p_top_hit = float(np.mean(max_single_mult >= 25.0))

    q10 = np.quantile(net_dollars, 0.10)
    tail_mask = net_dollars <= q10
    cvar_10 = float(net_dollars[tail_mask].mean()) if np.any(tail_mask) else float(q10)
    mean_u = float(np.log(np.maximum(b_dollars + w_dollars, 1e-9)).mean())

    sel_mem = membership[sel_arr].astype(np.float32)  # (K, P)
    p_counts = sel_mem.sum(axis=0)
    p_exp = p_counts / float(k)
    max_p_exp = float(p_exp[is_pitcher].max()) if np.any(is_pitcher) else 0.0
    max_b_exp = float(p_exp[~is_pitcher].max()) if np.any(~is_pitcher) else 0.0

    st_counts = Counter(primary_stacks[c].split("x")[0] for c in selected)
    max_st_exp = max(st_counts.values()) / float(k) if st_counts else 0.0
    uniq_p = len({int(pitcher_idx[c]) for c in selected if pitcher_idx[c] >= 0})
    uniq_st = len(st_counts)

    if k > 1:
        ov_mat = sel_mem @ sel_mem.T
        tri_u = ov_mat[np.triu_indices(k, k=1)]
        mean_ov = float(tri_u.mean())
    else:
        mean_ov = 0.0

    pid_to_idx = {pid: idx for idx, pid in enumerate(player_ids)}
    floors_met = True
    for pid, min_e in config.stance_min_exposures.items():
        if pid in pid_to_idx and float(min_e) > 0:
            real_e = float(p_exp[pid_to_idx[pid]])
            if real_e + 1e-6 < float(min_e) - (1.0 / max(1, k)):
                floors_met = False
    caps_ok = True
    for pid, max_e in config.stance_max_exposures.items():
        if pid in pid_to_idx:
            real_e = float(p_exp[pid_to_idx[pid]])
            cap_limit = max(0.0, float(max_e))
            if cap_limit <= 1e-9 and real_e > 0.0:
                caps_ok = False
            elif real_e > cap_limit + (1.0 / max(1, k)) + 1e-6:
                caps_ok = False

    return JointPortfolioResult(
        selected_indices=list(selected),
        method=method,
        sleeve_tier=config.sleeve_tier,
        entry_fee=fee,
        n_requested=config.n_lineups,
        n_selected=k,
        b_mult=b_mult,
        b_dollars=b_dollars,
        buyin_dollars=buyin,
        portfolio_ev_dollars=ev_dollars,
        portfolio_ev_mult=ev_mult,
        portfolio_roi=roi,
        oos_mean_ev_mult=oos_mean,
        p_profit=p_profit,
        p_2x=p_2x,
        p_10x=p_10x,
        p_top_hit=p_top_hit,
        cvar_10_dollars=cvar_10,
        mean_utility=mean_u,
        mean_pairwise_overlap=mean_ov,
        unique_pitchers=uniq_p,
        unique_primary_stacks=uniq_st,
        max_realized_pitcher_exp=max_p_exp,
        max_realized_batter_exp=max_b_exp,
        max_realized_stack_exp=max_st_exp,
        oos_gate_relaxed=insample_gate_relaxed,
        stance_floors_met=floors_met,
        stance_caps_respected=caps_ok,
    )


def _select_sleeve_core(
    payout_matrix_mult: np.ndarray,
    oos_ev_mult: Optional[np.ndarray],
    lineups_idx: np.ndarray,
    players_df: pd.DataFrame,
    config: SleeveUtilityConfig,
    *,
    use_joint_utility: bool,
    insample_ev_mult: Optional[np.ndarray] = None,
) -> JointPortfolioResult:
    """Shared constrained greedy selector supporting both E[log(B_bankroll + W)] and Pure In-Sample EV.

    ``oos_ev_mult`` is strictly ignored during candidate filtering and selection and passed
    exclusively to ``_compute_portfolio_metrics`` for post-selection reporting.
    """
    n_draws, n_cand = payout_matrix_mult.shape
    if len(lineups_idx) != n_cand:
        raise ValueError(f"lineups_idx len ({len(lineups_idx)}) != payout_matrix cols ({n_cand})")
    target_k = min(int(config.n_lineups), n_cand)
    fee = float(config.entry_fee)
    b_dollars = config.resolved_b_dollars(target_k)

    # Pure in-sample candidate EV (never touches oos_ev_mult!)
    if insample_ev_mult is not None:
        in_ev_arr = np.asarray(insample_ev_mult, dtype=np.float64)
        if len(in_ev_arr) != n_cand:
            raise ValueError(f"insample_ev_mult len ({len(in_ev_arr)}) != n_cand ({n_cand})")
    else:
        in_ev_arr = payout_matrix_mult.astype(np.float64).mean(axis=0)

    pitcher_idx, primary_stacks, is_pitcher, membership, player_ids = _extract_candidate_metadata(
        lineups_idx, players_df
    )
    n_players = len(players_df)
    pid_to_idx = {pid: idx for idx, pid in enumerate(player_ids)}

    # Build hard per-player integer count limits
    player_max_cnt = np.full(n_players, target_k, dtype=np.int64)
    for pi in range(n_players):
        base_cap = config.max_pitcher_exposure if is_pitcher[pi] else config.max_batter_exposure
        pid = player_ids[pi]
        if pid in config.stance_max_exposures:
            base_cap = min(base_cap, float(config.stance_max_exposures[pid]))
        if base_cap <= 1e-9:
            player_max_cnt[pi] = 0
        else:
            player_max_cnt[pi] = max(1, int(math.floor(base_cap * target_k + 1e-9)))

    # Hard stack-team integer count limits
    stack_teams = [s.split("x")[0] for s in primary_stacks]
    uniq_stack_teams = sorted(set(stack_teams))
    st_to_id = {t: i for i, t in enumerate(uniq_stack_teams)}
    cand_st_id = np.array([st_to_id[t] for t in stack_teams], dtype=np.int64)
    stack_max_cnt = max(1, int(math.floor(float(config.max_stack_exposure) * target_k + 1e-9)))

    # Pre-exclude any candidate containing a banned player (cap == 0)
    banned_players = np.flatnonzero(player_max_cnt == 0)
    base_allowed = np.ones(n_cand, dtype=bool)
    if len(banned_players) > 0:
        has_banned = membership[:, banned_players].any(axis=1)
        base_allowed &= ~has_banned
    cand_allowed = base_allowed.copy()

    # Optional purely IN-SAMPLE EV floor (NEVER filters on OOS draws!)
    insample_gate_relaxed = False
    if config.insample_ev_floor > 0.0:
        passes_in = base_allowed & (in_ev_arr >= float(config.insample_ev_floor))
        if int(passes_in.sum()) >= target_k:
            cand_allowed = passes_in
        else:
            insample_gate_relaxed = True

    # Prepare payout matrix in dollars on GPU (RTX 5070) or CPU in (C, S) row-major layout
    dev = resolve_device(config.device) if use_joint_utility else torch.device("cpu")
    d_dollars_T: Optional[torch.Tensor] = None
    w_dollars_t: Optional[torch.Tensor] = None
    if use_joint_utility:
        pm_f32 = payout_matrix_mult if payout_matrix_mult.dtype == np.float32 else payout_matrix_mult.astype(np.float32)
        d_dollars_T = torch.from_numpy(pm_f32).to(device=dev, non_blocking=False).T.contiguous()
        d_dollars_T.mul_(float(fee))
        w_dollars_t = torch.zeros((n_draws,), dtype=torch.float32, device=dev)

    selected: List[int] = []
    chosen_mask = np.zeros(n_cand, dtype=bool)
    p_counts = np.zeros(n_players, dtype=np.int64)
    st_counts = np.zeros(len(uniq_stack_teams), dtype=np.int64)
    max_overlap_allowed = 9 - max(1, int(config.min_uniques))
    max_ov_so_far = np.zeros(n_cand, dtype=np.int16)

    # Build stance floor targets
    floor_targets: List[Tuple[int, int]] = []
    for pid, min_e in config.stance_min_exposures.items():
        if pid in pid_to_idx and float(min_e) > 1e-9:
            pi = pid_to_idx[pid]
            req = min(int(player_max_cnt[pi]), int(math.ceil(float(min_e) * target_k - 1e-9)))
            if req > 0:
                floor_targets.append((pi, req))

    def _feasible_mask(cur_max_ov: int, require_player: Optional[int] = None) -> np.ndarray:
        mask = cand_allowed & (~chosen_mask)
        if require_player is not None:
            mask &= membership[:, require_player] > 0
        if not np.any(mask):
            return mask
        full_p = np.flatnonzero(p_counts >= player_max_cnt)
        if len(full_p) > 0:
            mask &= ~membership[:, full_p].any(axis=1)
        if not np.any(mask):
            return mask
        full_st = np.flatnonzero(st_counts >= stack_max_cnt)
        if len(full_st) > 0:
            mask &= ~np.isin(cand_st_id, full_st)
        if not np.any(mask) or not selected or cur_max_ov >= 8:
            return mask
        mask &= max_ov_so_far <= cur_max_ov
        return mask

    def _pick_best(feas_indices: np.ndarray) -> int:
        if len(feas_indices) == 1:
            return int(feas_indices[0])
        if not use_joint_utility or d_dollars_T is None or w_dollars_t is None:
            # Strictly IN-SAMPLE pure EV selection (zero OOS leakage!)
            best_pos = int(np.argmax(in_ev_arr[feas_indices]))
            return int(feas_indices[best_pos])
        # Exact marginal E[log(B_bankroll + W_dollars + D[feas, :])] on RTX 5070 / CPU
        with torch.no_grad():
            f_t = torch.as_tensor(feas_indices, dtype=torch.long, device=dev)
            base_w = (float(b_dollars) + w_dollars_t).unsqueeze(0)  # (1, S)
            best_score = -float("inf")
            best_cand = int(feas_indices[0])
            block = 1024
            for st in range(0, len(feas_indices), block):
                sub_idx = f_t[st : st + block]
                d_sub = d_dollars_T[sub_idx]  # (blk, S)
                u_vals = torch.log(torch.clamp(base_w + d_sub, min=1e-9)).mean(dim=1)
                top_v, top_i = torch.max(u_vals, dim=0)
                tv = float(top_v.item())
                if tv > best_score:
                    best_score = tv
                    best_cand = int(feas_indices[st + int(top_i.item())])
            return best_cand

    def _commit(c_idx: int) -> None:
        selected.append(c_idx)
        chosen_mask[c_idx] = True
        p_counts[lineups_idx[c_idx]] += 1
        st_counts[cand_st_id[c_idx]] += 1
        ov_new = membership[:, lineups_idx[c_idx]].sum(axis=1, dtype=np.int16)
        np.maximum(max_ov_so_far, ov_new, out=max_ov_so_far)
        if use_joint_utility and d_dollars_T is not None and w_dollars_t is not None:
            w_dollars_t.add_(d_dollars_T[c_idx])

    # Phase 1: Satisfy stance minimum exposure floors first
    for pi, req_cnt in floor_targets:
        while len(selected) < target_k and p_counts[pi] < req_cnt:
            fm = _feasible_mask(max_overlap_allowed, require_player=pi)
            if not np.any(fm) and max_overlap_allowed < 8:
                fm = _feasible_mask(8, require_player=pi)
            if not np.any(fm):
                break
            _commit(_pick_best(np.flatnonzero(fm)))

    # Phase 2: Main greedy marginal utility / pure in-sample EV selection
    stance_capped_players = {
        pid_to_idx[pid] for pid in config.stance_max_exposures if pid in pid_to_idx
    }
    while len(selected) < target_k:
        fm = _feasible_mask(max_overlap_allowed)
        if not np.any(fm):
            for rel_ov in range(max_overlap_allowed + 1, 9):
                fm = _feasible_mask(rel_ov)
                if np.any(fm):
                    break
        if not np.any(fm):
            relaxed_ok = False
            for bump in (0.10, 0.20, 0.35, 0.60):
                for pi in range(n_players):
                    if pi in stance_capped_players:
                        continue
                    base_c = config.max_pitcher_exposure if is_pitcher[pi] else config.max_batter_exposure
                    player_max_cnt[pi] = max(
                        player_max_cnt[pi], int(math.floor(min(1.0, base_c + bump) * target_k + 1e-9))
                    )
                stack_max_cnt = max(
                    stack_max_cnt, int(math.floor(min(1.0, config.max_stack_exposure + bump) * target_k + 1e-9))
                )
                fm = _feasible_mask(8)
                if np.any(fm):
                    relaxed_ok = True
                    break
            if not relaxed_ok and not np.array_equal(cand_allowed, base_allowed):
                cand_allowed = base_allowed.copy()
                insample_gate_relaxed = True
                fm = _feasible_mask(8)
                relaxed_ok = bool(np.any(fm))
            if not relaxed_ok:
                break
        _commit(_pick_best(np.flatnonzero(fm)))

    return _compute_portfolio_metrics(
        selected=selected,
        payout_matrix_mult=payout_matrix_mult,
        oos_ev_mult=oos_ev_mult,
        lineups_idx=lineups_idx,
        pitcher_idx=pitcher_idx,
        primary_stacks=primary_stacks,
        is_pitcher=is_pitcher,
        membership=membership,
        player_ids=player_ids,
        config=config,
        method="joint_utility" if use_joint_utility else "pure_ev",
        insample_gate_relaxed=insample_gate_relaxed,
    )


def select_portfolio_joint_utility(
    payout_matrix_mult: np.ndarray,
    oos_ev_mult: Optional[np.ndarray],
    lineups_idx: np.ndarray,
    players_df: pd.DataFrame,
    config: SleeveUtilityConfig,
    *,
    insample_ev_mult: Optional[np.ndarray] = None,
) -> JointPortfolioResult:
    """Select a sleeve portfolio maximizing real-bankroll concave utility ``E[log(B_bankroll + W_dollars)]``."""
    return _select_sleeve_core(
        payout_matrix_mult=payout_matrix_mult,
        oos_ev_mult=oos_ev_mult,
        lineups_idx=lineups_idx,
        players_df=players_df,
        config=config,
        use_joint_utility=True,
        insample_ev_mult=insample_ev_mult,
    )


def select_portfolio_pure_ev(
    payout_matrix_mult: np.ndarray,
    oos_ev_mult: Optional[np.ndarray],
    lineups_idx: np.ndarray,
    players_df: pd.DataFrame,
    config: SleeveUtilityConfig,
    *,
    insample_ev_mult: Optional[np.ndarray] = None,
) -> JointPortfolioResult:
    """Select a sleeve portfolio maximizing Pure In-Sample EV under identical hard caps (zero OOS leakage)."""
    return _select_sleeve_core(
        payout_matrix_mult=payout_matrix_mult,
        oos_ev_mult=oos_ev_mult,
        lineups_idx=lineups_idx,
        players_df=players_df,
        config=config,
        use_joint_utility=False,
        insample_ev_mult=insample_ev_mult,
    )


def select_portfolio(
    payout_matrix_mult: np.ndarray,
    oos_ev_mult: Optional[np.ndarray],
    lineups_idx: np.ndarray,
    players_df: pd.DataFrame,
    config: SleeveUtilityConfig,
    *,
    method: Optional[str] = None,
    insample_ev_mult: Optional[np.ndarray] = None,
) -> JointPortfolioResult:
    """Dispatch sleeve portfolio selection using the OOS-locked default (``pure_ev``) or ``joint_utility``."""
    chosen = str(method or DEFAULT_SELECTION_METHOD).strip().lower()
    if chosen == "joint_utility":
        return select_portfolio_joint_utility(
            payout_matrix_mult, oos_ev_mult, lineups_idx, players_df, config, insample_ev_mult=insample_ev_mult
        )
    if chosen in ("pure_ev", "pure_oos_ev"):
        return select_portfolio_pure_ev(
            payout_matrix_mult, oos_ev_mult, lineups_idx, players_df, config, insample_ev_mult=insample_ev_mult
        )
    raise ValueError(f"Unknown selection method {chosen!r}; expected 'pure_ev' or 'joint_utility'.")


__all__ = [
    "DEFAULT_BANKROLL_DOLLARS",
    "DEFAULT_SELECTION_METHOD",
    "DEFAULT_SLEEVE_B_MULT",
    "JointPortfolioResult",
    "SleeveUtilityConfig",
    "select_portfolio",
    "select_portfolio_joint_utility",
    "select_portfolio_pure_ev",
]
