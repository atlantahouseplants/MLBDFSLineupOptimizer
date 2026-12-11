"""Interactive <2s Re-Balancer, Stress Tester, Validated Export, and Surgical Late-Swapper."""
from __future__ import annotations

import csv
import sys
import tempfile
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import REPO_ROOT, UIConfig
from .data_loader import (
    TOP_HIT_PAYOUT_MULT,
    PoolSimAlignmentError,
    SlateBundle,
    _SLOT_COLS,
    _safe_float,
    _safe_int,
    _safe_str,
    _strip_pid,
)

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mlb_swap_scratches import swap_scratches_on_card
from portfolio_qc_mlb import validate_portfolio_csv
from slate_optimizer.ingestion.mlb_lineups_api import (
    apply_three_state_starter_gate,
    fetch_mlb_slate_lineup_states,
)
from slate_optimizer.optimizer.export import (
    FANDUEL_UPLOAD_COLUMNS,
    _lineup_to_row,
    deal_sleeve_lineups_stride,
    extract_template_player_pool,
    sync_grading_manifest_atomic,
    write_fanduel_template_positional,
)
from slate_optimizer.optimizer.slate_profiles import classify_slate_size, count_slate_games
from slate_optimizer.optimizer.solver import LineupResult
from slate_optimizer.simulation.joint_selector import (
    DEFAULT_SLEEVE_B_MULT,
    SleeveUtilityConfig,
    select_portfolio_joint_utility,
)


def _assert_aligned(bundle: SlateBundle, sleeve: str) -> None:
    if not bundle.alignment_ok:
        raise PoolSimAlignmentError(bundle.alignment_error or "Pool-to-sim alignment check failed.")
    if sleeve not in bundle.payout_matrices or bundle.cand_player_idx is None or bundle.pool_df.empty:
        raise PoolSimAlignmentError(
            f"Retained GPU payout matrix for sleeve '{sleeve}' not loaded for {bundle.slate_date}. "
            f"Re-run scripts/run_mlb_slate.py to persist pool_{bundle.slate_date}.csv and sim_matrices_{bundle.slate_date}.npz."
        )


def _build_draft_grading_df(
    bundle: SlateBundle,
    base_grading_df: pd.DataFrame,
    sleeve: str,
    selected_indices: Sequence[int],
) -> pd.DataFrame:
    """Replace entries belonging to `sleeve` in a copy of `base_grading_df` (strictly in-memory)."""
    gdf = base_grading_df.copy()
    mask = gdf["sleeve"].astype(str) == sleeve
    sleeve_rows = gdf[mask].copy()
    if sleeve_rows.empty:
        return gdf

    # Fast stride dealing using pre-ordered latest-start UTIL slots already persisted in pool_df
    oos_col = f"oos_ev_{sleeve}" if f"oos_ev_{sleeve}" in bundle.pool_df.columns else "oos_ev_quarter_150"
    sel_pool_rows: List[Dict] = [bundle.pool_df.iloc[int(ci)].to_dict() for ci in selected_indices]
    sel_oos: List[float] = [_safe_float(r.get(oos_col), 1.0) for r in sel_pool_rows]

    # Sort selected indices by (pitcher_id, primary_stack, -oos_ev) for stride dealing across sibling contests
    order = sorted(
        range(len(sel_pool_rows)),
        key=lambda i: (
            _safe_str(sel_pool_rows[i].get("pitcher_id")),
            _safe_str(sel_pool_rows[i].get("primary_stack")),
            -sel_oos[i],
            i,
        ),
    )
    contest_counts = sleeve_rows["contest_id"].astype(str).value_counts().to_dict()
    cids = list(contest_counts.keys())
    dealt: Dict[str, List[int]] = {cid: [] for cid in cids}
    active_cids = [cid for cid in cids if contest_counts[cid] > 0]
    cur_pos = 0
    while active_cids and cur_pos < len(order):
        for cid in list(active_cids):
            if cur_pos >= len(order):
                break
            dealt[cid].append(order[cur_pos])
            cur_pos += 1
            if len(dealt[cid]) >= contest_counts[cid]:
                active_cids.remove(cid)
    # Cross-contest repeat cycling if fewer selected uniques than entries
    for c_pos, cid in enumerate(cids):
        need = contest_counts[cid]
        if len(dealt[cid]) < need and order:
            used = set(dealt[cid])
            offset = (c_pos * max(1, len(order) // max(1, len(cids)))) % len(order)
            for idx_u in order[offset:] + order[:offset]:
                if len(dealt[cid]) >= need:
                    break
                if idx_u not in used:
                    dealt[cid].append(idx_u)
                    used.add(idx_u)

    # Preserve id:Name token formatting if present in original template or players_df
    id_to_token: Dict[str, str] = {}
    if bundle.template_path and bundle.template_path.exists():
        _, id_to_token = extract_template_player_pool(bundle.template_path)
    if not id_to_token and not bundle.players_df.empty:
        for pid, nm in zip(bundle.players_df["fd_player_id"].astype(str), bundle.players_df["full_name"].astype(str)):
            if pid and nm:
                id_to_token[pid.strip()] = f"{pid.strip()}:{nm.strip()}"

    cursors: Dict[str, int] = {cid: 0 for cid in contest_counts}
    for row_idx in sleeve_rows.index:
        cid = str(gdf.at[row_idx, "contest_id"])
        picks = dealt.get(cid, [])
        pos = cursors.get(cid, 0)
        if pos >= len(picks):
            continue
        li = picks[pos]
        cursors[cid] = pos + 1
        p_row = sel_pool_rows[li]
        slots = [id_to_token.get(_strip_pid(p_row.get(c, "")), _safe_str(p_row.get(c, ""))) for c in _SLOT_COLS]
        for s_col, val in zip(_SLOT_COLS, slots):
            gdf.at[row_idx, s_col] = val
        gdf.at[row_idx, "salary"] = _safe_int(p_row.get("salary"), 0)
        gdf.at[row_idx, "proj_mean"] = round(_safe_float(p_row.get("proj_mean"), 0.0), 2)
        gdf.at[row_idx, "oos_ev"] = round(sel_oos[li], 4)
        gdf.at[row_idx, "pitcher_id"] = _strip_pid(slots[0])
        gdf.at[row_idx, "pitcher_name"] = _safe_str(p_row.get("pitcher_name"))
        gdf.at[row_idx, "primary_stack"] = _safe_str(p_row.get("primary_stack"))

    return gdf


def _exposure_map_from_grading(gdf: pd.DataFrame, sleeve: str) -> Dict[str, float]:
    sub = gdf[gdf["sleeve"].astype(str) == sleeve]
    n = len(sub)
    if n == 0:
        return {}
    cnt: Counter[str] = Counter()
    for _, row in sub.iterrows():
        for c in _SLOT_COLS:
            pid = _strip_pid(row.get(c, ""))
            if pid:
                cnt[pid] += 1
    return {pid: (v / n) * 100.0 for pid, v in cnt.items()}


def run_interactive_rebalance(
    bundle: SlateBundle,
    base_grading_df: pd.DataFrame,
    *,
    sleeve: str,
    b_mult: Optional[float] = None,
    max_pitcher_exposure: float = 0.35,
    max_batter_exposure: float = 0.40,
    max_stack_exposure: float = 0.30,
    min_uniques: int = 2,
    oos_ev_floor: float = 0.85,
    stance_min_pct: Optional[Dict[str, float]] = None,
    stance_max_pct: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Run <2s Joint Concave-Utility re-balance over retained float32 payout matrix."""
    _assert_aligned(bundle, sleeve)
    t0 = time.perf_counter()

    sleeve_df = base_grading_df[base_grading_df["sleeve"].astype(str) == sleeve]
    if sleeve_df.empty:
        raise ValueError(f"Sleeve '{sleeve}' has 0 entries in grading portfolio.")

    # Cap unique lineups consistently with SlateSizeProfile.max_mme_uniques
    n_games = count_slate_games(bundle.players_df) if not bundle.players_df.empty else 0
    if n_games <= 0:
        n_games = int(bundle.summary.get("n_games", 0) or 0)
    profile = classify_slate_size(max(2, n_games))
    n_cand = len(bundle.pool_df)
    total_sleeve_entries = len(sleeve_df)
    if sleeve in ("nickel_150", "quarter_150"):
        n_lineups = min(total_sleeve_entries, profile.max_mme_uniques, n_cand)
    else:
        n_lineups = min(total_sleeve_entries, n_cand)
    if "contest_id" in sleeve_df.columns and not sleeve_df["contest_id"].isna().all():
        max_single_contest = int(sleeve_df["contest_id"].astype(str).value_counts().max())
        if max_single_contest > n_lineups and total_sleeve_entries <= max_single_contest:
            n_lineups = min(n_cand, min(total_sleeve_entries, profile.max_mme_uniques))
        else:
            n_lineups = min(n_cand, max(n_lineups, min(max_single_contest, profile.max_mme_uniques)))
    n_lineups = max(1, int(n_lineups))

    avg_fee = float(pd.to_numeric(sleeve_df["entry_fee"], errors="coerce").fillna(0.25).mean())
    if avg_fee <= 0:
        avg_fee = 0.25

    # Seed disk stances_YYYY-MM-DD.csv min/max/ban defaults from players_df, then overlay explicit UI edits
    s_min: Dict[str, float] = {}
    s_max: Dict[str, float] = {}
    if not bundle.players_df.empty and "fd_player_id" in bundle.players_df.columns:
        for rec in bundle.players_df.to_dict("records"):
            pid_d = _safe_str(rec.get("fd_player_id"))
            if not pid_d:
                continue
            d_min = _safe_float(rec.get("stance_min_exposure"), 0.0)
            d_max = _safe_float(rec.get("stance_max_exposure"), 1.0)
            d_ban = bool(rec.get("stance_banned", False)) if pd.notna(rec.get("stance_banned", False)) else False
            if d_min > 0.0:
                s_min[pid_d] = max(0.0, min(1.0, d_min))
            if d_ban:
                s_max[pid_d] = 0.0
            elif d_max < 1.0 - 1e-9:
                s_max[pid_d] = max(0.0, min(1.0, d_max))

    for k, v in (stance_min_pct or {}).items():
        pid_k = str(k)
        frac = max(0.0, min(1.0, float(v) / 100.0))
        if frac > 0.0:
            s_min[pid_k] = frac
        else:
            s_min.pop(pid_k, None)
    for k, v in (stance_max_pct or {}).items():
        pid_k = str(k)
        frac = max(0.0, min(1.0, float(v) / 100.0))
        if frac < 1.0 - 1e-9:
            s_max[pid_k] = frac
        else:
            s_max.pop(pid_k, None)

    pm = bundle.payout_matrices[sleeve]
    oos_col = f"oos_ev_{sleeve}" if f"oos_ev_{sleeve}" in bundle.pool_df.columns else "oos_ev_quarter_150"
    oos_vec = pd.to_numeric(bundle.pool_df[oos_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)

    # Before metrics on current sleeve entries (unified >= TOP_HIT_PAYOUT_MULT definition)
    key_to_ci = dict(zip(bundle.pool_df["lineup_key"].astype(str), bundle.pool_df["cand_idx"].astype(int)))
    before_cis: List[int] = []
    for _, r in sleeve_df.iterrows():
        lk = "|".join(sorted(_strip_pid(r.get(c, "")) for c in _SLOT_COLS))
        if lk in key_to_ci:
            before_cis.append(key_to_ci[lk])

    buyin = max(1, len(before_cis) if before_cis else total_sleeve_entries) * avg_fee
    if before_cis:
        w_before = pm[:, before_cis].astype(np.float64).sum(axis=1) * avg_fee
        net_b = w_before - buyin
        q10_b = float(np.quantile(net_b, 0.10))
        before_metrics = {
            "ensemble_ev": round(float(w_before.mean() / max(1e-9, buyin)), 4),
            "oos_ev": round(float(np.mean(oos_vec[before_cis])), 4),
            "profit_pct": round(float(np.mean(w_before > buyin)) * 100.0, 2),
            "top1_pct": round(float(np.mean(pm[:, before_cis].max(axis=1) >= TOP_HIT_PAYOUT_MULT)) * 100.0, 2),
            "cvar10_dollars": round(float(net_b[net_b <= q10_b].mean()) if np.any(net_b <= q10_b) else q10_b, 2),
            "n_selected": len(before_cis),
        }
    else:
        before_metrics = {
            "ensemble_ev": 0.0,
            "oos_ev": 0.0,
            "profit_pct": 0.0,
            "top1_pct": 0.0,
            "cvar10_dollars": 0.0,
            "n_selected": n_lineups,
        }

    cfg = SleeveUtilityConfig(
        sleeve_tier=sleeve,
        entry_fee=avg_fee,
        n_lineups=n_lineups,
        b_mult=b_mult if b_mult is not None else DEFAULT_SLEEVE_B_MULT.get(sleeve, 2.0),
        max_pitcher_exposure=max(0.05, min(1.0, float(max_pitcher_exposure))),
        max_batter_exposure=max(0.05, min(1.0, float(max_batter_exposure))),
        max_stack_exposure=max(0.05, min(1.0, float(max_stack_exposure))),
        min_uniques=max(1, min(6, int(min_uniques))),
        oos_ev_floor=max(0.0, float(oos_ev_floor)),
        stance_min_exposures=s_min,
        stance_max_exposures=s_max,
        device="auto",
    )

    res = select_portfolio_joint_utility(
        payout_matrix_mult=pm,
        oos_ev_mult=oos_vec,
        lineups_idx=bundle.cand_player_idx,
        players_df=bundle.eligible_players_df,
        config=cfg,
    )

    draft_gdf = _build_draft_grading_df(bundle, base_grading_df, sleeve, res.selected_indices)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Top exposure movers
    before_exp = _exposure_map_from_grading(base_grading_df, sleeve)
    after_exp = _exposure_map_from_grading(draft_gdf, sleeve)
    pmap = (
        bundle.players_df.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")
        if not bundle.players_df.empty
        else {}
    )
    movers: List[Dict[str, object]] = []
    for pid in set(before_exp.keys()) | set(after_exp.keys()):
        b_v = before_exp.get(pid, 0.0)
        a_v = after_exp.get(pid, 0.0)
        delta = a_v - b_v
        if abs(delta) >= 1.0:
            rec = pmap.get(pid, {})
            movers.append(
                {
                    "fd_player_id": pid,
                    "full_name": _safe_str(rec.get("full_name"), pid),
                    "team_code": _safe_str(rec.get("team_code")),
                    "player_type": _safe_str(rec.get("player_type"), "batter"),
                    "before_pct": round(b_v, 1),
                    "after_pct": round(a_v, 1),
                    "delta_pct": round(delta, 1),
                }
            )
    movers.sort(key=lambda m: -abs(float(m["delta_pct"])))

    after_metrics = {
        "ensemble_ev": round(float(res.portfolio_ev_mult), 4),
        "oos_ev": round(float(res.oos_mean_ev_mult), 4),
        "profit_pct": round(float(res.p_profit) * 100.0, 2),
        "top1_pct": round(float(res.p_top_hit) * 100.0, 2),
        "cvar10_dollars": round(float(res.cvar_10_dollars), 2),
        "n_selected": int(res.n_selected),
        "unique_pitchers": int(res.unique_pitchers),
        "unique_primary_stacks": int(res.unique_primary_stacks),
        "max_pitcher_exp": round(float(res.max_realized_pitcher_exp) * 100.0, 1),
        "max_batter_exp": round(float(res.max_realized_batter_exp) * 100.0, 1),
        "max_stack_exp": round(float(res.max_realized_stack_exp) * 100.0, 1),
        "oos_gate_relaxed": bool(res.oos_gate_relaxed),
        "stance_floors_met": bool(res.stance_floors_met),
        "stance_caps_respected": bool(res.stance_caps_respected),
    }

    diff = {
        "ensemble_ev": round(after_metrics["ensemble_ev"] - before_metrics["ensemble_ev"], 4),
        "oos_ev": round(after_metrics["oos_ev"] - before_metrics["oos_ev"], 4),
        "profit_pct": round(after_metrics["profit_pct"] - before_metrics["profit_pct"], 2),
        "top1_pct": round(after_metrics["top1_pct"] - before_metrics["top1_pct"], 2),
        "cvar10_dollars": round(after_metrics["cvar10_dollars"] - before_metrics["cvar10_dollars"], 2),
    }

    payload: Dict[str, object] = {
        "sleeve": sleeve,
        "elapsed_ms": round(elapsed_ms, 1),
        "params": {
            "b_mult": cfg.resolved_b_mult(),
            "max_pitcher_exposure": cfg.max_pitcher_exposure,
            "max_batter_exposure": cfg.max_batter_exposure,
            "max_stack_exposure": cfg.max_stack_exposure,
            "min_uniques": cfg.min_uniques,
            "oos_ev_floor": cfg.oos_ev_floor,
            "n_bans": sum(1 for v in s_max.values() if v <= 1e-9),
            "n_caps": len(s_max),
            "n_floors": len(s_min),
        },
        "before": before_metrics,
        "after": after_metrics,
        "diff": diff,
        "top_movers": movers[:20],
    }
    return payload, draft_gdf


def run_stress_test(
    bundle: SlateBundle,
    active_grading_df: pd.DataFrame,
    *,
    sleeve: str,
    shock_player_id: Optional[str] = None,
) -> Dict[str, object]:
    """Evaluate active sleeve portfolio across 5 MLB stress regimes in <100ms."""
    _assert_aligned(bundle, sleeve)
    t0 = time.perf_counter()

    sleeve_df = active_grading_df[active_grading_df["sleeve"].astype(str) == sleeve]
    if sleeve_df.empty:
        raise ValueError(f"Sleeve '{sleeve}' has 0 entries.")

    n_entries = len(sleeve_df)
    avg_fee = float(pd.to_numeric(sleeve_df["entry_fee"], errors="coerce").fillna(0.25).mean())
    buyin = max(1e-9, n_entries * avg_fee)

    key_to_ci = dict(zip(bundle.pool_df["lineup_key"].astype(str), bundle.pool_df["cand_idx"].astype(int)))
    sel_cis: List[int] = []
    lu_pids: List[set[str]] = []
    lu_pitchers: List[str] = []
    lu_stacks: List[str] = []
    for _, r in sleeve_df.iterrows():
        pids = [_strip_pid(r.get(c, "")) for c in _SLOT_COLS]
        lk = "|".join(sorted(pids))
        if lk in key_to_ci:
            sel_cis.append(key_to_ci[lk])
            lu_pids.append(set(pids))
            lu_pitchers.append(pids[0])
            lu_stacks.append(_safe_str(r.get("primary_stack")).split("x")[0])

    if not sel_cis:
        raise PoolSimAlignmentError(f"Active sleeve '{sleeve}' lineups do not match retained sim matrix.")

    pm = bundle.payout_matrices[sleeve][:, sel_cis].astype(np.float64)  # (S, K)
    n_draws = pm.shape[0]
    w_base = pm.sum(axis=1) * avg_fee

    # Identify top-2 chalk pitchers and top primary stack in portfolio
    top_p_ids = [p for p, _ in Counter(lu_pitchers).most_common(2)]
    top_stack_tm = Counter(s for s in lu_stacks if s).most_common(1)[0][0] if any(lu_stacks) else ""

    pmap = bundle.players_df.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")
    top_p_names = [_safe_str(pmap.get(p, {}).get("full_name"), p) for p in top_p_ids]

    def _summarize(label: str, desc: str, w_vec: np.ndarray, mat_sub: np.ndarray) -> Dict[str, object]:
        net = w_vec - buyin
        q10 = float(np.quantile(net, 0.10))
        cvar10 = float(net[net <= q10].mean()) if np.any(net <= q10) else q10
        ev_mult = float(w_vec.mean() / buyin)
        return {
            "scenario": label,
            "description": desc,
            "ev_mult": round(ev_mult, 4),
            "roi_pct": round((ev_mult - 1.0) * 100.0, 2),
            "profit_pct": round(float(np.mean(w_vec > buyin)) * 100.0, 2),
            "top1_pct": round(float(np.mean(mat_sub.max(axis=1) >= TOP_HIT_PAYOUT_MULT)) * 100.0, 2),
            "cvar10_dollars": round(cvar10, 2),
        }

    scenarios: List[Dict[str, object]] = [_summarize("Base 4-Regime", "Unshocked RTX 5070 4-regime ensemble", w_base, pm)]

    # Stress 1: Top-2 portfolio pitchers bust (0x payout on any lineup containing them)
    keep_no_chalk_p = np.array([1.0 if (p not in top_p_ids) else 0.0 for p in lu_pitchers], dtype=np.float64)
    pm_p_bust = pm * keep_no_chalk_p[None, :]
    scenarios.append(
        _summarize(
            "Top Pitchers Bust",
            f"Zero out top-2 portfolio SPs ({', '.join(top_p_names)})",
            pm_p_bust.sum(axis=1) * avg_fee,
            pm_p_bust,
        )
    )

    # Stress 2: Top primary stack busts
    keep_no_stack = np.array([1.0 if (st != top_stack_tm) else 0.0 for st in lu_stacks], dtype=np.float64)
    pm_st_bust = pm * keep_no_stack[None, :]
    scenarios.append(
        _summarize(
            "Top Stack Bust",
            f"Zero out top portfolio stack ({top_stack_tm or 'N/A'})",
            pm_st_bust.sum(axis=1) * avg_fee,
            pm_st_bust,
        )
    )

    # Stress 3: Low-scoring / pitching-dominant tail draws (bottom 35% portfolio outcome draws)
    order = np.argsort(w_base)
    cut = max(10, int(0.35 * n_draws))
    low_idx = order[:cut]
    scenarios.append(
        _summarize(
            "Left-Tail Drawdown",
            "Worst 35% of correlated slate realizations",
            w_base[low_idx],
            pm[low_idx, :],
        )
    )

    # Stress 4: Right-tail high-variance explosion (top 25% draws)
    high_idx = order[int(0.75 * n_draws) :]
    scenarios.append(
        _summarize(
            "Right-Tail Upside",
            "Top 25% of correlated slate realizations",
            w_base[high_idx],
            pm[high_idx, :],
        )
    )

    # Optional custom player shock
    if shock_player_id:
        spid = str(shock_player_id).strip()
        sp_name = _safe_str(pmap.get(spid, {}).get("full_name"), spid)
        keep_custom = np.array([0.0 if (spid in s) else 1.0 for s in lu_pids], dtype=np.float64)
        pm_custom = pm * keep_custom[None, :]
        scenarios.append(
            _summarize(
                f"Shock: {sp_name}",
                f"Zero out all lineups containing {sp_name} ({int((1.0 - keep_custom).sum())} entries)",
                pm_custom.sum(axis=1) * avg_fee,
                pm_custom,
            )
        )

    return {
        "sleeve": sleeve,
        "buyin_dollars": round(buyin, 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "scenarios": scenarios,
    }


def export_validated_fanduel_csv(
    bundle: SlateBundle,
    active_grading_df: pd.DataFrame,
    cfg: UIConfig,
    *,
    tag: str = "ui_export",
) -> Dict[str, object]:
    """Write validated FanDuel CSV strictly into `exports/` with 0 QC violations required."""
    cfg.exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_tag = "".join(c for c in tag if c.isalnum() or c in ("_", "-")) or "ui_export"
    out_path = cfg.exports_dir / f"fanduel_mlb_{bundle.slate_date}_{safe_tag}_{stamp}.csv"

    # Safety wall: guarantee destination is strictly inside exports_dir (never output/)
    if cfg.exports_dir.resolve() not in out_path.resolve().parents:
        raise ValueError(f"Refusing to write outside exports/: {out_path}")

    if bundle.template_path and bundle.template_path.exists():
        contest_rows: Dict[str, List[List[str]]] = {}
        for _, r in active_grading_df.iterrows():
            cid = _safe_str(r.get("contest_id"))
            slots = [_safe_str(r.get(c, "")) for c in _SLOT_COLS]
            contest_rows.setdefault(cid, []).append(slots)
        filled, total = write_fanduel_template_positional(bundle.template_path, out_path, contest_rows)
        mode = "positional_template"
    else:
        # 13-column positional FanDuel entries upload CSV (preserves contest_id boundaries & duplicate OF headers)
        filled = 0
        total = len(active_grading_df)
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["entry_id", "contest_id", "contest_name", "entry_fee"] + list(FANDUEL_UPLOAD_COLUMNS))
            for idx, r in active_grading_df.iterrows():
                eid = _safe_str(r.get("entry_id"), str(900000001 + idx))
                if not eid.isdigit():
                    eid = str(900000001 + idx)
                cid = _safe_str(r.get("contest_id"), "SIM-CONTEST")
                cname = _safe_str(r.get("contest_name"), "MLB GPP")
                fee = _safe_str(r.get("entry_fee"), "0.25")
                writer.writerow([eid, cid, cname, fee] + [_safe_str(r.get(c, "")) for c in _SLOT_COLS])
                filled += 1
        mode = "positional_entries_csv"

    qc = validate_portfolio_csv(
        out_path,
        players_df=bundle.players_df if not bundle.players_df.empty else None,
        template_csv=bundle.template_path if (bundle.template_path and bundle.template_path.exists()) else None,
    )

    if not qc.passed:
        # Remove failed export artifact so exports/ never contains an invalid card
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {
            "exported": False,
            "qc_passed": False,
            "hard_violations": qc.hard_violations,
            "warnings": qc.warnings,
            "filled_entries": filled,
            "total_entries": total,
        }

    # Atomically sync canonical grading manifest (archiving .prev.csv backup) on validated export
    grading_path = cfg.output_dir / f"fd_portfolio_for_grading_{bundle.slate_date}.csv"
    synced_grading_path, prev_grading_path = sync_grading_manifest_atomic(grading_path, active_grading_df)

    return {
        "exported": True,
        "qc_passed": True,
        "export_path": str(out_path),
        "filename": out_path.name,
        "mode": mode,
        "filled_entries": filled,
        "total_entries": total,
        "hard_violations": [],
        "warnings": qc.warnings,
        "grading_synced": True,
        "grading_csv": str(synced_grading_path),
        "grading_backup_csv": str(prev_grading_path) if prev_grading_path is not None else None,
    }


def preview_or_apply_late_swap(
    bundle: SlateBundle,
    active_grading_df: pd.DataFrame,
    cfg: UIConfig,
    *,
    now_str: Optional[str] = None,
    scratch_player_ids: Optional[Sequence[str]] = None,
    reopt_ev_threshold: Optional[float] = None,
    apply_export: bool = False,
    fetch_live_lineups: bool = False,
) -> Dict[str, object]:
    """Run Phase 4 surgical late-swapper in preview mode (temp file) or apply to `exports/` + grading sync."""
    pdf = bundle.players_df.copy()
    if pdf.empty:
        raise ValueError(f"players_{bundle.slate_date}.csv is empty; cannot run late-swap.")

    live_lineups_refreshed = False
    live_lineups_error: Optional[str] = None
    if fetch_live_lineups:
        try:
            allowed_pks: Optional[List[int]] = None
            if "game_pk" in pdf.columns:
                pks = pd.to_numeric(pdf["game_pk"], errors="coerce").dropna()
                pks = pks[pks > 0]
                if not pks.empty:
                    allowed_pks = sorted({int(x) for x in pks.tolist()})
            states = fetch_mlb_slate_lineup_states(
                game_date=date.fromisoformat(bundle.slate_date),
                allowed_game_pks=allowed_pks,
            )
            if states:
                pdf, _ = apply_three_state_starter_gate(pdf, states)
                live_lineups_refreshed = True
        except Exception as exc:
            live_lineups_error = str(exc)

    # Optional UI-simulated scratch injection for pre-lock / live drill testing
    scratched_names: List[str] = []
    if scratch_player_ids:
        s_set = {str(p).strip() for p in scratch_player_ids if str(p).strip()}
        mask = pdf["fd_player_id"].astype(str).str.strip().isin(s_set)
        if mask.any():
            pdf.loc[mask, "injury_indicator"] = "OUT"
            scratched_names = pdf.loc[mask, "full_name"].astype(str).tolist()

    with tempfile.TemporaryDirectory(prefix="mlb_ui_swap_") as tmpdir:
        tmp = Path(tmpdir)
        src_card = tmp / f"frozen_source_{bundle.slate_date}.csv"

        if bundle.template_path and bundle.template_path.exists():
            contest_rows: Dict[str, List[List[str]]] = {}
            for _, r in active_grading_df.iterrows():
                cid = _safe_str(r.get("contest_id"))
                contest_rows.setdefault(cid, []).append([_safe_str(r.get(c, "")) for c in _SLOT_COLS])
            write_fanduel_template_positional(bundle.template_path, src_card, contest_rows)
        else:
            # Synthesize positional template header + entry rows from active_grading_df
            with open(src_card, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["entry_id", "contest_id", "contest_name", "entry_fee"] + list(FANDUEL_UPLOAD_COLUMNS))
                for idx, r in active_grading_df.iterrows():
                    eid = _safe_str(r.get("entry_id"), str(idx + 1))
                    if not eid.isdigit():
                        eid = str(100000 + idx)
                    writer.writerow(
                        [
                            eid,
                            _safe_str(r.get("contest_id"), "C1"),
                            _safe_str(r.get("contest_name"), "MLB GPP"),
                            _safe_str(r.get("entry_fee"), "0.25"),
                        ]
                        + [_safe_str(r.get(c, "")) for c in _SLOT_COLS]
                    )

        if apply_export:
            cfg.exports_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            dst_card = cfg.exports_dir / f"fanduel_mlb_{bundle.slate_date}_lateswap_{stamp}.csv"
        else:
            dst_card = tmp / f"preview_swapped_{bundle.slate_date}.csv"

        grading_path = cfg.output_dir / f"fd_portfolio_for_grading_{bundle.slate_date}.csv"
        summary = swap_scratches_on_card(
            source_csv=src_card,
            output_csv=dst_card,
            players_df=pdf,
            now_str=now_str,
            reopt_ev_threshold=reopt_ev_threshold,
            commit_grading=bool(apply_export),
            grading_csv=grading_path if apply_export else None,
            dry_run=not bool(apply_export),
        )

        if apply_export and not summary.qc_passed:
            try:
                dst_card.unlink(missing_ok=True)
            except OSError:
                pass

        return {
            "applied": bool(apply_export and summary.qc_passed),
            "export_path": str(dst_card) if (apply_export and summary.qc_passed) else None,
            "filename": dst_card.name if (apply_export and summary.qc_passed) else None,
            "now_str": summary.now_str,
            "scratched_injected": scratched_names,
            "live_lineups_refreshed": live_lineups_refreshed,
            "live_lineups_error": live_lineups_error,
            "entries_total": summary.entries_total,
            "entries_swapped": summary.entries_swapped,
            "entries_unchanged": summary.entries_unchanged,
            "slots_swapped": summary.slots_swapped,
            "pool_repairs": summary.pool_repairs,
            "reopt_upgrades": summary.reopt_upgrades,
            "locked_slots_preserved": summary.locked_slots_preserved,
            "unresolved_entries": summary.unresolved_entries[:10],
            "qc_passed": summary.qc_passed,
            "qc_violations": summary.qc_violations[:10],
            "grading_synced": summary.grading_synced,
            "grading_csv": summary.grading_csv,
            "grading_backup_csv": summary.grading_backup_csv,
        }
