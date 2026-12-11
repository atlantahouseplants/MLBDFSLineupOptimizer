"""Read-only slate data loader with strict dynamic pool-to-sim row/key alignment assertion."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import REPO_ROOT, UIConfig

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from slate_optimizer.ingestion.text_utils import normalize_mlb_team

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_SLOT_COLS = ("P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL")
# Unified top-hit threshold matching JointPortfolioResult.p_top_hit (>= 25x single-lineup payout)
TOP_HIT_PAYOUT_MULT: float = 25.0


def slate_files_fingerprint(slate_date: str, cfg: UIConfig) -> Tuple[Tuple[str, int], ...]:
    """Return mtime_ns fingerprint for a slate's output files to auto-invalidate cache."""
    out_dir = cfg.output_dir
    names = (
        f"slate_run_{slate_date}_summary.json",
        f"fd_portfolio_for_grading_{slate_date}.csv",
        f"players_{slate_date}.csv",
        f"pool_{slate_date}.csv",
        f"sim_matrices_{slate_date}.npz",
    )
    fp: List[Tuple[str, int]] = []
    for nm in names:
        p = out_dir / nm
        try:
            fp.append((nm, p.stat().st_mtime_ns if p.exists() else -1))
        except OSError:
            fp.append((nm, -1))
    return tuple(fp)


class PoolSimAlignmentError(RuntimeError):
    """Raised when pool_<date>.csv and sim_matrices_<date>.npz fail 1:1 row/key alignment."""


@dataclass
class SlateBundle:
    """Read-only in-memory snapshot of one MLB slate from output/."""

    slate_date: str
    summary: Dict[str, object]
    players_df: pd.DataFrame
    grading_df: pd.DataFrame
    pool_df: pd.DataFrame
    payout_matrices: Dict[str, np.ndarray]  # curve -> float32 (S_joint, C)
    cand_player_idx: Optional[np.ndarray]   # (C, 9) int64 into eligible_players_df
    eligible_players_df: pd.DataFrame       # exact row order matching cand_player_idx
    alignment_ok: bool = True
    alignment_error: Optional[str] = None
    template_path: Optional[Path] = None


def _safe_str(val: object, default: str = "") -> str:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    txt = str(val).strip()
    return default if txt.lower() in ("nan", "none", "<na>") else txt


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        f = float(val)
        return default if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _safe_int(val: object, default: int = 0) -> int:
    return int(round(_safe_float(val, float(default))))


def _strip_pid(tok: object) -> str:
    txt = _safe_str(tok).strip('"')
    return txt.split(":", 1)[0].strip() if ":" in txt else txt


def discover_slates(cfg: UIConfig) -> List[Dict[str, object]]:
    """Discover all MLB slates present in ``output/`` (sorted newest first)."""
    out_dir = cfg.output_dir
    if not out_dir.exists():
        return []
    found: Dict[str, Dict[str, object]] = {}
    for p in sorted(out_dir.glob("slate_run_*_summary.json"), reverse=True):
        m = _DATE_RE.search(p.name)
        if not m:
            continue
        dt = m.group(1)
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        found[dt] = {
            "date": dt,
            "n_games": int(meta.get("n_games", 0) or 0),
            "slate_profile": str(meta.get("slate_profile", "unknown")),
            "source_mode": str(meta.get("source_mode", "")),
            "n_candidates": int((meta.get("pool") or {}).get("n_candidates", 0) or 0),
            "total_entries": int((meta.get("export") or {}).get("filled_entries", 0) or 0),
            "qc_passed": bool((meta.get("qc") or {}).get("passed", False)),
            "has_sim_matrices": (out_dir / f"sim_matrices_{dt}.npz").exists(),
        }
    for p in sorted(out_dir.glob("fd_portfolio_for_grading_*.csv"), reverse=True):
        m = _DATE_RE.search(p.name)
        if not m:
            continue
        dt = m.group(1)
        if dt not in found:
            found[dt] = {
                "date": dt,
                "n_games": 0,
                "slate_profile": "imported",
                "source_mode": "grading_csv",
                "n_candidates": 0,
                "total_entries": 0,
                "qc_passed": True,
                "has_sim_matrices": (out_dir / f"sim_matrices_{dt}.npz").exists(),
            }
    return [found[k] for k in sorted(found.keys(), reverse=True)]


def load_slate_bundle(slate_date: str, cfg: UIConfig) -> SlateBundle:
    """Load one slate strictly read-only and assert exact pool-to-sim row/key alignment."""
    out_dir = cfg.output_dir
    summary_path = out_dir / f"slate_run_{slate_date}_summary.json"
    players_path = out_dir / f"players_{slate_date}.csv"
    grading_path = out_dir / f"fd_portfolio_for_grading_{slate_date}.csv"
    pool_path = out_dir / f"pool_{slate_date}.csv"
    npz_path = out_dir / f"sim_matrices_{slate_date}.npz"

    if not grading_path.exists():
        raise FileNotFoundError(f"Canonical grading CSV not found for {slate_date}: {grading_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    grading_df = pd.read_csv(grading_path)
    players_df = pd.read_csv(players_path) if players_path.exists() else pd.DataFrame()
    if not players_df.empty:
        players_df["fd_player_id"] = players_df["fd_player_id"].astype(str).str.strip()

    pool_df = pd.read_csv(pool_path) if pool_path.exists() else pd.DataFrame()
    payout_matrices: Dict[str, np.ndarray] = {}
    cand_player_idx: Optional[np.ndarray] = None
    eligible_players_df = players_df.copy()
    alignment_ok = True
    alignment_error: Optional[str] = None

    # Detect original FanDuel template from explicit summary['template_csv'] first,
    # then export['template_csv'], then legacy source_mode fallback.
    template_path: Optional[Path] = None
    explicit_tpl = summary.get("template_csv") or (
        (summary.get("export") or {}).get("template_csv")
        if isinstance(summary.get("export"), dict)
        else None
    )
    if explicit_tpl:
        cand_explicit = Path(str(explicit_tpl))
        if not cand_explicit.is_absolute():
            cand_explicit = cfg.repo_root / cand_explicit
        if cand_explicit.exists():
            template_path = cand_explicit
    if template_path is None:
        src_mode = str(summary.get("source_mode", ""))
        if src_mode.startswith("template_fppg_dry_run:"):
            tname = src_mode.split(":", 1)[1].strip()
            for base in (cfg.repo_root, cfg.repo_root / "tests" / "fixtures"):
                cand_t = base / tname
                if cand_t.exists():
                    template_path = cand_t
                    break

    if npz_path.exists() and not pool_df.empty:
        try:
            with np.load(npz_path, allow_pickle=False) as zf:
                if "lineup_keys" not in zf or "cand_player_idx" not in zf or "player_ids" not in zf:
                    raise PoolSimAlignmentError(
                        f"{npz_path.name} missing required alignment arrays (lineup_keys / cand_player_idx / player_ids)."
                    )
                sim_keys = [str(k) for k in zf["lineup_keys"].tolist()]
                sim_pids = [str(p) for p in zf["player_ids"].tolist()]
                c_idx = zf["cand_player_idx"].astype(np.int64)

                # 1. Exact row count & 1:1 lineup_key parity between pool_<date>.csv and sim_matrices_<date>.npz
                if "lineup_key" not in pool_df.columns:
                    raise PoolSimAlignmentError(f"{pool_path.name} missing required 'lineup_key' column.")
                pool_keys = pool_df["lineup_key"].astype(str).tolist()
                if len(pool_keys) != len(sim_keys):
                    raise PoolSimAlignmentError(
                        f"Pool-to-sim row count mismatch: {pool_path.name} has {len(pool_keys)} rows, "
                        f"{npz_path.name} has {len(sim_keys)} columns. Re-run scripts/run_mlb_slate.py."
                    )
                if pool_keys != sim_keys:
                    first_diff = next((i for i, (a, b) in enumerate(zip(pool_keys, sim_keys)) if a != b), 0)
                    raise PoolSimAlignmentError(
                        f"Pool-to-sim lineup_key alignment mismatch at row {first_diff} "
                        f"({pool_keys[first_diff][:40]} != {sim_keys[first_diff][:40]}). Re-run scripts/run_mlb_slate.py."
                    )

                # 2. Exact payout matrix column parity
                for key in zf.files:
                    if key.startswith("payout_"):
                        curve = key[len("payout_") :]
                        mat = zf[key].astype(np.float32)
                        if mat.ndim != 2 or mat.shape[1] != len(pool_keys):
                            raise PoolSimAlignmentError(
                                f"Payout matrix '{curve}' shape {mat.shape} != (*, {len(pool_keys)})."
                            )
                        payout_matrices[curve] = mat

                # 3. Exact player_ids alignment with players_df
                if not players_df.empty:
                    p_lookup = players_df.drop_duplicates("fd_player_id").set_index("fd_player_id")
                    missing_pids = [pid for pid in sim_pids if pid not in p_lookup.index]
                    if missing_pids:
                        raise PoolSimAlignmentError(
                            f"Sim player_ids contain {len(missing_pids)} ID(s) absent from {players_path.name}: {missing_pids[:3]}"
                        )
                    eligible_players_df = p_lookup.loc[sim_pids].reset_index()

                cand_player_idx = c_idx
        except PoolSimAlignmentError as exc:
            alignment_ok = False
            alignment_error = str(exc)
            payout_matrices = {}
            cand_player_idx = None
    elif npz_path.exists() and pool_df.empty:
        alignment_ok = False
        alignment_error = f"{npz_path.name} exists without matching {pool_path.name}."
    elif not pool_df.empty and not npz_path.exists():
        alignment_ok = False
        alignment_error = f"{pool_path.name} exists without matching {npz_path.name}."

    return SlateBundle(
        slate_date=slate_date,
        summary=summary,
        players_df=players_df,
        grading_df=grading_df,
        pool_df=pool_df,
        payout_matrices=payout_matrices,
        cand_player_idx=cand_player_idx,
        eligible_players_df=eligible_players_df,
        alignment_ok=alignment_ok,
        alignment_error=alignment_error,
        template_path=template_path,
    )


def compute_slate_view_payload(
    bundle: SlateBundle,
    *,
    sleeve_filter: Optional[str] = None,
    active_override_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Build complete Mode 1 Command Center JSON payload for a slate & selected sleeve."""
    gdf = active_override_df if active_override_df is not None else bundle.grading_df
    sleeves_avail = sorted(gdf["sleeve"].dropna().astype(str).unique().tolist()) if "sleeve" in gdf.columns else []
    selected_sleeve = sleeve_filter if (sleeve_filter and sleeve_filter in sleeves_avail) else (sleeves_avail[0] if sleeves_avail else "ALL")

    view_df = gdf if selected_sleeve == "ALL" else gdf[gdf["sleeve"].astype(str) == selected_sleeve].copy()
    n_entries = len(view_df)

    # Player lookup for exposure, risk dollars (UNCONFIRMED_LATE $, YELLOW_DELAY $), and stack matrix
    pmap: Dict[str, Dict] = {}
    if not bundle.players_df.empty:
        pmap = bundle.players_df.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")

    player_counts: Counter[str] = Counter()
    stack_matrix: Counter[Tuple[str, int]] = Counter()
    unconfirmed_late_dollars = 0.0
    yellow_delay_dollars = 0.0
    total_buyin = 0.0
    lineups_payload: List[Dict[str, object]] = []

    # Map lineup_key -> pool row metrics for Ensemble EV / Win% / Top1%
    pool_by_key: Dict[str, Dict] = {}
    if not bundle.pool_df.empty and "lineup_key" in bundle.pool_df.columns:
        pool_by_key = bundle.pool_df.drop_duplicates("lineup_key").set_index("lineup_key").to_dict("index")

    ev_col = f"ev_{selected_sleeve}" if selected_sleeve != "ALL" else "ev_quarter_150"
    oos_col = f"oos_ev_{selected_sleeve}" if selected_sleeve != "ALL" else "oos_ev_quarter_150"
    ens_evs: List[float] = []
    oos_evs: List[float] = []
    win_pcts: List[float] = []
    top1_pcts: List[float] = []

    for idx, row in view_df.iterrows():
        fee = _safe_float(row.get("entry_fee"), 0.25)
        if fee <= 0:
            fee = 0.25
        total_buyin += fee
        slots = [_safe_str(row.get(c, "")) for c in _SLOT_COLS]
        pids = [_strip_pid(s) for s in slots]
        lkey = "|".join(sorted(pids))
        p_meta = pool_by_key.get(lkey, {})

        has_unconf = False
        has_yellow = False
        h_teams: List[str] = []
        for s_i, pid in enumerate(pids):
            player_counts[pid] += 1
            rec = pmap.get(pid, {})
            if _safe_str(rec.get("starter_tag")).upper() == "UNCONFIRMED_LATE" or _safe_str(rec.get("lineup_status")).upper() == "NOT_YET_POSTED":
                has_unconf = True
            if _safe_str(rec.get("weather_flag"), "GREEN").upper() == "YELLOW_DELAY":
                has_yellow = True
            if s_i > 0:
                tm = normalize_mlb_team(_safe_str(rec.get("team_code")) or _safe_str(rec.get("team")))
                if tm:
                    h_teams.append(tm)
        if has_unconf:
            unconfirmed_late_dollars += fee
        if has_yellow:
            yellow_delay_dollars += fee
        if h_teams:
            for tm, cnt in Counter(h_teams).items():
                if cnt >= 2:
                    stack_matrix[(tm, cnt)] += 1

        fallback_oos = _safe_float(row.get("oos_ev"), 1.0)
        ev_v = _safe_float(p_meta.get(ev_col), fallback_oos)
        oos_v = _safe_float(p_meta.get(oos_col), fallback_oos)
        win_v = _safe_float(p_meta.get("win_pct"), 0.0)
        top1_v = _safe_float(p_meta.get("top1_pct"), 0.0)
        ens_evs.append(ev_v)
        oos_evs.append(oos_v)
        win_pcts.append(win_v)
        top1_pcts.append(top1_v)

        lineups_payload.append(
            {
                "entry_id": _safe_str(row.get("entry_id"), str(idx + 1)),
                "contest_id": _safe_str(row.get("contest_id")),
                "contest_name": _safe_str(row.get("contest_name")),
                "entry_fee": round(fee, 2),
                "sleeve": _safe_str(row.get("sleeve"), selected_sleeve),
                "slots": slots,
                "salary": _safe_int(row.get("salary"), 0),
                "proj_mean": round(_safe_float(row.get("proj_mean"), 0.0), 2),
                "ensemble_ev": round(ev_v, 4),
                "oos_ev": round(oos_v, 4),
                "win_pct": round(win_v, 4),
                "top1_pct": round(top1_v, 3),
                "pitcher_name": _safe_str(row.get("pitcher_name")),
                "primary_stack": _safe_str(row.get("primary_stack")),
                "lineup_key": lkey,
            }
        )

    # Correlated sleeve metrics from payout matrix when aligned
    correlated_p_profit: Optional[float] = None
    correlated_cvar10: Optional[float] = None
    correlated_p_top1: Optional[float] = None
    if bundle.alignment_ok and selected_sleeve in bundle.payout_matrices and not bundle.pool_df.empty:
        key_to_ci = dict(zip(bundle.pool_df["lineup_key"].astype(str), bundle.pool_df["cand_idx"].astype(int)))
        matched_cis = [key_to_ci[lu["lineup_key"]] for lu in lineups_payload if lu["lineup_key"] in key_to_ci]
        if matched_cis:
            pm = bundle.payout_matrices[selected_sleeve]
            avg_fee = total_buyin / max(1, n_entries)
            w_dollars = pm[:, matched_cis].astype(np.float64).sum(axis=1) * avg_fee
            correlated_p_profit = float(np.mean(w_dollars > total_buyin))
            net = w_dollars - total_buyin
            q10 = np.quantile(net, 0.10)
            correlated_cvar10 = float(net[net <= q10].mean()) if np.any(net <= q10) else float(q10)
            correlated_p_top1 = float(np.mean(pm[:, matched_cis].max(axis=1) >= TOP_HIT_PAYOUT_MULT))

    # Build Pitcher & Batter exposure tables
    pitcher_rows: List[Dict[str, object]] = []
    batter_rows: List[Dict[str, object]] = []
    for pid, rec in pmap.items():
        cnt = player_counts.get(pid, 0)
        port_pct = (cnt / max(1, n_entries)) * 100.0
        own_raw = _safe_float(rec.get("proj_fd_ownership"), 0.0)
        own_pct = own_raw * 100.0 if own_raw <= 1.5 else own_raw
        role = _safe_str(rec.get("player_type"), "batter").lower()
        proj_mean_val = _safe_float(rec.get("proj_fd_mean"), 0.0)
        proj_mkt_val = _safe_float(rec.get("proj_market_anchored"), proj_mean_val)
        bpp_ip_raw = rec.get("bpp_innings")
        bpp_ip_val = round(_safe_float(bpp_ip_raw), 2) if (bpp_ip_raw is not None and not pd.isna(bpp_ip_raw)) else None
        row_obj = {
            "fd_player_id": pid,
            "full_name": _safe_str(rec.get("full_name")),
            "team_code": normalize_mlb_team(_safe_str(rec.get("team_code")) or _safe_str(rec.get("team"))),
            "opponent_code": normalize_mlb_team(_safe_str(rec.get("opponent_code")) or _safe_str(rec.get("opponent"))),
            "position": _safe_str(rec.get("roster_position")) or _safe_str(rec.get("position")),
            "salary": _safe_int(rec.get("salary"), 0),
            "proj_mean": round(proj_mean_val, 2),
            "proj_market": round(proj_mkt_val, 2),
            "own_pct": round(own_pct, 2),
            "port_pct": round(port_pct, 2),
            "leverage": round(port_pct - own_pct, 2),
            "count": cnt,
            "weather_flag": _safe_str(rec.get("weather_flag"), "GREEN"),
            "starter_tag": _safe_str(rec.get("starter_tag"), "CONFIRMED"),
            "bpp_innings": bpp_ip_val,
            "stance_min": round(_safe_float(rec.get("stance_min_exposure"), 0.0) * 100.0, 1),
            "stance_max": round(_safe_float(rec.get("stance_max_exposure"), 1.0) * 100.0, 1),
        }
        if role == "pitcher":
            pitcher_rows.append(row_obj)
        else:
            batter_rows.append(row_obj)

    pitcher_rows.sort(key=lambda r: (-float(r["port_pct"]), -float(r["proj_mean"])))
    batter_rows.sort(key=lambda r: (-float(r["port_pct"]), -float(r["proj_mean"])))

    # Stack Matrix grouped by team
    teams_in_stacks = sorted({tm for tm, _ in stack_matrix.keys()})
    stack_rows: List[Dict[str, object]] = []
    for tm in teams_in_stacks:
        c4 = stack_matrix.get((tm, 4), 0)
        c3 = stack_matrix.get((tm, 3), 0)
        c2 = stack_matrix.get((tm, 2), 0)
        stack_rows.append(
            {
                "team": tm,
                "stack_4": c4,
                "stack_4_pct": round(c4 / max(1, n_entries) * 100.0, 1),
                "stack_3": c3,
                "stack_3_pct": round(c3 / max(1, n_entries) * 100.0, 1),
                "stack_2": c2,
                "stack_2_pct": round(c2 / max(1, n_entries) * 100.0, 1),
                "total_stacked_pct": round((c4 + c3) / max(1, n_entries) * 100.0, 1),
            }
        )
    stack_rows.sort(key=lambda r: (-float(r["total_stacked_pct"]), -int(r["stack_4"])))

    sleeve_meta = (bundle.summary.get("sleeves") or {}).get(selected_sleeve, {}) if isinstance(bundle.summary, dict) else {}

    return {
        "slate_date": bundle.slate_date,
        "selected_sleeve": selected_sleeve,
        "sleeves": sleeves_avail,
        "slate_profile": str(bundle.summary.get("slate_profile", "full_9_15")),
        "n_games": int(bundle.summary.get("n_games", 0) or 0),
        "alignment_ok": bundle.alignment_ok,
        "alignment_error": bundle.alignment_error,
        "has_rebalancer": bundle.alignment_ok and (selected_sleeve in bundle.payout_matrices),
        "kpis": {
            "entries": n_entries,
            "unique_lineups": len({lu["lineup_key"] for lu in lineups_payload}),
            "buyin_dollars": round(total_buyin, 2),
            "ensemble_ev": round(float(np.mean(ens_evs)) if ens_evs else 0.0, 4),
            "oos_ev": round(float(np.mean(oos_evs)) if oos_evs else 0.0, 4),
            "win_pct": round(float(np.sum(win_pcts)) if win_pcts else 0.0, 3),
            "top1_pct": round(
                (correlated_p_top1 * 100.0) if correlated_p_top1 is not None else (float(np.mean(top1_pcts)) if top1_pcts else 0.0),
                2,
            ),
            "profit_pct": round(
                (correlated_p_profit * 100.0)
                if correlated_p_profit is not None
                else float(sleeve_meta.get("p_profit", 0.0) or 0.0) * 100.0,
                2,
            ),
            "cvar10_dollars": round(
                correlated_cvar10 if correlated_cvar10 is not None else float(sleeve_meta.get("cvar_10_dollars", 0.0) or 0.0),
                2,
            ),
            "unconfirmed_late_dollars": round(unconfirmed_late_dollars, 2),
            "yellow_delay_dollars": round(yellow_delay_dollars, 2),
            "pool_size": len(bundle.pool_df),
            "field_realism_note": str((bundle.summary.get("gpu_ensemble") or {}).get("field_realism_note", "")),
        },
        "pitchers": pitcher_rows,
        "batters": batter_rows,
        "stack_matrix": stack_rows,
        "lineups": lineups_payload,
    }
