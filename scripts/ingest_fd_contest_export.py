"""1-command non-blocking ingestion for FanDuel contest exports & post-lock ownership CSVs.

Supports a realistic 2-3x/week cadence without ever blocking daily builds:
  1. Accepts desktop FanDuel contest standings CSV (``--contest-csv``) and/or third-party
     post-lock ownership CSV (``--postlock-own-csv``).
  2. Persists per-player ``ownership_history`` (features + predicted_own + actual_own)
     idempotently into ``data/slates.db``.
  3. Learns real field duplication, stack-shape distribution, and salary-left distribution
     from contest exports and updates ``config/field_profile_<tier>.json`` (loaded directly
     by Phase 2's ``field_generator_fast.load_field_tier_profile``).
  4. Once ``>= 10`` slates with actual ownership exist in ``ownership_history``, auto-runs
     ``fit_ownership_model.py`` ridge refit and overwrites ``config/ownership_model.json``
     STRICTLY ONLY if ``fitted_mae < current_mae``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fit_ownership_model as fom
from slate_optimizer.data.storage import SlateDatabase
from slate_optimizer.ingestion.ownership_vendor import import_vendor_ownership
from slate_optimizer.ingestion.text_utils import canonicalize_string
from slate_optimizer.projection.ownership_model import (
    DEFAULT_HITTER_WEIGHTS,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PITCHER_WEIGHTS,
    StructuralOwnershipParams,
    build_ownership_features,
    load_ownership_params,
    save_ownership_params,
)
from slate_optimizer.simulation.field_generator_fast import (
    CANONICAL_FIELD_TIERS,
    DEFAULT_FIELD_PROFILE_DIR,
    load_field_tier_profile,
)
from slate_optimizer.simulation.field_learning import (
    compute_actual_ownership,
    extract_contest_lineup_players,
    learn_field_duplication_profile,
)


@dataclass
class ContestIngestResult:
    date: str
    tier: str
    ownership_rows_written: int
    matched_actual_players: int
    total_slates_in_db: int
    field_profile_path: Optional[str] = None
    field_profile_updated: bool = False
    field_stats: Dict[str, object] = field(default_factory=dict)
    ownership_refit_triggered: bool = False
    ownership_refit_written: bool = False
    ownership_mae_before: Optional[float] = None
    ownership_mae_after: Optional[float] = None


def _compute_contest_stack_and_salary_stats(
    contest_df: pd.DataFrame,
    players_df: pd.DataFrame,
) -> Dict[str, object]:
    """Compute real stack shape distribution and salary-left distribution from a contest CSV."""
    lp = extract_contest_lineup_players(contest_df)
    if lp.empty or players_df.empty:
        return {}

    meta = players_df.drop_duplicates("fd_player_id").copy()
    meta["_cname"] = meta["full_name"].fillna("").astype(str).map(canonicalize_string)
    meta = meta[meta["_cname"] != ""].drop_duplicates("_cname")
    cname_map = meta.set_index("_cname")[["team_code", "player_type", "salary"]].to_dict("index")
    compact_map = {k.replace(" ", ""): v for k, v in cname_map.items()}

    shape_counts: Counter[str] = Counter()
    sal_used: List[int] = []
    sal_left: List[int] = []

    for plist in lp["players"]:
        h_teams: List[str] = []
        tot_s = 0
        matched_n = 0
        for p_cn in plist:
            info = cname_map.get(p_cn) or compact_map.get(p_cn.replace(" ", ""))
            if info is None:
                continue
            matched_n += 1
            tot_s += int(float(info.get("salary", 0) or 0))
            if str(info.get("player_type", "batter")).lower() != "pitcher":
                tm = str(info.get("team_code", "") or "").upper().strip()
                if tm:
                    h_teams.append(tm)
        if matched_n >= 8 and tot_s > 0:
            sal_used.append(tot_s)
            sal_left.append(max(0, 35_000 - tot_s))
        if h_teams:
            sizes = tuple(sorted(Counter(h_teams).values(), reverse=True))
            if sizes[:2] == (4, 4):
                shape_counts["4-4"] += 1
            elif sizes[:2] == (4, 3):
                shape_counts["4-3-1"] += 1
            elif sizes[:3] == (4, 2, 2):
                shape_counts["4-2-2"] += 1
            elif sizes[:3] == (3, 3, 2):
                shape_counts["3-3-2"] += 1
            elif sizes[0] >= 4:
                shape_counts["4-stack-other"] += 1
            elif sizes[0] == 3:
                shape_counts["3-stack-other"] += 1
            else:
                shape_counts["unstacked"] += 1

    total_shapes = sum(shape_counts.values()) or 1
    shape_dist = {k: round(v / total_shapes, 4) for k, v in shape_counts.most_common()}
    stacked_share = 1.0 - (shape_counts.get("unstacked", 0) / total_shapes)

    out: Dict[str, object] = {
        "stack_shape_distribution": shape_dist,
        "stacked_lineup_pct": round(stacked_share, 4),
    }
    if sal_used:
        su = np.asarray(sal_used, dtype=float)
        sl = np.asarray(sal_left, dtype=float)
        out["salary_used_mean"] = round(float(su.mean()), 1)
        out["salary_used_p10"] = int(round(float(np.quantile(su, 0.10))))
        out["salary_left_p50"] = int(round(float(np.quantile(sl, 0.50))))
        out["salary_left_p90"] = int(round(float(np.quantile(sl, 0.90))))
    return out


def _update_field_profile_json(
    tier: str,
    contest_df: pd.DataFrame,
    players_df: pd.DataFrame,
    config_dir: Path,
) -> Tuple[Path, Dict[str, object]]:
    """Update ``config/field_profile_<tier>.json`` while keeping full ``MLBFieldTierProfile`` compatibility."""
    config_dir.mkdir(parents=True, exist_ok=True)
    profile_path = config_dir / f"field_profile_{tier}.json"
    base_prof = load_field_tier_profile(tier, config_dir=config_dir)
    payload = base_prof.to_dict()

    # Read any prior diagnostic metadata so we accumulate running counts cleanly
    prev_obs = 0
    if profile_path.exists():
        try:
            old = json.loads(profile_path.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                prev_obs = int(old.get("slates_observed", 0) or 0)
        except Exception:
            pass

    dup = learn_field_duplication_profile(contest_df, players_df)
    extra = _compute_contest_stack_and_salary_stats(contest_df, players_df)

    # Smoothly blend empirical field tendencies into MLBFieldTierProfile numeric parameters
    n_new = prev_obs + 1
    alpha = min(0.50, 1.0 / max(1, n_new))
    if extra.get("salary_used_p10"):
        obs_rec_min = int(max(30_000, min(34_200, int(extra["salary_used_p10"]))))
        payload["rec_min_salary"] = int(round((1.0 - alpha) * payload["rec_min_salary"] + alpha * obs_rec_min))
    if extra.get("stacked_lineup_pct") is not None:
        obs_stack = float(extra["stacked_lineup_pct"])
        payload["rec_stack_prob"] = round(
            float(np.clip((1.0 - alpha) * payload["rec_stack_prob"] + alpha * obs_stack, 0.35, 0.96)), 4
        )

    # Attach non-conflicting audit telemetry (ignored by load_field_tier_profile's known-key filter!)
    diagnostics = {
        "slates_observed": n_new,
        "last_updated": datetime.now().isoformat(timespec="seconds"),
        "duplication_profile": dup.to_dict(),
        **extra,
    }
    full_json = {**payload, **diagnostics}
    profile_path.write_text(json.dumps(full_json, indent=2) + "\n", encoding="utf-8")
    return profile_path, diagnostics


def ingest_fd_contest_export(
    slate_date: str,
    *,
    players_df: pd.DataFrame,
    contest_csv: Optional[Path] = None,
    postlock_own_csv: Optional[Path] = None,
    tier: str = "quarter_150",
    db_path: Path = REPO_ROOT / "data" / "slates.db",
    config_dir: Path = DEFAULT_FIELD_PROFILE_DIR,
    ownership_params_path: Optional[Path] = None,
    min_slates_for_refit: int = 10,
) -> ContestIngestResult:
    """Ingest a FanDuel contest export and/or third-party post-lock ownership CSV."""
    if contest_csv is None and postlock_own_csv is None:
        raise ValueError("Provide at least one of --contest-csv or --postlock-own-csv.")
    if tier not in CANONICAL_FIELD_TIERS:
        raise ValueError(f"Unknown field tier {tier!r}; expected one of {sorted(CANONICAL_FIELD_TIERS)}")

    pdf = players_df.copy()
    pdf["fd_player_id"] = pdf["fd_player_id"].astype(str).str.strip()
    if "proj_fd_mean" not in pdf.columns and "proj_raw_bpp" in pdf.columns:
        pdf["proj_fd_mean"] = pd.to_numeric(pdf["proj_raw_bpp"], errors="coerce").fillna(0.0)

    actual_own_map: Dict[str, float] = {}
    contest_df: Optional[pd.DataFrame] = None

    # 1. Extract actual ownership from third-party post-lock CSV first (strictly matched players only —
    # NEVER write structural-model fallback predictions into ownership_history.actual_own!).
    if postlock_own_csv is not None:
        v_res = import_vendor_ownership(pdf, pdf, vendor_csv=postlock_own_csv, renormalize_budgets=False)
        for pid in v_res.matched_player_ids:
            actual_own_map[str(pid)] = float(v_res.ownership[pid])

    # 2. Extract exact actual ownership from FanDuel contest standings CSV (highest authority!)
    if contest_csv is not None:
        contest_df = pd.read_csv(contest_csv)
        own_df = compute_actual_ownership(contest_df, pdf)
        for _, r in own_df.iterrows():
            raw_pid = r.get("fd_player_id")
            if raw_pid is None or pd.isna(raw_pid):
                continue
            pid = str(raw_pid).strip()
            if pid and pid.lower() not in ("nan", "<na>", "none"):
                actual_own_map[pid] = float(r["actual_ownership_pct"])

    # 3. Build ownership training snapshot matching fit_ownership_model.py schema
    feats_df = build_ownership_features(pdf, pdf)
    pred_own_map = (
        dict(zip(pdf["fd_player_id"].astype(str), pd.to_numeric(pdf.get("proj_fd_ownership", 0.0), errors="coerce")))
        if "proj_fd_ownership" in pdf.columns
        else {}
    )

    numeric_feat_cols = [
        c
        for c in feats_df.columns
        if c not in ("fd_player_id", "full_name", "player_type")
        and pd.api.types.is_numeric_dtype(feats_df[c])
    ]
    history_rows: List[Dict[str, object]] = []
    matched_cnt = 0
    for rec in feats_df.to_dict("records"):
        pid = str(rec["fd_player_id"])
        act_v = actual_own_map.get(pid)
        if act_v is not None:
            matched_cnt += 1
        feat_dict = {
            k: float(rec[k])
            for k in numeric_feat_cols
            if rec.get(k) is not None and not pd.isna(rec.get(k))
        }
        history_rows.append(
            {
                "fd_player_id": pid,
                "player_name": str(rec.get("full_name", "")),
                "player_type": str(rec.get("player_type", "batter")),
                "predicted_own": pred_own_map.get(pid),
                "actual_own": act_v,
                "features": json.dumps(feat_dict),
            }
        )

    db = SlateDatabase(db_path)
    try:
        db.insert_ownership_history(slate_date, pd.DataFrame(history_rows))
        all_hist = db.fetch_ownership_history()
        slates_with_actuals = (
            int(all_hist[pd.to_numeric(all_hist["actual_own"], errors="coerce").notna()]["date"].nunique())
            if not all_hist.empty
            else 0
        )
    finally:
        db.close()

    # 4. Update config/field_profile_<tier>.json from real contest CSV
    fp_path: Optional[Path] = None
    fp_stats: Dict[str, object] = {}
    if contest_df is not None and not contest_df.empty:
        fp_path, fp_stats = _update_field_profile_json(tier, contest_df, pdf, Path(config_dir))

    # 5. Auto-refit ownership model strictly once >= min_slates_for_refit exist AND MAE improves!
    refit_triggered = False
    refit_written = False
    mae_before: Optional[float] = None
    mae_after: Optional[float] = None
    params_out = Path(ownership_params_path) if ownership_params_path is not None else (Path(config_dir) / "ownership_model.json")

    if slates_with_actuals >= int(min_slates_for_refit):
        refit_triggered = True
        frame = fom.load_training_frame(db_path)
        current = load_ownership_params(params_out)
        eff_gamma = float(current.slate_gamma)
        with_act = frame[pd.to_numeric(frame["actual_own"], errors="coerce").notna()]
        hitters = with_act[with_act["player_type"] != "pitcher"]
        pitchers = with_act[with_act["player_type"] == "pitcher"]
        h_w = fom.fit_pool_weights(hitters, list(DEFAULT_HITTER_WEIGHTS.keys()), ridge=1.0, slate_gamma=eff_gamma)
        p_w = fom.fit_pool_weights(pitchers, list(DEFAULT_PITCHER_WEIGHTS.keys()), ridge=1.0, slate_gamma=eff_gamma)
        if h_w is not None and p_w is not None:
            fitted = StructuralOwnershipParams(
                hitter_weights=h_w,
                pitcher_weights=p_w,
                hitter_temperature=1.0,
                pitcher_temperature=1.0,
                slate_gamma=eff_gamma,
                fitted_at=datetime.now().isoformat(timespec="seconds"),
                slates_used=slates_with_actuals,
            )
            # Gate strictly on leave-one-slate-out CV MAE (never in-sample MAE!)
            mae_before, mae_after = fom.evaluate_loso_cv(frame, current, ridge=1.0, slate_gamma=eff_gamma)
            if np.isfinite(mae_after) and np.isfinite(mae_before) and (mae_after < mae_before):
                save_ownership_params(fitted, params_out)
                refit_written = True

    return ContestIngestResult(
        date=slate_date,
        tier=tier,
        ownership_rows_written=len(history_rows),
        matched_actual_players=matched_cnt,
        total_slates_in_db=slates_with_actuals,
        field_profile_path=str(fp_path) if fp_path is not None else None,
        field_profile_updated=fp_path is not None,
        field_stats=fp_stats,
        ownership_refit_triggered=refit_triggered,
        ownership_refit_written=refit_written,
        ownership_mae_before=round(mae_before, 5) if mae_before is not None and np.isfinite(mae_before) else None,
        ownership_mae_after=round(mae_after, 5) if mae_after is not None and np.isfinite(mae_after) else None,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="1-command FanDuel contest export & post-lock ownership ingester.")
    ap.add_argument("--date", required=True, help="Slate date YYYY-MM-DD.")
    ap.add_argument("--contest-csv", type=Path, default=None, help="Desktop FanDuel contest standings CSV.")
    ap.add_argument("--postlock-own-csv", type=Path, default=None, help="Third-party post-lock ownership CSV.")
    ap.add_argument("--players-csv", type=Path, default=None, help="Slate players CSV (default: output/players_<date>.csv).")
    ap.add_argument("--tier", default="quarter_150", choices=sorted(CANONICAL_FIELD_TIERS.keys()))
    ap.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "slates.db")
    ap.add_argument("--config-dir", type=Path, default=DEFAULT_FIELD_PROFILE_DIR)
    ap.add_argument("--min-slates", type=int, default=10, help="Minimum recorded slates before auto-refitting ownership_model.json.")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    p_path = args.players_csv if args.players_csv is not None else (REPO_ROOT / "output" / f"players_{args.date}.csv")
    if not p_path.exists():
        raise FileNotFoundError(f"Players CSV not found: {p_path}")
    players_df = pd.read_csv(p_path)

    res = ingest_fd_contest_export(
        args.date,
        players_df=players_df,
        contest_csv=args.contest_csv,
        postlock_own_csv=args.postlock_own_csv,
        tier=args.tier,
        db_path=args.db,
        config_dir=args.config_dir,
        min_slates_for_refit=args.min_slates,
    )

    if args.json:
        print(json.dumps(res.__dict__, indent=2))
    else:
        print(f"=== CONTEST & OWNERSHIP INGEST COMPLETE ({res.date}, {res.tier}) ===")
        print(
            f"ownership_history: {res.ownership_rows_written} rows written ({res.matched_actual_players} matched actuals) "
            f"| Total slates in DB: {res.total_slates_in_db}"
        )
        if res.field_profile_updated:
            print(f"Updated field profile: {res.field_profile_path}")
        if res.ownership_refit_triggered:
            status = "WRITTEN (improved MAE)" if res.ownership_refit_written else "SKIPPED (did not beat prior MAE)"
            print(f"Ownership model refit: {status} (prior MAE={res.ownership_mae_before}, refit MAE={res.ownership_mae_after})")
        else:
            print(f"Ownership model refit: waiting for {args.min_slates} slates (have {res.total_slates_in_db})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
