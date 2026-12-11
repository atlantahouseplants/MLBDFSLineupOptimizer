"""Fit the structural ownership model against recorded actual ownership.

Reads the per-player training snapshots that Step 6 writes to
``ownership_history`` in slates.db (features + actual ownership from the
FanDuel contest export), fits pool-specific feature weights with a ridge
regression on log-ownership (slate fixed effects), and writes the learned
parameters to ``config/ownership_model.json`` — but only when the refit
model beats the currently active parameters on historical MAE.

The structural model is scale-invariant in temperature (softmax(w·z / T)
== softmax((w/T)·z)), so fitted weights absorb temperature and it is
stored as 1.0.

Usage:
    python scripts/fit_ownership_model.py [--min-slates 10] [--force] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slate_optimizer.data.storage import SlateDatabase
from slate_optimizer.projection.ownership_model import (
    DEFAULT_HITTER_WEIGHTS,
    DEFAULT_PARAMS_PATH,
    DEFAULT_PITCHER_WEIGHTS,
    StructuralOwnershipParams,
    estimate_structural_ownership,
    load_ownership_params,
    save_ownership_params,
)

DEFAULT_DB_PATH = ROOT / "data" / "slates.db"
MIN_ACTUAL_OWN = 0.002  # log floor for players the field barely rostered


def load_training_frame(db_path: Path) -> pd.DataFrame:
    db = SlateDatabase(db_path)
    history = db.fetch_ownership_history()
    db.close()
    if history.empty:
        return pd.DataFrame()
    rows = []
    for _, row in history.iterrows():
        try:
            features = json.loads(row["features"]) if row.get("features") else {}
        except Exception:
            continue
        record = {
            "date": row["date"],
            "fd_player_id": str(row["fd_player_id"]),
            "full_name": row.get("player_name") or "",
            "player_type": row.get("player_type") or "batter",
            "predicted_own": row.get("predicted_own"),
            "actual_own": row.get("actual_own"),
        }
        record.update({k: v for k, v in features.items() if isinstance(v, (int, float))})
        rows.append(record)
    return pd.DataFrame(rows)


def _zscore_within(df: pd.DataFrame, columns: list[str], group_col: str) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        values = pd.to_numeric(out.get(col), errors="coerce").fillna(0.0)
        grouped = values.groupby(out[group_col])
        mean = grouped.transform("mean")
        std = grouped.transform(lambda s: s.std(ddof=0)).replace(0, np.nan)
        out[col] = ((values - mean) / std).fillna(0.0)
    return out


def _slate_factor_series(df: pd.DataFrame, slate_gamma: float) -> np.ndarray:
    """Compute per-row ``(games / 8.0) ** slate_gamma`` clipped identically to ``estimate_structural_ownership``."""
    if "games" in df.columns:
        games = pd.to_numeric(df["games"], errors="coerce").fillna(8.0).clip(lower=1.0).to_numpy(dtype=float)
    else:
        games = np.full(len(df), 8.0, dtype=float)
    return np.clip(np.power(games / 8.0, float(slate_gamma)), 0.70, 1.35)


def fit_pool_weights(
    pool_df: pd.DataFrame,
    feature_names: list[str],
    ridge: float = 1.0,
    slate_gamma: float = 0.25,
) -> dict[str, float] | None:
    """Ridge regression of log(actual ownership) on slate_gamma-scaled z-features with slate fixed effects.

    Aligns exact temperature scaling with ``StructuralOwnershipParams`` /
    ``estimate_structural_ownership``, where logits are divided by
    ``temperature * clip((games / 8.0) ** slate_gamma, 0.70, 1.35)``.
    """
    data = pool_df.dropna(subset=["actual_own"]).copy()
    data = data[pd.to_numeric(data["actual_own"], errors="coerce").notna()]
    if "viable" in data.columns:
        # Fit on the players the softmax actually allocates; bench slivers are fixed.
        data = data[pd.to_numeric(data["viable"], errors="coerce").fillna(0.0) > 0]
    if len(data) < 60:
        return None
    data["_y"] = np.log(pd.to_numeric(data["actual_own"], errors="coerce").clip(lower=MIN_ACTUAL_OWN))
    data = _zscore_within(data, feature_names, "date")
    # Apply exact inverse slate_factor scaling to z-features so fitted weights match
    # estimate_structural_ownership's softmax(w·z / (1.0 * slate_factor))!
    slate_factor = _slate_factor_series(data, slate_gamma)
    for col in feature_names:
        data[col] = data[col].to_numpy(dtype=float) / slate_factor
    # Within transformation: demean y and X per slate to absorb slate-level effects.
    data["_y"] = data["_y"] - data.groupby("date")["_y"].transform("mean")
    X = data[feature_names].to_numpy(dtype=float)
    X = X - data.groupby("date")[feature_names].transform("mean").to_numpy(dtype=float)
    y = data["_y"].to_numpy(dtype=float)
    lam = ridge * max(1.0, len(data) / 500.0)
    coef = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    if not np.all(np.isfinite(coef)):
        return None
    return {name: float(value) for name, value in zip(feature_names, coef)}


def evaluate_loso_cv(
    frame: pd.DataFrame,
    current_params: StructuralOwnershipParams,
    *,
    ridge: float = 1.0,
    slate_gamma: float | None = None,
) -> tuple[float, float]:
    """Leave-one-slate-out CV comparing ``current_params`` vs out-of-fold ridge refit on MAE.

    Returns ``(loso_mae_before, loso_mae_after)`` evaluated strictly on held-out slates.
    """
    eff_gamma = float(current_params.slate_gamma if slate_gamma is None else slate_gamma)
    with_act = frame[pd.to_numeric(frame["actual_own"], errors="coerce").notna()].copy()
    hitter_features = list(DEFAULT_HITTER_WEIGHTS.keys())
    pitcher_features = list(DEFAULT_PITCHER_WEIGHTS.keys())

    # Only evaluate slates with >= 20 recorded actual ownership rows
    valid_dates = [
        str(dt)
        for dt, grp in with_act.groupby("date", sort=True)
        if pd.to_numeric(grp["actual_own"], errors="coerce").notna().sum() >= 20
    ]
    if len(valid_dates) < 2:
        return float("nan"), float("nan")

    before_errs: list[float] = []
    after_errs: list[float] = []
    for holdout_dt in valid_dates:
        tr = with_act[with_act["date"].astype(str) != holdout_dt]
        te = frame[frame["date"].astype(str) == holdout_dt]
        h_w = fit_pool_weights(tr[tr["player_type"] != "pitcher"], hitter_features, ridge=ridge, slate_gamma=eff_gamma)
        p_w = fit_pool_weights(tr[tr["player_type"] == "pitcher"], pitcher_features, ridge=ridge, slate_gamma=eff_gamma)
        if h_w is None or p_w is None:
            continue
        fold_params = StructuralOwnershipParams(
            hitter_weights=h_w,
            pitcher_weights=p_w,
            hitter_temperature=1.0,
            pitcher_temperature=1.0,
            slate_gamma=eff_gamma,
        )
        err_before = evaluate_params(te, current_params)
        err_after = evaluate_params(te, fold_params)
        if np.isfinite(err_before) and np.isfinite(err_after):
            before_errs.append(float(err_before))
            after_errs.append(float(err_after))

    if not before_errs or not after_errs:
        return float("nan"), float("nan")
    return float(np.mean(before_errs)), float(np.mean(after_errs))


def evaluate_params(frame: pd.DataFrame, params: StructuralOwnershipParams) -> float:
    """Mean absolute error of the model against recorded actual ownership."""
    errors = []
    for _, slate in frame.groupby("date"):
        features = slate.reset_index(drop=True)
        actual = pd.to_numeric(features["actual_own"], errors="coerce")
        if actual.notna().sum() < 20:
            continue
        predicted = estimate_structural_ownership(
            pd.DataFrame({"fd_player_id": features["fd_player_id"]}),
            pd.DataFrame({"fd_player_id": features["fd_player_id"], "proj_fd_mean": features.get("proj_mean", 0.0)}),
            params=params,
            features=features,
        )
        merged = pd.DataFrame(
            {
                "predicted": features["fd_player_id"].astype(str).map(predicted.to_dict()),
                "actual": actual,
            }
        ).dropna()
        if not merged.empty:
            errors.append(float((merged["predicted"] - merged["actual"]).abs().mean()))
    return float(np.mean(errors)) if errors else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_PARAMS_PATH)
    ap.add_argument("--min-slates", type=int, default=10)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--force", action="store_true", help="Write params even if MAE did not improve")
    ap.add_argument("--dry-run", action="store_true", help="Fit and report, but never write")
    args = ap.parse_args()

    frame = load_training_frame(args.db)
    if frame.empty:
        print("No ownership history recorded yet. Process slate results in Step 6 first.")
        return

    with_actuals = frame[pd.to_numeric(frame["actual_own"], errors="coerce").notna()]
    slates = sorted(with_actuals["date"].unique())
    print(f"Ownership history: {len(frame)} player-rows, {len(slates)} slates with actuals: {slates}")
    if len(slates) < args.min_slates:
        print(f"Need at least {args.min_slates} slates with actual ownership to fit (have {len(slates)}).")
        print("Keep processing results in Step 6 — every slate makes the fit better.")
        return

    hitter_features = list(DEFAULT_HITTER_WEIGHTS.keys())
    pitcher_features = list(DEFAULT_PITCHER_WEIGHTS.keys())

    current = load_ownership_params(args.out)
    eff_gamma = float(current.slate_gamma)
    hitters = with_actuals[with_actuals["player_type"] != "pitcher"]
    pitchers = with_actuals[with_actuals["player_type"] == "pitcher"]
    hitter_weights = fit_pool_weights(hitters, hitter_features, ridge=args.ridge, slate_gamma=eff_gamma)
    pitcher_weights = fit_pool_weights(pitchers, pitcher_features, ridge=args.ridge, slate_gamma=eff_gamma)
    if hitter_weights is None or pitcher_weights is None:
        print("Not enough rows with actual ownership in one of the pools; aborting fit.")
        return

    fitted = StructuralOwnershipParams(
        hitter_weights=hitter_weights,
        pitcher_weights=pitcher_weights,
        hitter_temperature=1.0,
        pitcher_temperature=1.0,
        slate_gamma=eff_gamma,
        fitted_at=datetime.now().isoformat(timespec="seconds"),
        slates_used=len(slates),
    )

    loso_mae_before, loso_mae_after = evaluate_loso_cv(frame, current, ridge=args.ridge, slate_gamma=eff_gamma)
    print(f"\nHitter weights:  {json.dumps(hitter_weights, indent=2)}")
    print(f"Pitcher weights: {json.dumps(pitcher_weights, indent=2)}")
    print(f"\nLOSO-CV ownership MAE — current params: {loso_mae_before:.4f}, refit: {loso_mae_after:.4f}")

    if args.dry_run:
        print("Dry run: nothing written.")
        return
    if not args.force and not (np.isfinite(loso_mae_after) and np.isfinite(loso_mae_before) and loso_mae_after < loso_mae_before):
        print("Refit did not beat current params on LOSO-CV MAE; keeping existing configuration (use --force to override).")
        return
    save_ownership_params(fitted, args.out)
    print(f"Wrote learned parameters to {args.out}")


if __name__ == "__main__":
    main()
