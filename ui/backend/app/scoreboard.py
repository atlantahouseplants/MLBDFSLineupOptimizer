"""Mode 3 Season Scoreboard — strictly read-only SQLite queries on data/slates.db + daily review markdown viewer."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import UIConfig

_REVIEW_RE = re.compile(r"mlb_review_(\d{4}-\d{2}-\d{2})\.md$")


def _connect_readonly(db_path: Path) -> Optional[sqlite3.Connection]:
    if not db_path.exists():
        return None
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_season_scoreboard(cfg: UIConfig) -> Dict[str, object]:
    """Read cumulative grading metrics, RMSE trends, ownership refit progress, and daily review MDs (read-only)."""
    slates_out: List[Dict[str, object]] = []
    rmse_trend: List[Dict[str, object]] = []
    own_mae_slates = 0
    own_mae_values: List[float] = []
    tot_entries = 0
    best_pcts: List[float] = []
    raw_rmses: List[float] = []
    mkt_rmses: List[float] = []
    verified_net_pnl_total: Optional[float] = None

    conn = _connect_readonly(cfg.db_path)
    if conn is not None:
        try:
            cur = conn.cursor()
            tables = {r["name"] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

            if "slate_results" in tables:
                rows = cur.execute(
                    "SELECT date, slate_tag, num_entries, winning_score, cash_line FROM slate_results ORDER BY date ASC"
                ).fetchall()
                for row in rows:
                    dt = str(row["date"])
                    n_ent = int(row["num_entries"] or 0)
                    ceil = float(row["winning_score"] or 0.0)
                    tot_entries += n_ent

                    lu_rows = (
                        cur.execute(
                            "SELECT total_actual_points, payout FROM lineup_results WHERE date = ?",
                            (dt,),
                        ).fetchall()
                        if "lineup_results" in tables
                        else []
                    )
                    pts = [float(r["total_actual_points"]) for r in lu_rows if r["total_actual_points"] is not None]
                    best_s = max(pts) if pts else 0.0
                    mean_s = float(np.mean(pts)) if pts else 0.0
                    pct_c = (best_s / ceil * 100.0) if ceil > 0 else 0.0
                    if ceil > 0:
                        best_pcts.append(pct_c)

                    acc_rows = (
                        cur.execute(
                            "SELECT metric_name, metric_value FROM simulation_accuracy WHERE date = ?",
                            (dt,),
                        ).fetchall()
                        if "simulation_accuracy" in tables
                        else []
                    )
                    acc_map = {str(r["metric_name"]): float(r["metric_value"]) for r in acc_rows}
                    r_rmse = acc_map.get("raw_bpp_rmse")
                    m_rmse = acc_map.get("market_anchored_rmse")
                    if r_rmse is not None:
                        raw_rmses.append(r_rmse)
                    if m_rmse is not None:
                        mkt_rmses.append(m_rmse)
                    if r_rmse is not None or m_rmse is not None:
                        rmse_trend.append(
                            {
                                "date": dt,
                                "raw_bpp_rmse": round(r_rmse, 3) if r_rmse is not None else None,
                                "market_anchored_rmse": round(m_rmse, 3) if m_rmse is not None else None,
                            }
                        )

                    payouts = [float(r["payout"]) for r in lu_rows if r["payout"] is not None]
                    net_pnl: Optional[float] = None
                    if payouts and "verified_net_pnl" in acc_map:
                        net_pnl = float(acc_map["verified_net_pnl"])
                        verified_net_pnl_total = (verified_net_pnl_total or 0.0) + net_pnl

                    slates_out.append(
                        {
                            "date": dt,
                            "entries": n_ent,
                            "best_score": round(best_s, 2),
                            "perfect_ceiling": round(ceil, 2),
                            "pct_ceiling": round(pct_c, 1),
                            "mean_score": round(mean_s, 2),
                            "raw_bpp_rmse": round(r_rmse, 3) if r_rmse is not None else None,
                            "market_anchored_rmse": round(m_rmse, 3) if m_rmse is not None else None,
                            "verified_net_pnl": round(net_pnl, 2) if net_pnl is not None else None,
                        }
                    )

            # Ownership refit progress (target: 10 real slates with actual_own > 0)
            if "ownership_history" in tables:
                oh_rows = cur.execute(
                    """
                    SELECT date, AVG(ABS(predicted_own - actual_own)) AS mae
                    FROM ownership_history
                    WHERE actual_own IS NOT NULL
                    GROUP BY date
                    ORDER BY date ASC
                    """
                ).fetchall()
                own_mae_slates = len(oh_rows)
                for r in oh_rows:
                    if r["mae"] is not None:
                        val = float(r["mae"])
                        own_mae_values.append(val * 100.0 if val <= 1.0 else val)
        finally:
            conn.close()

    # Load daily output/mlb_review_<date>.md files (read-only)
    reviews: List[Dict[str, str]] = []
    if cfg.output_dir.exists():
        for p in sorted(cfg.output_dir.glob("mlb_review_*.md"), reverse=True):
            m = _REVIEW_RE.search(p.name)
            dt = m.group(1) if m else p.stem
            try:
                content = p.read_text(encoding="utf-8")
            except OSError:
                continue
            reviews.append({"date": dt, "filename": p.name, "markdown": content})

    return {
        "db_exists": cfg.db_path.exists(),
        "kpis": {
            "graded_slates": len(slates_out),
            "total_entries": tot_entries,
            "mean_pct_ceiling": round(float(np.mean(best_pcts)), 1) if best_pcts else None,
            "mean_raw_bpp_rmse": round(float(np.mean(raw_rmses)), 3) if raw_rmses else None,
            "mean_market_rmse": round(float(np.mean(mkt_rmses)), 3) if mkt_rmses else None,
            "verified_net_pnl": round(verified_net_pnl_total, 2) if verified_net_pnl_total is not None else None,
            "ownership_refit_slates": own_mae_slates,
            "ownership_refit_target": 10,
            "ownership_mean_mae_pct": round(float(np.mean(own_mae_values)), 2) if own_mae_values else None,
        },
        "slates": slates_out,
        "rmse_trend": rmse_trend,
        "reviews": reviews,
    }
