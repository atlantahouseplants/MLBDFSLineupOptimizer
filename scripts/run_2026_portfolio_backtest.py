#!/usr/bin/env python3
"""Join real 2026 FanDuel salaries onto backtest player-games and run the 23-slate baseline backtest.

Usage:
    env -u PYTHONPATH .venv/bin/python scripts/run_2026_portfolio_backtest.py [--num-lineups 20]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from slate_optimizer.analysis.backtest_salaries import (
    DEFAULT_AUDIT_OUT_PATH,
    DEFAULT_JOINED_OUT_PATH,
    DEFAULT_PLAYER_GAMES_PATH,
    DEFAULT_SALARIES_DIR,
    build_and_save_salary_dataset,
)
from slate_optimizer.analysis.portfolio_backtest import run_portfolio_backtest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-games", default=str(DEFAULT_PLAYER_GAMES_PATH))
    parser.add_argument("--salaries-dir", default=str(DEFAULT_SALARIES_DIR))
    parser.add_argument("--joined-out", default=str(DEFAULT_JOINED_OUT_PATH))
    parser.add_argument("--audit-out", default=str(DEFAULT_AUDIT_OUT_PATH))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "backtest"))
    parser.add_argument("--num-lineups", type=int, default=20, help="Lineups per slate per strategy.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes across slates.")
    parser.add_argument("--skip-join", action="store_true", help="Read existing joined salary CSV instead of re-joining.")
    args = parser.parse_args(argv)

    if args.skip_join and Path(args.joined_out).exists():
        joined_df = pd.read_csv(args.joined_out, low_memory=False)
        print(f"Loaded existing joined salary dataset: {args.joined_out} ({len(joined_df)} rows)")
    else:
        join_res = build_and_save_salary_dataset(
            player_games_path=args.player_games,
            salaries_dir=args.salaries_dir,
            out_path=args.joined_out,
            audit_path=args.audit_out,
        )
        joined_df = join_res.joined
        print(
            f"Salary join complete across {len(join_res.selected_files)} slates: "
            f"{join_res.total_matched_starters}/{join_res.total_in_slate_starters} "
            f"in-slate starters matched ({join_res.overall_match_rate:.2%})"
        )
        print(f"Wrote joined dataset -> {args.joined_out}")
        print(f"Wrote join audit     -> {args.audit_out}")

    report = run_portfolio_backtest(joined_df, num_lineups=args.num_lineups, max_workers=args.workers)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report.summary.to_csv(out_dir / "portfolio_backtest_baseline_summary.csv", index=False)
    report.per_slate.to_csv(out_dir / "portfolio_backtest_baseline_per_slate.csv", index=False)
    report.ceilings.to_csv(out_dir / "portfolio_backtest_ceilings.csv", index=False)

    print(f"\n=== 23-SLATE REAL-SALARY PORTFOLIO BACKTEST BASELINE (solver={report.solver_name}, {report.total_elapsed_seconds:.2f}s) ===")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(report.summary.to_string(index=False))
    print(f"\nSaved baseline reports to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
