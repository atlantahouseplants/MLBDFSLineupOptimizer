#!/usr/bin/env python3
"""Fetch live FanDuel Sportsbook MLB player props (fanduelapi.com/props/mlb/markets/*.md).

Usage:
    env -u PYTHONPATH .venv/bin/python scripts/fetch_mlb_props.py --date 2027-04-02 [--out-dir data/live]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from slate_optimizer.ingestion.mlb_props_api import fetch_mlb_props_frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=date.today().strftime("%Y-%m-%d"), help="Slate date YYYY-MM-DD.")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "live"), help="Output directory.")
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = fetch_mlb_props_frame(timeout=args.timeout)
    out_path = out_dir / f"mlb_props_{args.date}.csv"
    df.to_csv(out_path, index=False)

    if df.empty:
        print(f"No live MLB props posted/reachable for {args.date}; wrote empty placeholder -> {out_path}")
        print("Pipeline Regimes 3 & 4 will cleanly fall back to Vegas market_ratio team totals.")
    else:
        counts = df["market"].value_counts().to_dict()
        print(f"Fetched {len(df)} MLB prop lines ({counts}) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
