"""Slate-size auto-scaling profiles and dynamic FanDuel template sleeve classifier."""
from __future__ import annotations

import csv
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class SlateSizeProfile:
    """Auto-scaled pool, exposure, and uniqueness parameters by slate game count."""

    name: str  # "small_2_4" | "mid_5_8" | "full_9_15"
    min_games: int
    max_games: int
    target_pool_size: int
    max_mme_uniques: int
    allow_cross_contest_repeat: bool
    max_pitcher_exposure: float
    max_batter_exposure: float
    max_stack_exposure: float
    min_uniques_mme: int
    min_salary: int
    contrarian_abs_total_floor: float
    contrarian_rel_median_floor: float
    stack_rotation: Tuple[Tuple[int, ...], ...]


SLATE_SIZE_PROFILES: Dict[str, SlateSizeProfile] = {
    "small_2_4": SlateSizeProfile(
        name="small_2_4",
        min_games=2,
        max_games=4,
        target_pool_size=600,
        max_mme_uniques=40,
        allow_cross_contest_repeat=True,
        max_pitcher_exposure=0.55,
        max_batter_exposure=0.55,
        max_stack_exposure=0.48,
        min_uniques_mme=1,
        min_salary=32_500,
        contrarian_abs_total_floor=3.75,
        contrarian_rel_median_floor=0.90,
        stack_rotation=((4, 3, 1), (4, 2, 2), (3, 3, 2), (4, 4)),
    ),
    "mid_5_8": SlateSizeProfile(
        name="mid_5_8",
        min_games=5,
        max_games=8,
        target_pool_size=1_500,
        max_mme_uniques=150,
        allow_cross_contest_repeat=True,
        max_pitcher_exposure=0.42,
        max_batter_exposure=0.45,
        max_stack_exposure=0.35,
        min_uniques_mme=2,
        min_salary=33_200,
        contrarian_abs_total_floor=4.0,
        contrarian_rel_median_floor=0.93,
        stack_rotation=((4, 3, 1), (4, 3, 1), (3, 3, 2), (4, 2, 2), (4, 4)),
    ),
    "full_9_15": SlateSizeProfile(
        name="full_9_15",
        min_games=9,
        max_games=20,
        target_pool_size=2_500,
        max_mme_uniques=300,
        allow_cross_contest_repeat=False,
        max_pitcher_exposure=0.35,
        max_batter_exposure=0.40,
        max_stack_exposure=0.30,
        min_uniques_mme=2,
        min_salary=33_600,
        contrarian_abs_total_floor=4.0,
        contrarian_rel_median_floor=0.95,
        stack_rotation=((4, 3, 1), (4, 3, 1), (3, 3, 2), (4, 2, 2), (4, 4)),
    ),
}


def classify_slate_size(n_games: int) -> SlateSizeProfile:
    """Select the canonical auto-scaling profile from active slate game count."""
    if n_games <= 4:
        return SLATE_SIZE_PROFILES["small_2_4"]
    if n_games <= 8:
        return SLATE_SIZE_PROFILES["mid_5_8"]
    return SLATE_SIZE_PROFILES["full_9_15"]


def count_slate_games(players_df: pd.DataFrame) -> int:
    """Count distinct active MLB matchups in a player table (excluding RED_PPD/weather-excluded games)."""
    if players_df.empty:
        return 0
    df = players_df
    if "weather_excluded" in df.columns:
        df = df[~df["weather_excluded"].fillna(False).astype(bool)]
    if df.empty:
        return 0
    if "game_pk" in df.columns:
        pks = pd.to_numeric(df["game_pk"], errors="coerce").dropna()
        pks = pks[pks > 0]
        if not pks.empty:
            return int(pks.nunique())
    teams = df.get("team_code", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    opps = df.get("opponent_code", pd.Series("", index=df.index)).fillna("").astype(str).str.upper()
    pairs = {tuple(sorted((t, o))) for t, o in zip(teams, opps) if t and o}
    return len(pairs)


@dataclass(frozen=True)
class ContestBucket:
    """Dynamic contest bucket derived directly from an uploaded FanDuel template CSV."""

    contest_id: str
    contest_name: str
    entry_fee: float
    n_entries: int
    sleeve_tier: str  # "nickel_150" | "quarter_150" | "small_mid_gpp" | "se_20max"
    curve_name: str   # matches CANONICAL_MLB_CURVE_SPECS keys


def classify_contest_sleeve(contest_name: str, entry_fee: float, n_entries: int) -> str:
    """Classify a FanDuel MLB contest into its canonical sleeve/payout curve tier."""
    name_l = str(contest_name or "").lower()
    fee = float(entry_fee)
    if fee <= 0.10 or "wiffle" in name_l or "nickel" in name_l:
        return "nickel_150"
    if fee <= 0.50 or "quarter" in name_l or "pinch hit" in name_l:
        return "quarter_150"
    if (
        n_entries <= 20
        or "single entry" in name_l
        or re.search(r"\b(se|3-max|3 max|5-max|20-max|20 max)\b", name_l)
    ):
        return "se_20max"
    return "small_mid_gpp"


def parse_template_book(template_path: Path | str) -> Tuple[List[ContestBucket], int]:
    """Parse real entry rows (``col[0].isdigit()``) from a FanDuel template via positional ``csv.reader``."""
    target = Path(template_path)
    grouped: "OrderedDict[str, Tuple[str, float, int]]" = OrderedDict()
    total_entries = 0

    with open(target, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if not header or header[0].strip().lower() != "entry_id":
            raise ValueError(f"{target.name} is not a valid FanDuel entries-upload template (header[0]={header[:1]})")
        for row in reader:
            if len(row) < 4:
                continue
            eid = row[0].strip().strip('"')
            if not eid.isdigit():
                continue
            cid = row[1].strip().strip('"')
            cname = row[2].strip().strip('"')
            fee_txt = row[3].strip().strip('"').replace("$", "").replace(",", "")
            try:
                fee = float(fee_txt)
            except ValueError:
                fee = 0.25
            total_entries += 1
            if cid in grouped:
                old_name, old_fee, old_cnt = grouped[cid]
                grouped[cid] = (old_name, old_fee, old_cnt + 1)
            else:
                grouped[cid] = (cname, fee, 1)

    buckets: List[ContestBucket] = []
    for cid, (cname, fee, cnt) in grouped.items():
        tier = classify_contest_sleeve(cname, fee, cnt)
        buckets.append(
            ContestBucket(
                contest_id=cid,
                contest_name=cname,
                entry_fee=fee,
                n_entries=cnt,
                sleeve_tier=tier,
                curve_name=tier,
            )
        )
    return buckets, total_entries


__all__ = [
    "ContestBucket",
    "SLATE_SIZE_PROFILES",
    "SlateSizeProfile",
    "classify_contest_sleeve",
    "classify_slate_size",
    "count_slate_games",
    "parse_template_book",
]
