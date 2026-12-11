"""Builder routines for optimizer-ready datasets."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import re
from zoneinfo import ZoneInfo

import pandas as pd

from slate_optimizer.ingestion.text_utils import normalize_mlb_team_series
from slate_optimizer.projection.baseline import team_run_expectation

_TIME_PATTERN = re.compile(r"(\d{1,2}:\d{2}\s*[AP]M)", re.IGNORECASE)
_BARE_TIME_PATTERN = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_DATE_PATTERN = re.compile(r"(\d{1,2}/\d{1,2})")
_EASTERN_TZ = ZoneInfo("America/New_York")

OPTIMIZER_COLUMNS = [
    "fd_player_id",
    "full_name",
    "position",
    "roster_position",
    "player_type",
    "team",
    "team_code",
    "opponent",
    "opponent_code",
    "game_pk",
    "stack_key",
    "game_key",
    "salary",
    "proj_fd_mean",
    "proj_fd_floor",
    "proj_fd_ceiling",
    "proj_fd_median",
    "proj_fd_bust_rate",
    "proj_fd_upside",
    "proj_fd_pts_per_salary",
    "proj_fd_median_per_salary",
    "proj_fd_upside_per_salary",
    "proj_fd_ownership",
    "ownership_source_covered",
    "batting_order_position",
    "order_factor",
    "is_confirmed_lineup",
    "batter_hand",
    "pitcher_hand",
    "platoon_factor",
    "recent_fppg",
    "season_fppg",
    "recency_factor",
    "game_start_time",
    "game_start_utc",
    "game_start_minutes",
    "vegas_game_total",
    "vegas_team_total",
    "vegas_opponent_total",
    "vegas_moneyline",
    "vegas_implied_win_prob",
    "stack_priority",
    "default_max_exposure",
    "player_leverage_score",
    "team_leverage_score",
    "bpp_runs",
    "bpp_team_runs",
    "bpp_win_percent",
    "bpp_home_runs",
    "bpp_runs_first_inning_pct",
    "bpp_runs_first5away",
    "bpp_runs_first5home",
    "bpp_stack_count",
    # Volatility proxies for computed boom/bust (score_distributions.py);
    # pass-through only — the optimizer itself does not use them.
    "bpp_home_run_probability",
    "bpp_hit_probability",
    "bpp_stolen_base_probability",
    "bpp_strikeouts",
    "bpp_innings",
    "bpp_bb",
    "bpp_runs_allowed",
    "bpp_win_pct",
    "bpp_quality_start",
]

BPP_STACK_SIM_COLUMNS = (
    [f"bpp_runs{i}" for i in range(16)]
    + [f"bpp_home_runs{i}" for i in range(6)]
    + [f"bpp_runs_inning{i}" for i in range(1, 10)]
    + ["bpp_runs_inning_extra"]
)

OPTIMIZER_COLUMNS.extend(BPP_STACK_SIM_COLUMNS)


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _add_leverage_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "proj_fd_ownership" not in df.columns:
        df["player_leverage_score"] = 0.0
        df["team_leverage_score"] = 0.0
        return df
    df["proj_fd_ownership"] = pd.to_numeric(df["proj_fd_ownership"], errors="coerce").fillna(0.0)
    df["player_leverage_score"] = df["proj_fd_mean"].rank(pct=True) - df["proj_fd_ownership"].rank(pct=True)
    player_type = df.get("player_type", "").astype(str).str.lower()
    batters = df[player_type != "pitcher"].copy()
    team_ownership = batters.groupby("team_code")["proj_fd_ownership"].mean().rename("team_avg_ownership")
    df = df.merge(team_ownership, on="team_code", how="left")
    # Team run expectation.  ``bpp_runs`` on a batter row is that batter's own
    # projected runs scored (~0.5), so "first batter's bpp_runs" ranked teams
    # by whichever hitter happened to sort first.  ``bpp_team_runs`` is the
    # real simulated team total; ``bpp_runs`` is only a fallback for datasets
    # built without it.
    team_runs_source = "bpp_runs"
    if "bpp_team_runs" in batters.columns:
        candidate = pd.to_numeric(batters["bpp_team_runs"], errors="coerce")
        if (candidate > 0).any():
            team_runs_source = "bpp_team_runs"
    team_runs = (
        batters.assign(_bpp_runs=pd.to_numeric(batters.get(team_runs_source), errors="coerce"))
        .dropna(subset=["_bpp_runs"])
        .query("_bpp_runs > 0")
        .groupby("team_code")["_bpp_runs"]
        .max()
    )
    run_rank = df["team_code"].map(team_runs.rank(pct=True))
    own_rank = df["team_code"].map(team_ownership.rank(pct=True))
    df["team_leverage_score"] = run_rank.fillna(0.0) - own_rank.fillna(0.0)
    df.drop(columns=["team_avg_ownership"], inplace=True)
    return df

def _assign_stack_priority(df: pd.DataFrame) -> pd.Series:
    runs = _safe_numeric(df["bpp_runs"]) if "bpp_runs" in df.columns else pd.Series(pd.NA, index=df.index)
    if "bpp_team_runs" in df.columns:
        team_runs = _safe_numeric(df["bpp_team_runs"])
        if (team_runs > 0).any():
            # Priority is a team attribute: use the team total, not each
            # batter's own projected runs.
            runs = team_runs.where(team_runs > 0)
    if runs.notna().sum() < 3:
        return pd.Series(["mid"] * len(df), index=df.index)
    q_low, q_high = runs.quantile([0.33, 0.66])
    priority = pd.Series("mid", index=df.index)
    priority = priority.mask(runs <= q_low, "low")
    priority = priority.mask(runs >= q_high, "high")
    return priority.fillna("mid")


def _default_max_exposure(df: pd.DataFrame) -> pd.Series:
    return df["player_type"].str.lower().map({"pitcher": 0.4}).fillna(0.65)


def _build_game_key(row: pd.Series) -> str:
    teams = sorted([row.get("team_code", ""), row.get("opponent_code", "")])
    return "_vs_".join(teams)


def _parse_fd_game_string(value: str, reference_year: int) -> Optional[pd.Timestamp]:
    if not isinstance(value, str):
        return None
    time_match = _TIME_PATTERN.search(value)
    if not time_match:
        return None
    time_str = time_match.group(1).upper().replace(" ", "")
    try:
        time_obj = datetime.strptime(time_str, "%I:%M%p").time()
    except ValueError:
        return None
    date_match = _DATE_PATTERN.search(value)
    if date_match:
        month, day = map(int, date_match.group(1).split("/"))
        date_obj = datetime(reference_year, month, day).date()
    else:
        date_obj = datetime.now(_EASTERN_TZ).date()
    return pd.Timestamp.combine(date_obj, time_obj)


def parse_bpp_game_time_to_utc(date_value: object, time_value: object) -> pd.Timestamp:
    """Parse BallparkPal ``GameDate`` + ``GameTime`` into an authoritative UTC Timestamp.

    BallparkPal omits AM/PM on ``GameTime`` (e.g. ``12:15``, ``1:05``, ``7:05``, ``10:10``).
    MLB first pitches run ~11:05 AM through ~10:30 PM ET, so bare hours ``1 <= hour < 11``
    are converted to PM (``hour + 12``) before localizing to ``America/New_York`` -> UTC.
    """
    if pd.isna(time_value) or time_value is None:
        return pd.NaT
    t_str = str(time_value).strip()
    if not t_str or t_str.lower() in ("nan", "none", "tbd"):
        return pd.NaT

    # Already an ISO-8601 UTC / offset timestamp
    if "T" in t_str or t_str.endswith("Z"):
        parsed_iso = pd.to_datetime(t_str, errors="coerce", utc=True)
        if pd.notna(parsed_iso):
            return parsed_iso

    if pd.isna(date_value) or date_value is None or not str(date_value).strip():
        return pd.NaT

    d_parsed = pd.to_datetime(date_value, errors="coerce")
    if pd.isna(d_parsed):
        return pd.NaT
    date_obj = d_parsed.date()

    # Check bare AM/PM-less HH:MM (standard BallparkPal GameTime format)
    bare = _BARE_TIME_PATTERN.match(t_str)
    if bare:
        hour = int(bare.group(1))
        minute = int(bare.group(2))
        second = int(bare.group(3) or 0)
        if 1 <= hour < 11:
            hour += 12
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
            return pd.NaT
        ts = pd.Timestamp(
            year=date_obj.year,
            month=date_obj.month,
            day=date_obj.day,
            hour=hour,
            minute=minute,
            second=second,
            tz=_EASTERN_TZ,
        )
        return ts.tz_convert("UTC")

    # Explicit AM/PM or other parseable time string
    ts = pd.to_datetime(f"{date_obj.isoformat()} {t_str}", errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    if ts.tzinfo is None:
        ts = ts.tz_localize(_EASTERN_TZ)
    return ts.tz_convert("UTC")


def _derive_game_start_times(df: pd.DataFrame) -> pd.Series:
    current_year = datetime.now(_EASTERN_TZ).year

    def parse_row(row: pd.Series) -> pd.Timestamp:
        # 1. Prefer authoritative UTC timestamp (e.g., MLB Stats API gameDate / game_start_utc)
        for utc_col in ("game_start_utc", "mlb_game_date_utc", "game_start_time"):
            raw_utc = row.get(utc_col)
            if pd.notna(raw_utc) and str(raw_utc).strip():
                txt = str(raw_utc).strip()
                if "T" in txt or txt.endswith("Z") or "+" in txt:
                    parsed = pd.to_datetime(txt, errors="coerce", utc=True)
                    if pd.notna(parsed):
                        return parsed

        # 2. BallparkPal GameDate + GameTime (with proper AM/PM-less hour + 12 rule)
        date_value = row.get("bpp_game_date")
        time_value = row.get("bpp_game_time")
        ts = parse_bpp_game_time_to_utc(date_value, time_value)

        # 3. Fallback to FanDuel "NYY@BOS 4/23 7:05PM" string
        if (pd.isna(ts) or ts is None) and pd.notna(row.get("game")):
            ref_year = current_year
            if pd.notna(date_value):
                d_val = pd.to_datetime(date_value, errors="coerce")
                if pd.notna(d_val):
                    ref_year = int(d_val.year)
            parsed = _parse_fd_game_string(row.get("game"), ref_year)
            if parsed is not None:
                ts = pd.Timestamp(parsed)
        if pd.isna(ts) or ts is None:
            return pd.NaT
        if ts.tzinfo is None:
            try:
                ts = ts.tz_localize(_EASTERN_TZ)
            except (TypeError, ValueError):
                ts = pd.Timestamp(ts, tz=_EASTERN_TZ)
        return ts.tz_convert("UTC")

    return df.apply(parse_row, axis=1)


def _derive_game_pk(df: pd.DataFrame) -> pd.Series:
    """Propagate authoritative positive MLB game_pk (treating <= 0 as missing/pd.NA)."""
    out = pd.Series(pd.NA, index=df.index, dtype="Int64")
    for col in ("game_pk", "bpp_game_pk"):
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        valid = vals.notna() & (vals > 0)
        if valid.any():
            cand = vals.where(valid).round().astype("Int64")
            out = out.fillna(cand)
    return out


def build_optimizer_dataset(
    players_df: pd.DataFrame,
    projections_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = players_df.merge(
        projections_df,
        on="fd_player_id",
        how="left",
        suffixes=("", "_proj"),
    ).copy()

    for col in ("team_code", "opponent_code"):
        if col not in merged.columns:
            merged[col] = normalize_mlb_team_series(merged.get(col.replace("_code", ""), pd.Series("", index=merged.index)))
        else:
            merged[col] = normalize_mlb_team_series(merged[col])

    # Propagate positive game_pk (from game_pk or bpp_game_pk); never stamp 0.
    merged["game_pk"] = _derive_game_pk(merged)

    if "bpp_team_runs" not in merged.columns or not (
        pd.to_numeric(merged["bpp_team_runs"], errors="coerce") > 0
    ).any():
        merged["bpp_team_runs"] = team_run_expectation(merged)

    start_utc_ts = pd.to_datetime(_derive_game_start_times(merged), errors="coerce", utc=True)
    merged["game_start_time"] = start_utc_ts
    merged["game_start_utc"] = start_utc_ts
    if "game_start_minutes" not in merged.columns or merged["game_start_minutes"].isna().all():
        et_series = start_utc_ts.dt.tz_convert(_EASTERN_TZ)
        et_mins = (et_series.dt.hour * 60 + et_series.dt.minute).astype("Float64")
        if "game_start_minutes" in merged.columns:
            merged["game_start_minutes"] = pd.to_numeric(merged["game_start_minutes"], errors="coerce").fillna(et_mins)
        else:
            merged["game_start_minutes"] = et_mins

    derived = pd.DataFrame(index=merged.index)
    derived["stack_key"] = merged["team_code"].fillna("")
    derived["game_key"] = merged.apply(_build_game_key, axis=1)
    derived["stack_priority"] = _assign_stack_priority(merged)
    derived["default_max_exposure"] = _default_max_exposure(merged)
    derived["salary"] = _safe_numeric(merged.get("salary")).fillna(0).astype(int)
    for col, default in {
        "batting_order_position": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
        "order_factor": 1.0,
        "platoon_factor": 1.0,
        "is_confirmed_lineup": False,
        "batter_hand": "",
        "pitcher_hand": "",
        "recent_fppg": 0.0,
        "season_fppg": 0.0,
        "recency_factor": 1.0,
        "ownership_source_covered": False,
    }.items():
        if col not in merged.columns:
            derived[col] = default
    derived = derived[[col for col in derived.columns if col not in merged.columns]]
    if not derived.empty:
        merged = pd.concat([merged, derived], axis=1).copy()
    merged["salary"] = _safe_numeric(merged.get("salary")).fillna(0).astype(int)

    missing = [col for col in OPTIMIZER_COLUMNS if col not in merged.columns]
    _string_defaults = {"team", "opponent", "roster_position", "game_start_time", "game_start_utc"}
    if missing:
        defaults = {
            col: (
                pd.Series(pd.NA, index=merged.index, dtype="Int64")
                if col == "game_pk"
                else (
                    pd.Series(pd.NA, index=merged.index, dtype="Float64")
                    if col == "game_start_minutes"
                    else (
                        ""
                        if col.startswith("bpp") or col in _string_defaults
                        else False
                        if col == "ownership_source_covered"
                        else 0
                    )
                )
            )
            for col in missing
        }
        merged = pd.concat([merged, pd.DataFrame(defaults, index=merged.index)], axis=1).copy()

    dataset = merged[OPTIMIZER_COLUMNS].copy()
    numeric_cols = [
        "proj_fd_mean",
        "proj_fd_floor",
        "proj_fd_ceiling",
        "proj_fd_median",
        "proj_fd_bust_rate",
        "proj_fd_upside",
        "proj_fd_pts_per_salary",
        "proj_fd_median_per_salary",
        "proj_fd_upside_per_salary",
        "proj_fd_ownership",
        "order_factor",
        "platoon_factor",
        "recent_fppg",
        "season_fppg",
        "recency_factor",
        "bpp_runs",
        "bpp_team_runs",
        "bpp_win_percent",
        "bpp_home_runs",
        "bpp_runs_first_inning_pct",
        "bpp_runs_first5away",
        "bpp_runs_first5home",
        "bpp_stack_count",
        "bpp_home_run_probability",
        "bpp_hit_probability",
        "bpp_stolen_base_probability",
        "bpp_strikeouts",
        "bpp_innings",
        "bpp_bb",
        "bpp_runs_allowed",
        "bpp_win_pct",
        "bpp_quality_start",
        "vegas_game_total",
        "vegas_team_total",
        "vegas_opponent_total",
        "vegas_moneyline",
        "vegas_implied_win_prob",
    ]
    numeric_cols.extend(BPP_STACK_SIM_COLUMNS)
    for col in numeric_cols:
        dataset[col] = _safe_numeric(dataset[col]).fillna(0.0)
    dataset["proj_fd_median"] = dataset["proj_fd_median"].where(
        dataset["proj_fd_median"] > 0,
        dataset["proj_fd_mean"],
    )
    dataset["proj_fd_upside"] = dataset["proj_fd_upside"].where(
        dataset["proj_fd_upside"] > 0,
        dataset["proj_fd_ceiling"],
    )
    dataset["proj_fd_bust_rate"] = dataset["proj_fd_bust_rate"].clip(lower=0.0, upper=1.0)
    parsed_utc = pd.to_datetime(dataset["game_start_utc"], errors="coerce", utc=True)
    if parsed_utc.isna().all():
        parsed_utc = pd.to_datetime(dataset["game_start_time"], errors="coerce", utc=True)
    iso_utc = parsed_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").fillna("")
    dataset["game_start_time"] = iso_utc
    dataset["game_start_utc"] = iso_utc
    dataset["game_pk"] = _derive_game_pk(dataset)

    dataset["is_confirmed_lineup"] = dataset["is_confirmed_lineup"].astype(bool)
    dataset["ownership_source_covered"] = dataset["ownership_source_covered"].fillna(False).astype(bool)
    dataset["batter_hand"] = dataset["batter_hand"].astype(str)
    dataset["pitcher_hand"] = dataset["pitcher_hand"].astype(str)

    dataset = _add_leverage_columns(dataset)
    dataset.sort_values(by=["player_type", "team_code", "proj_fd_mean"], ascending=[True, True, False], inplace=True)
    return dataset.reset_index(drop=True)


__all__ = ["build_optimizer_dataset", "OPTIMIZER_COLUMNS", "parse_bpp_game_time_to_utc"]
