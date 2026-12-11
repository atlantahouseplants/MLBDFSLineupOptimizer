"""Fetch MLB Vegas odds from The Odds API and format for the optimizer pipeline.

Requires an API key from https://the-odds-api.com (free tier: 500 requests/month).
Set the environment variable ODDS_API_KEY or pass it directly.

Usage:
    from slate_optimizer.ingestion.vegas_api import fetch_vegas_lines
    vegas = fetch_vegas_lines(slate_date="2027-04-15")  # returns VegasLines object
"""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from .text_utils import MLB_FULL_NAME_MAP, normalize_mlb_team
from .vegas import VegasLines, _moneyline_to_prob, implied_team_totals

_BASE_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"
_ET_TZ = ZoneInfo("America/New_York")

# Preferred major US/sharp books averaged together (falls back to all books if none present).
PREFERRED_BOOKMAKERS: tuple[str, ...] = ("fanduel", "pinnacle", "draftkings")

# Retained for backward-compatible imports; delegates to canonical normalize_mlb_team.
_TEAM_MAP = {
    name.title(): code for name, code in MLB_FULL_NAME_MAP.items()
}
_TEAM_MAP["Athletics"] = "ATH"
_TEAM_MAP["Oakland Athletics"] = "ATH"


def _team_code(full_name: str) -> str:
    """Convert full team name or abbreviation to canonical FanDuel team code."""
    return normalize_mlb_team(full_name)


def _parse_iso_utc(raw: object) -> Optional[datetime]:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _extract_book_quote(
    bookmaker: Mapping[str, object],
    away_team: str,
    home_team: str,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    game_total: Optional[float] = None
    home_ml: Optional[float] = None
    away_ml: Optional[float] = None
    for market in bookmaker.get("markets", []) or []:
        if not isinstance(market, Mapping):
            continue
        mkey = str(market.get("key", "")).lower()
        outcomes = market.get("outcomes", []) or []
        if mkey == "totals" and game_total is None:
            for outcome in outcomes:
                if isinstance(outcome, Mapping) and str(outcome.get("name", "")).lower() == "over":
                    pt = outcome.get("point")
                    if pt is not None:
                        try:
                            game_total = float(pt)
                        except (TypeError, ValueError):
                            pass
                        break
        elif mkey == "h2h":
            for outcome in outcomes:
                if not isinstance(outcome, Mapping):
                    continue
                tcode = _team_code(str(outcome.get("name", "")))
                price = outcome.get("price")
                if price is None:
                    continue
                try:
                    price_f = float(price)
                except (TypeError, ValueError):
                    continue
                if tcode == home_team and home_ml is None:
                    home_ml = price_f
                elif tcode == away_team and away_ml is None:
                    away_ml = price_f
    return game_total, home_ml, away_ml


def parse_odds_api_events(
    data: Sequence[Mapping[str, object]],
    *,
    slate_date: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    preferred_books: Iterable[str] = PREFERRED_BOOKMAKERS,
) -> VegasLines:
    """Parse Odds API JSON events into a ``VegasLines`` object.

    Applies three real-money safeguards:
      1. Filters events strictly to ``commence_time > now_utc`` (drops in-play games)
         and matching ``slate_date`` in America/New_York when provided.
      2. Averages totals and de-vigged win probabilities across major books
         (FanDuel, Pinnacle, DraftKings; fallback to all available books).
      3. Computes team implied totals via Pythagorean ``implied_team_totals``
         (never naive ``total * win_prob``).
    """
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_dt.astimezone(timezone.utc)

    pref_set = {str(b).strip().lower() for b in preferred_books if str(b).strip()}

    rows: List[dict] = []
    for event in data:
        if not isinstance(event, Mapping):
            continue
        commence_dt = _parse_iso_utc(event.get("commence_time"))
        if commence_dt is not None:
            if commence_dt <= now_dt:
                continue
            if slate_date:
                et_date = commence_dt.astimezone(_ET_TZ).strftime("%Y-%m-%d")
                if et_date != str(slate_date).strip():
                    continue

        away_team = _team_code(str(event.get("away_team", "")))
        home_team = _team_code(str(event.get("home_team", "")))
        if not away_team or not home_team:
            continue

        pref_totals: List[float] = []
        all_totals: List[float] = []
        pref_mls: List[tuple[float, float, float]] = []  # (home_ml, away_ml, away_prob_devig)
        all_mls: List[tuple[float, float, float]] = []

        for bookmaker in event.get("bookmakers", []) or []:
            if not isinstance(bookmaker, Mapping):
                continue
            bkey = str(bookmaker.get("key", "")).strip().lower()
            is_pref = bkey in pref_set
            g_tot, h_ml, a_ml = _extract_book_quote(bookmaker, away_team, home_team)
            if g_tot is not None and g_tot > 0:
                all_totals.append(g_tot)
                if is_pref:
                    pref_totals.append(g_tot)
            if h_ml is not None and a_ml is not None:
                p_a = _moneyline_to_prob(a_ml)
                p_h = _moneyline_to_prob(h_ml)
                if pd.notna(p_a) and pd.notna(p_h) and (p_a + p_h) > 0:
                    devig_a = p_a / (p_a + p_h)
                    entry = (h_ml, a_ml, devig_a)
                    all_mls.append(entry)
                    if is_pref:
                        pref_mls.append(entry)

        used_totals = pref_totals if pref_totals else all_totals
        if not used_totals:
            continue
        game_total = float(sum(used_totals) / len(used_totals))

        used_mls = pref_mls if pref_mls else all_mls
        if used_mls:
            home_ml = float(sum(x[0] for x in used_mls) / len(used_mls))
            away_ml = float(sum(x[1] for x in used_mls) / len(used_mls))
            away_prob = float(sum(x[2] for x in used_mls) / len(used_mls))
            home_prob = 1.0 - away_prob
        else:
            home_ml = 0.0
            away_ml = 0.0
            away_prob = 0.5
            home_prob = 0.5

        rows.append(
            {
                "game": f"{away_team}@{home_team}",
                "total": round(game_total, 3),
                "home_ml": round(home_ml, 1),
                "away_ml": round(away_ml, 1),
                "commence_time": commence_dt.isoformat().replace("+00:00", "Z") if commence_dt else "",
                "away_team": away_team,
                "home_team": home_team,
                "away_prob": away_prob,
                "home_prob": home_prob,
                "books_used": len(used_totals),
            }
        )

    if not rows:
        raise ValueError("No valid upcoming game lines found in API response.")

    df = pd.DataFrame(rows)
    if "commence_time" in df.columns:
        df = df.sort_values("commence_time", kind="stable")
    df = df.drop_duplicates(subset=["game"], keep="first").reset_index(drop=True)

    df["total"] = pd.to_numeric(df["total"], errors="coerce").clip(lower=0)
    df["home_ml"] = pd.to_numeric(df["home_ml"], errors="coerce")
    df["away_ml"] = pd.to_numeric(df["away_ml"], errors="coerce")

    away_implied, home_implied = implied_team_totals(df["total"], df["away_prob"])
    df["away_implied_total"] = away_implied.fillna(0.0)
    df["home_implied_total"] = home_implied.fillna(0.0)
    df["game_code"] = df["away_team"] + "@" + df["home_team"]

    team_rows = []
    for _, row in df.iterrows():
        away = row["away_team"]
        home = row["home_team"]
        if not away or not home:
            continue
        for team, opp, total, opp_total, ml, prob in [
            (away, home, row["away_implied_total"], row["home_implied_total"], row["away_ml"], row["away_prob"]),
            (home, away, row["home_implied_total"], row["away_implied_total"], row["home_ml"], row["home_prob"]),
        ]:
            team_rows.append(
                {
                    "team_code": team,
                    "opponent_code": opp,
                    "vegas_game_code": row["game_code"],
                    "vegas_game_total": row["total"],
                    "vegas_team_total": total,
                    "vegas_opponent_total": opp_total,
                    "vegas_moneyline": ml,
                    "vegas_implied_win_prob": prob,
                }
            )

    return VegasLines(games=df, team_totals=pd.DataFrame(team_rows))


def fetch_vegas_lines(
    api_key: Optional[str] = None,
    save_csv: Optional[Path] = None,
    *,
    slate_date: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    preferred_books: Iterable[str] = PREFERRED_BOOKMAKERS,
) -> VegasLines:
    """Fetch today's MLB odds from The Odds API and return a VegasLines object."""
    key = api_key or os.environ.get("ODDS_API_KEY", "")
    if not key:
        raise ValueError(
            "No API key provided. Set the ODDS_API_KEY environment variable "
            "or pass api_key= to fetch_vegas_lines(). "
            "Get a free key at https://the-odds-api.com"
        )

    url = (
        f"{_BASE_URL}"
        f"?apiKey={key}"
        f"&regions=us,eu"
        f"&markets=totals,h2h"
        f"&oddsFormat=american"
        f"&dateFormat=iso"
    )

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode())

    if not data:
        raise ValueError("The Odds API returned no games. The slate may not be posted yet.")

    vegas = parse_odds_api_events(
        data,
        slate_date=slate_date,
        now_utc=now_utc,
        preferred_books=preferred_books,
    )

    if save_csv:
        csv_cols = [c for c in ("game", "total", "home_ml", "away_ml", "commence_time", "books_used") if c in vegas.games.columns]
        vegas.games[csv_cols].to_csv(save_csv, index=False)

    return vegas


__all__ = ["PREFERRED_BOOKMAKERS", "fetch_vegas_lines", "parse_odds_api_events"]
