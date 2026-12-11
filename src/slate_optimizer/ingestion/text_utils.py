"""Text helpers for ingestion normalization."""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

_CANONICAL_PATTERN = re.compile(r"[^a-z\s]")
_SUFFIX_PATTERN = re.compile(r"\b(jr|sr|ii|iii|iv)\s*$")

# Canonical 30 MLB team codes used across FanDuel, BPP, Odds API, and MLB Stats API.
VALID_MLB_TEAMS: frozenset[str] = frozenset(
    {
        "ARI", "ATH", "ATL", "BAL", "BOS",
        "CHC", "CIN", "CLE", "COL", "CWS",
        "DET", "HOU", "KC", "LAA", "LAD",
        "MIA", "MIL", "MIN", "NYM", "NYY",
        "PHI", "PIT", "SD", "SEA", "SF",
        "STL", "TB", "TEX", "TOR", "WSH",
    }
)

MLB_TEAM_ALIASES: dict[str, str] = {
    "CHW": "CWS",
    "CHA": "CWS",
    "WAS": "WSH",
    "WSN": "WSH",
    "MON": "WSH",
    "OAK": "ATH",
    "TBR": "TB",
    "TBA": "TB",
    "SDP": "SD",
    "SDN": "SD",
    "SFG": "SF",
    "SFN": "SF",
    "KCR": "KC",
    "KCA": "KC",
    "AZ": "ARI",
    "ANA": "LAA",
    "CAL": "LAA",
    "FLA": "MIA",
    "LA": "LAD",
    "LAN": "LAD",
    "NYA": "NYY",
    "NYN": "NYM",
    "CHN": "CHC",
    "SLN": "STL",
}

MLB_FULL_NAME_MAP: dict[str, str] = {
    "arizona diamondbacks": "ARI",
    "atlanta braves": "ATL",
    "athletics": "ATH",
    "oakland athletics": "ATH",
    "sacramento athletics": "ATH",
    "baltimore orioles": "BAL",
    "boston red sox": "BOS",
    "chicago cubs": "CHC",
    "chicago white sox": "CWS",
    "cincinnati reds": "CIN",
    "cleveland guardians": "CLE",
    "cleveland indians": "CLE",
    "colorado rockies": "COL",
    "detroit tigers": "DET",
    "houston astros": "HOU",
    "kansas city royals": "KC",
    "los angeles angels": "LAA",
    "los angeles dodgers": "LAD",
    "miami marlins": "MIA",
    "florida marlins": "MIA",
    "milwaukee brewers": "MIL",
    "minnesota twins": "MIN",
    "new york mets": "NYM",
    "new york yankees": "NYY",
    "philadelphia phillies": "PHI",
    "pittsburgh pirates": "PIT",
    "san diego padres": "SD",
    "san francisco giants": "SF",
    "seattle mariners": "SEA",
    "st. louis cardinals": "STL",
    "st louis cardinals": "STL",
    "tampa bay rays": "TB",
    "tampa bay devil rays": "TB",
    "texas rangers": "TEX",
    "toronto blue jays": "TOR",
    "washington nationals": "WSH",
}


def normalize_mlb_team(value: object) -> str:
    """Normalize any MLB team full name or abbreviation to canonical FanDuel code.

    Handles trailing/leading whitespace, full franchise names (including
    ``Athletics`` / ``Oakland Athletics`` -> ``ATH``), and standard vendor aliases
    (``CHW`` -> ``CWS``, ``WAS`` -> ``WSH``, ``OAK`` -> ``ATH``, ``TBR`` -> ``TB``,
    ``SDP`` -> ``SD``, ``SFG`` -> ``SF``, ``KCR`` -> ``KC``, ``AZ`` -> ``ARI``).
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    cleaned = " ".join(str(value).strip().split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in ("nan", "none", "null"):
        return ""
    full_hit = MLB_FULL_NAME_MAP.get(low)
    if full_hit:
        return full_hit
    code = cleaned.upper()
    return MLB_TEAM_ALIASES.get(code, code)


def normalize_mlb_team_series(series: pd.Series) -> pd.Series:
    """Vectorized team normalization via :func:`normalize_mlb_team`."""
    return series.map(normalize_mlb_team)


def _strip_accents(text: str) -> str:
    """Convert accented characters to their ASCII equivalents.

    e.g. Acuña → Acuna, Tatís → Tatis, José → Jose
    """
    # NFD decomposes accented chars: ñ → n + combining tilde
    nfkd = unicodedata.normalize("NFKD", text)
    # Strip combining marks (category 'Mn' = Mark, Nonspacing)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")


def canonicalize_series(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .apply(_strip_accents)
        .str.lower()
        .str.replace(_CANONICAL_PATTERN, "", regex=True)
        .str.replace(_SUFFIX_PATTERN, "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def canonicalize_string(value: str) -> str:
    return canonicalize_series(pd.Series([value])).iloc[0]


__all__ = [
    "MLB_FULL_NAME_MAP",
    "MLB_TEAM_ALIASES",
    "VALID_MLB_TEAMS",
    "canonicalize_series",
    "canonicalize_string",
    "normalize_mlb_team",
    "normalize_mlb_team_series",
]
