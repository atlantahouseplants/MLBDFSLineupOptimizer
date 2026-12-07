"""Live FanDuel Sportsbook MLB player prop fetcher & market-anchored projection builder.

Mirrors the proven NFL Vegas props pattern (``dfs-sim-engine/scripts/fetch_vegas_props.py``)
adapted natively for FanDuel MLB scoring:
  - Pitchers: strikeouts (3 pts/K), outs recorded (1 pt/out = 3 pts/IP)
  - Batters:  home runs (12 pts), total bases (~3 pts/TB proxy), hits, hits+runs+RBIs

Key contract:
  1. Ownership (``proj_fd_ownership``) is NEVER touched by market prop anchoring.
  2. Position-centered adjustment removes systematic sportsbook vig/mean offset.
  3. Graceful degradation: when props are absent, offline, or unposted (e.g. historical
     2026 backtests or early-morning runs), callers seamlessly fall back to Vegas
     ``market_ratio`` team totals without raising.
"""
from __future__ import annotations

import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from slate_optimizer.ingestion.text_utils import canonicalize_series, canonicalize_string

BASE_MLB_PROPS_URL = "https://fanduelapi.com/props/mlb"

# Canonical market slugs on fanduelapi.com/props/mlb/markets/<slug>.md
MLB_PROP_MARKETS: Tuple[Tuple[str, str], ...] = (
    ("pitcher_ks", "pitcher-strikeouts"),
    ("pitcher_outs", "pitcher-outs"),
    ("batter_hr", "to-hit-a-home-run"),
    ("batter_tb", "batter-total-bases"),
    ("batter_hits", "batter-hits"),
    ("batter_hrr", "batter-hits-runs-rbis"),
)

_LINK_NAME_RE = re.compile(
    r"\[([^\]]+)\]\((?:https?://fanduelapi\.com)?/props/mlb/",
    re.IGNORECASE,
)
_HEADSHOT_NAME_RE = re.compile(r"^(.*?)\s+headshot\b", re.IGNORECASE)


@dataclass(frozen=True)
class PropLine:
    player_name: str
    canonical_name: str
    market: str
    open_line: float
    line: float
    fair_over_prob: float
    moves: int = 0


def poisson_mean_from_over(line_val: float, p_over: float, *, max_lam: float = 20.0) -> float:
    """Invert P(Poisson(lambda) > floor(line_val)) = p_over via bisection."""
    p = float(np.clip(p_over, 0.005, 0.995))
    k = max(0, int(math.floor(float(line_val))))
    lo, hi = 0.005, float(max_lam)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        # Compute Poisson CDF P(X <= k) stably
        term = math.exp(-mid)
        cdf = term
        for j in range(1, k + 1):
            term *= mid / j
            cdf += term
        if (1.0 - cdf) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def parse_prop_markdown_table(md_text: str, market: str) -> Dict[str, PropLine]:
    """Parse a fanduelapi.com markdown prop table into ``{canonical_name: PropLine}``.

    Handles both multi-column over/under tables (Open, Line, ..., Fair Over %, Moves)
    and yes/no milestone tables (e.g. To Hit a Home Run: line=0.5 + implied prob).
    """
    out: Dict[str, PropLine] = {}
    if not md_text:
        return out

    header_map: Dict[str, int] = {}

    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 4:
            continue
        # Detect and record header row column indices
        first_l = cols[0].lower()
        if first_l in ("player", "name"):
            header_map = {}
            for ci, cname_hdr in enumerate(cols):
                h_l = cname_hdr.lower().strip()
                if h_l == "open":
                    header_map["open"] = ci
                elif h_l == "line":
                    header_map["line"] = ci
                elif "fair" in h_l or "prob" in h_l or "implied" in h_l or h_l.endswith("%"):
                    header_map.setdefault("fair", ci)
                elif "move" in h_l:
                    header_map["moves"] = ci
            continue
        if first_l in ("---", "") or cols[1].startswith("-"):
            continue

        m = _LINK_NAME_RE.search(cols[0])
        if m:
            player_name = m.group(1).strip()
        else:
            m2 = _HEADSHOT_NAME_RE.match(cols[0])
            player_name = m2.group(1).strip() if m2 else cols[0].strip()

        cname = canonicalize_string(player_name)
        if not cname:
            continue

        try:
            if "fair" in header_map and header_map["fair"] < len(cols):
                fair_raw = cols[header_map["fair"]].replace("%", "").strip()
                if not fair_raw:
                    continue
                fair_over = float(fair_raw) / 100.0
                if "line" in header_map and header_map["line"] < len(cols):
                    line_v = float(cols[header_map["line"]].replace("\\", "").replace("+", "").strip())
                else:
                    line_v = 0.5
                if "open" in header_map and header_map["open"] < len(cols):
                    open_v = float(cols[header_map["open"]].replace("\\", "").replace("+", "").strip())
                else:
                    open_v = line_v
                moves = 0
                if "moves" in header_map and header_map["moves"] < len(cols):
                    mv_txt = cols[header_map["moves"]].strip()
                    if mv_txt.lstrip("-").isdigit():
                        moves = int(mv_txt)
            elif len(cols) >= 8 and cols[2] not in ("Open", "---") and not cols[2].startswith("-"):
                open_v = float(cols[2].replace("\\", "").replace("+", "").strip())
                line_v = float(cols[3].replace("\\", "").replace("+", "").strip())
                fair_raw = cols[6].replace("%", "").strip()
                fair_over = float(fair_raw) / 100.0 if fair_raw else 0.50
                moves = int(float(cols[7])) if cols[7].strip().lstrip("-").isdigit() else 0
            else:
                # Headerless compact fallback: collect stat lines strictly BEFORE the % column
                pct_val = None
                pct_idx = None
                num_vals_before_pct: List[float] = []
                for ci, col in enumerate(cols[1:], start=1):
                    cleaned = col.replace("\\", "").strip()
                    if cleaned.endswith("%"):
                        try:
                            pct_val = float(cleaned.rstrip("%")) / 100.0
                            pct_idx = ci
                            break
                        except ValueError:
                            pass
                    else:
                        try:
                            val_f = float(cleaned)
                            # Ignore American odds (+220, -115, etc.) when extracting stat lines
                            if not (cleaned.startswith(("+", "-")) and abs(val_f) >= 95.0):
                                num_vals_before_pct.append(val_f)
                        except ValueError:
                            pass
                if pct_val is None:
                    continue
                line_v = num_vals_before_pct[-1] if num_vals_before_pct else 0.5
                open_v = num_vals_before_pct[0] if len(num_vals_before_pct) >= 2 else line_v
                fair_over = pct_val
                moves = 0
                if pct_idx is not None and pct_idx + 1 < len(cols):
                    mv_txt = cols[pct_idx + 1].strip()
                    if mv_txt.lstrip("-").isdigit():
                        moves = int(mv_txt)

            if not (0.001 <= fair_over <= 0.999):
                continue
            out[cname] = PropLine(
                player_name=player_name,
                canonical_name=cname,
                market=market,
                open_line=open_v,
                line=line_v,
                fair_over_prob=fair_over,
                moves=moves,
            )
        except (ValueError, IndexError):
            continue
    return out


def fetch_market_markdown(slug: str, *, timeout: float = 15.0) -> str:
    """Fetch a single MLB prop market markdown page from fanduelapi.com."""
    url = f"{BASE_MLB_PROPS_URL}/markets/{slug}.md"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mlb-dfs-2027)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_mlb_props_frame(
    markets: Iterable[Tuple[str, str]] = MLB_PROP_MARKETS,
    *,
    timeout: float = 15.0,
) -> pd.DataFrame:
    """Fetch all live FanDuel MLB prop markets into a normalized DataFrame.

    Never raises on network/HTTP errors — returns an empty DataFrame with the expected
    schema when offline or before lines post.
    """
    rows: List[Dict[str, object]] = []
    for market_key, slug in markets:
        try:
            md = fetch_market_markdown(slug, timeout=timeout)
            parsed = parse_prop_markdown_table(md, market_key)
            for pl in parsed.values():
                rows.append(
                    {
                        "player_name": pl.player_name,
                        "canonical_name": pl.canonical_name,
                        "market": pl.market,
                        "open_line": pl.open_line,
                        "line": pl.line,
                        "fair_over_prob": pl.fair_over_prob,
                        "moves": pl.moves,
                    }
                )
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
        except Exception:
            continue

    cols = ["player_name", "canonical_name", "market", "open_line", "line", "fair_over_prob", "moves"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def load_mlb_props_csv(path: Path | str | None) -> pd.DataFrame:
    """Load a saved MLB props CSV (returns empty DataFrame if absent)."""
    cols = ["player_name", "canonical_name", "market", "open_line", "line", "fair_over_prob", "moves"]
    if path is None:
        return pd.DataFrame(columns=cols)
    target = Path(path)
    if not target.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(target)
    if df.empty:
        return pd.DataFrame(columns=cols)
    if "canonical_name" not in df.columns and "player_name" in df.columns:
        df["canonical_name"] = canonicalize_series(df["player_name"])
    return df


def _props_lookup(props_df: pd.DataFrame) -> Dict[str, Dict[str, PropLine]]:
    lookup: Dict[str, Dict[str, PropLine]] = {}
    if props_df is None or props_df.empty:
        return lookup
    for rec in props_df.to_dict("records"):
        market = str(rec.get("market", "")).strip()
        cname = str(rec.get("canonical_name") or canonicalize_string(str(rec.get("player_name", ""))))
        if not market or not cname:
            continue
        try:
            pl = PropLine(
                player_name=str(rec.get("player_name", "")),
                canonical_name=cname,
                market=market,
                open_line=float(rec.get("open_line", rec.get("line", 0.0))),
                line=float(rec.get("line", 0.0)),
                fair_over_prob=float(rec.get("fair_over_prob", 0.5)),
                moves=int(rec.get("moves", 0) or 0),
            )
            lookup.setdefault(market, {})[cname] = pl
        except (TypeError, ValueError):
            continue
    return lookup


def apply_mlb_props_blend(
    players_df: pd.DataFrame,
    props_df: Optional[pd.DataFrame],
    *,
    base_proj_col: str = "proj_fd_mean",
    out_proj_col: str = "proj_market_anchored",
    prop_weight: float = 0.35,
    max_ratio_clip: float = 0.25,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Build position-centered market-anchored MLB projections from sportsbook player props.

    When ``props_df`` is empty or a player has no posted props, ``out_proj_col`` retains
    the exact baseline ``base_proj_col`` (which already carries Vegas ``market_ratio``
    team-total anchoring). ``proj_fd_ownership`` is strictly untouched.
    """
    df = players_df.copy()
    base = pd.to_numeric(df.get(base_proj_col), errors="coerce").fillna(0.0)
    df[out_proj_col] = base.copy()

    if props_df is None or props_df.empty:
        return df, {"matched_pitchers": 0, "matched_batters": 0, "total_matched": 0}

    lookup = _props_lookup(props_df)
    if not lookup:
        return df, {"matched_pitchers": 0, "matched_batters": 0, "total_matched": 0}

    cnames = canonicalize_series(df.get("full_name", pd.Series("", index=df.index)))
    roles = df.get("player_type", pd.Series("batter", index=df.index)).astype(str).str.lower()

    raw_vegas_fpts = pd.Series(np.nan, index=df.index, dtype=float)
    matched_p = 0
    matched_b = 0

    ks_map = lookup.get("pitcher_ks", {})
    outs_map = lookup.get("pitcher_outs", {})
    hr_map = lookup.get("batter_hr", {})
    tb_map = lookup.get("batter_tb", {})
    hits_map = lookup.get("batter_hits", {})
    hrr_map = lookup.get("batter_hrr", {})

    for idx in df.index:
        proj0 = float(base.at[idx])
        if proj0 <= 0.1:
            continue
        cname = str(cnames.at[idx])
        role = str(roles.at[idx])

        if role == "pitcher":
            k_pl = ks_map.get(cname)
            out_pl = outs_map.get(cname)
            if k_pl is None and out_pl is None:
                continue
            # Anchor pitcher projection via delta in Ks (3 pts/K) and Outs (1 pt/out) vs BPP
            delta_pts = 0.0
            bpp_k = pd.to_numeric(df.at[idx, "bpp_strikeouts"], errors="coerce") if "bpp_strikeouts" in df.columns else np.nan
            bpp_ip = pd.to_numeric(df.at[idx, "bpp_innings"], errors="coerce") if "bpp_innings" in df.columns else np.nan
            if k_pl is not None and pd.notna(bpp_k) and float(bpp_k) > 0:
                k_market = poisson_mean_from_over(k_pl.line, k_pl.fair_over_prob, max_lam=18.0)
                delta_pts += 3.0 * (k_market - float(bpp_k))
            if out_pl is not None and pd.notna(bpp_ip) and float(bpp_ip) > 0:
                outs_market = max(3.0, out_pl.line + (out_pl.fair_over_prob - 0.5) * 2.5)
                delta_pts += 1.0 * (outs_market - float(bpp_ip) * 3.0)
            raw_vegas_fpts.at[idx] = max(1.0, proj0 + delta_pts)
            matched_p += 1
        else:
            hr_pl = hr_map.get(cname)
            tb_pl = tb_map.get(cname)
            hit_pl = hits_map.get(cname)
            hrr_pl = hrr_map.get(cname)
            if hr_pl is None and tb_pl is None and hit_pl is None and hrr_pl is None:
                continue

            # Translate market prop disagreements vs BPP into implied FD point deltas.
            delta_pts = 0.0
            weight_terms = 0
            bpp_hr = pd.to_numeric(df.at[idx, "bpp_home_run_probability"], errors="coerce") if "bpp_home_run_probability" in df.columns else np.nan
            bpp_hit = pd.to_numeric(df.at[idx, "bpp_hit_probability"], errors="coerce") if "bpp_hit_probability" in df.columns else np.nan

            if hr_pl is not None and pd.notna(bpp_hr) and float(bpp_hr) > 0:
                # 1 HR ~= 12 + ~3.2 run + ~1.8 RBI net over non-HR PA (~15.5 incremental FD pts)
                hr_mean_mkt = poisson_mean_from_over(0.5, hr_pl.fair_over_prob, max_lam=2.5)
                hr_mean_bpp = -math.log(max(1e-4, 1.0 - min(0.95, float(bpp_hr))))
                delta_pts += 15.0 * (hr_mean_mkt - hr_mean_bpp)
                weight_terms += 1

            if tb_pl is not None:
                tb_mean_mkt = poisson_mean_from_over(tb_pl.line, tb_pl.fair_over_prob, max_lam=8.0)
                # Typical FD points ~= 3.0 * TB + ~4.5 (walks/runs/RBIs/SBs); compare ratio via proj0
                tb_implied_fd = 3.25 * tb_mean_mkt + 3.8
                delta_pts += (tb_implied_fd - proj0) * 0.5
                weight_terms += 1

            if hrr_pl is not None:
                hrr_mean_mkt = poisson_mean_from_over(hrr_pl.line, hrr_pl.fair_over_prob, max_lam=10.0)
                # 1 H+R+RBI averages ~4.1 FD pts
                hrr_implied_fd = 4.1 * hrr_mean_mkt + 1.8
                delta_pts += (hrr_implied_fd - proj0) * 0.5
                weight_terms += 1

            if hit_pl is not None and tb_pl is None and pd.notna(bpp_hit) and float(bpp_hit) > 0:
                hit_mean_mkt = poisson_mean_from_over(hit_pl.line, hit_pl.fair_over_prob, max_lam=5.0)
                hit_mean_bpp = -math.log(max(1e-4, 1.0 - min(0.95, float(bpp_hit))))
                delta_pts += 5.0 * (hit_mean_mkt - hit_mean_bpp)
                weight_terms += 1

            if weight_terms > 0:
                raw_vegas_fpts.at[idx] = max(0.5, proj0 + delta_pts / max(1, weight_terms))
                matched_b += 1

    # Position-center market differences (zero systematic bias shift by role)
    w = float(np.clip(prop_weight, 0.0, 1.0))
    clip = abs(float(max_ratio_clip))
    for role_val in ("pitcher", "batter"):
        rmask = (roles == role_val) & raw_vegas_fpts.notna()
        if not rmask.any():
            continue
        diffs = raw_vegas_fpts.loc[rmask] - base.loc[rmask]
        bias = float(diffs.mean()) if len(diffs) >= 5 else 0.0
        centered = (raw_vegas_fpts.loc[rmask] - bias).clip(lower=0.5)
        blended = (1.0 - w) * base.loc[rmask] + w * centered
        lo = base.loc[rmask] * (1.0 - clip)
        hi = base.loc[rmask] * (1.0 + clip)
        df.loc[rmask, out_proj_col] = blended.clip(lower=lo, upper=hi)

    return df, {
        "matched_pitchers": matched_p,
        "matched_batters": matched_b,
        "total_matched": matched_p + matched_b,
    }


__all__ = [
    "BASE_MLB_PROPS_URL",
    "MLB_PROP_MARKETS",
    "PropLine",
    "apply_mlb_props_blend",
    "fetch_market_markdown",
    "fetch_mlb_props_frame",
    "load_mlb_props_csv",
    "parse_prop_markdown_table",
    "poisson_mean_from_over",
]
