"""Live FanDuel Sportsbook MLB player prop fetcher & market-anchored projection builder.

Mirrors the proven NFL Vegas props pattern (``dfs-sim-engine/scripts/fetch_vegas_props.py``)
adapted natively for FanDuel MLB scoring:
  - Pitchers: strikeouts (3.0 pts/K), outs recorded (1.0 pt/out = 3.0 pts/IP)
  - Batters:  home runs (15.0 incremental FD pts), total bases (3.0 pts/TB via
              overdispersed negative-binomial inversion, var/mean ~ 2.4),
              hits+runs+RBIs (3.3 pts/unit), and hits (4.5 pts/hit fallback).

Key contract:
  1. Pure stat-for-stat market disagreement ``(market_stat_mean - bpp_stat_mean) * fd_pt_weight``:
     NEVER subtracts ``proj0`` from a TB/HRR fixed-intercept proxy, so high-walk /
     high-stolen-base batters are never penalized when the market agrees on their TB/HRR.
  2. Ownership (``proj_fd_ownership``) is NEVER touched by market prop anchoring.
  3. Prop lookups disambiguate by ``(canonical_name, team, role)`` when team is available,
     falling back cleanly to ``(canonical_name, "", role)`` when unambiguous.
  4. Position-centered adjustment removes systematic sportsbook vig/mean offset.
  5. Graceful degradation: when props are absent, offline, or unposted, callers seamlessly
     fall back to Vegas ``market_ratio`` team totals without raising.
"""
from __future__ import annotations

import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from slate_optimizer.ingestion.text_utils import canonicalize_series, canonicalize_string, normalize_mlb_team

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

# Empirical variance/mean ratio for MLB Total Bases (compound 1B/2B/3B/HR distribution)
TB_DISPERSION_VAR_OVER_MEAN: float = 2.4
# Mild overdispersion for H+R+RBI (a single HR adds 3+ to H+R+RBI)
HRR_DISPERSION_VAR_OVER_MEAN: float = 1.6

_LINK_NAME_RE = re.compile(
    r"\[([^\]]+)\]\((?:https?://fanduelapi\.com)?/props/mlb/",
    re.IGNORECASE,
)
_HEADSHOT_NAME_RE = re.compile(r"^(.*?)\s+headshot\b", re.IGNORECASE)
_TEAM_TOKEN_RE = re.compile(r"^[A-Za-z]{2,3}$")


@dataclass(frozen=True)
class PropLine:
    player_name: str
    canonical_name: str
    market: str
    open_line: float
    line: float
    fair_over_prob: float
    moves: int = 0
    team: str = ""


def poisson_mean_from_over(line_val: float, p_over: float, *, max_lam: float = 20.0) -> float:
    """Invert P(Poisson(lambda) > floor(line_val)) = p_over via bisection."""
    p = float(np.clip(p_over, 0.005, 0.995))
    k = max(0, int(math.floor(float(line_val))))
    lo, hi = 0.005, float(max_lam)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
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


def negbin_mean_from_over(
    line_val: float,
    p_over: float,
    *,
    dispersion: float = TB_DISPERSION_VAR_OVER_MEAN,
    max_mean: float = 12.0,
) -> float:
    """Invert P(NegBin(mean=mu, var=dispersion*mu) > floor(line_val)) = p_over via bisection.

    Parameterizes Negative Binomial with constant variance/mean ratio ``d = dispersion > 1``:
      - ``p = 1 / d``
      - ``n = mu / (d - 1)``
    So ``E[X] = mu`` and ``Var(X) = d * mu`` for every ``mu > 0``. Falls back to Poisson
    when ``dispersion <= 1.01``.
    """
    d = float(dispersion)
    if d <= 1.01:
        return poisson_mean_from_over(line_val, p_over, max_lam=max_mean)
    p_target = float(np.clip(p_over, 0.005, 0.995))
    k = max(0, int(math.floor(float(line_val))))
    nb_p = 1.0 / d
    denom = d - 1.0

    lo, hi = 0.005, float(max_mean)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        sf = float(nbinom.sf(k, mid / denom, nb_p))
        if sf < p_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _market_role(market: str) -> str:
    return "pitcher" if str(market).lower().startswith("pitcher_") else "batter"


def parse_prop_markdown_table(md_text: str, market: str) -> Dict[str, PropLine]:
    """Parse a fanduelapi.com markdown prop table into ``{canonical_name: PropLine}``.

    Handles both multi-column over/under tables (Open, Line, ..., Fair Over %, Moves)
    and yes/no milestone tables (e.g. To Hit a Home Run: line=0.5 + implied prob),
    extracting normalized team codes when present for player disambiguation.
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
        first_l = cols[0].lower()
        if first_l in ("player", "name"):
            header_map = {}
            for ci, cname_hdr in enumerate(cols):
                h_l = cname_hdr.lower().strip()
                if h_l == "team":
                    header_map["team"] = ci
                elif h_l == "open":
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

        team_code = ""
        if "team" in header_map and header_map["team"] < len(cols):
            raw_t = cols[header_map["team"]].strip()
            if _TEAM_TOKEN_RE.match(raw_t):
                team_code = normalize_mlb_team(raw_t)
        elif len(cols) > 1 and _TEAM_TOKEN_RE.match(cols[1].strip()):
            team_code = normalize_mlb_team(cols[1].strip())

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
                team=team_code,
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
    """Fetch all live FanDuel MLB prop markets into a normalized DataFrame."""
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
                        "team": pl.team,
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

    cols = ["player_name", "canonical_name", "team", "market", "open_line", "line", "fair_over_prob", "moves"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def load_mlb_props_csv(path: Path | str | None) -> pd.DataFrame:
    """Load a saved MLB props CSV (returns empty DataFrame if absent)."""
    cols = ["player_name", "canonical_name", "team", "market", "open_line", "line", "fair_over_prob", "moves"]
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
    if "team" not in df.columns:
        df["team"] = ""
    return df


class _DisambiguatedPropsIndex:
    """Lookup index keyed by ``(market, canonical_name, team, role)`` with clean teamless fallback."""

    def __init__(self, props_df: Optional[pd.DataFrame]) -> None:
        # exact: (market, cname, team, role) -> PropLine
        self._exact: Dict[Tuple[str, str, str, str], PropLine] = {}
        # fallback: (market, cname, role) -> list of PropLines (used only when unambiguous or team absent)
        self._by_name_role: Dict[Tuple[str, str, str], List[PropLine]] = {}
        if props_df is None or props_df.empty:
            return
        for rec in props_df.to_dict("records"):
            market = str(rec.get("market", "")).strip()
            cname = str(rec.get("canonical_name") or canonicalize_string(str(rec.get("player_name", ""))))
            if not market or not cname:
                continue
            raw_team = rec.get("team")
            if raw_team is None or (isinstance(raw_team, float) and np.isnan(raw_team)):
                raw_team = rec.get("team_code", "")
            norm_team = normalize_mlb_team(str(raw_team or "").strip()) if str(raw_team or "").strip() else ""
            role = _market_role(market)
            try:
                pl = PropLine(
                    player_name=str(rec.get("player_name", "")),
                    canonical_name=cname,
                    market=market,
                    open_line=float(rec.get("open_line", rec.get("line", 0.0))),
                    line=float(rec.get("line", 0.0)),
                    fair_over_prob=float(rec.get("fair_over_prob", 0.5)),
                    moves=int(rec.get("moves", 0) or 0),
                    team=norm_team,
                )
            except (TypeError, ValueError):
                continue
            if norm_team:
                self._exact[(market, cname, norm_team, role)] = pl
            self._by_name_role.setdefault((market, cname, role), []).append(pl)

    def __bool__(self) -> bool:
        return bool(self._by_name_role)

    def get(self, market: str, cname: str, team: str, role: str) -> Optional[PropLine]:
        if _market_role(market) != role:
            return None
        if team:
            hit = self._exact.get((market, cname, team, role))
            if hit is not None:
                return hit
            # Fall back to teamless prop entries ONLY (never cross-match a prop tagged to a different team!)
            candidates = self._by_name_role.get((market, cname, role), [])
            teamless = [pl for pl in candidates if not pl.team]
            return teamless[0] if len(teamless) == 1 else None
        candidates = self._by_name_role.get((market, cname, role), [])
        # When player's team is absent, fall back cleanly only if unambiguous (1 team/entry)
        return candidates[0] if len(candidates) == 1 else None


def _opt_pos_float(df: pd.DataFrame, idx: object, col: str) -> Optional[float]:
    if col not in df.columns:
        return None
    val = pd.to_numeric(df.at[idx, col], errors="coerce")
    if pd.isna(val):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def apply_mlb_props_blend(
    players_df: pd.DataFrame,
    props_df: Optional[pd.DataFrame],
    *,
    base_proj_col: str = "proj_fd_mean",
    out_proj_col: str = "proj_market_anchored",
    prop_weight: float = 0.35,
    max_ratio_clip: float = 0.25,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Build position-centered market-anchored MLB projections via pure stat-for-stat disagreement.

    For each posted prop market, computes ``(market_stat_mean - bpp_stat_mean) * fd_pt_weight``:
      - ``pitcher_ks``:   ``(poisson_mean - bpp_strikeouts) * 3.0``
      - ``pitcher_outs``: ``(market_outs - bpp_innings * 3.0) * 1.0``
      - ``batter_hr``:    ``(poisson_hr_mean - bpp_hr_mean) * 15.0``
      - ``batter_tb``:    ``(negbin_tb_mean(d=2.4) - bpp_tb_mean) * 3.0``
      - ``batter_hrr``:   ``(negbin_hrr_mean(d=1.6) - bpp_hrr_mean) * 3.3``
      - ``batter_hits``:  ``(poisson_hit_mean - bpp_hit_mean) * 4.5`` (fallback when TB absent)

    Never subtracts ``proj0`` from a TB/HRR fixed-intercept proxy, so high-walk / high-SB
    batters are never penalized. ``proj_fd_ownership`` is strictly untouched.
    """
    df = players_df.copy()
    base = pd.to_numeric(df.get(base_proj_col), errors="coerce").fillna(0.0)
    df[out_proj_col] = base.copy()

    if props_df is None or props_df.empty:
        return df, {"matched_pitchers": 0, "matched_batters": 0, "total_matched": 0}

    index = _DisambiguatedPropsIndex(props_df)
    if not index:
        return df, {"matched_pitchers": 0, "matched_batters": 0, "total_matched": 0}

    cnames = canonicalize_series(df.get("full_name", pd.Series("", index=df.index)))
    roles = df.get("player_type", pd.Series("batter", index=df.index)).astype(str).str.lower().str.strip()
    if "team_code" in df.columns:
        teams = df["team_code"].fillna("").astype(str).map(lambda x: normalize_mlb_team(x) if x.strip() else "")
    elif "team" in df.columns:
        teams = df["team"].fillna("").astype(str).map(lambda x: normalize_mlb_team(x) if x.strip() else "")
    else:
        teams = pd.Series("", index=df.index)

    raw_vegas_fpts = pd.Series(np.nan, index=df.index, dtype=float)
    matched_p = 0
    matched_b = 0

    for idx in df.index:
        proj0 = float(base.at[idx])
        if proj0 <= 0.1:
            continue
        cname = str(cnames.at[idx])
        role = "pitcher" if str(roles.at[idx]) == "pitcher" else "batter"
        tm = str(teams.at[idx])

        if role == "pitcher":
            k_pl = index.get("pitcher_ks", cname, tm, "pitcher")
            out_pl = index.get("pitcher_outs", cname, tm, "pitcher")
            if k_pl is None and out_pl is None:
                continue
            delta_pts = 0.0
            n_terms = 0
            bpp_k = _opt_pos_float(df, idx, "bpp_strikeouts")
            bpp_ip = _opt_pos_float(df, idx, "bpp_innings")
            if k_pl is not None and bpp_k is not None:
                k_market = poisson_mean_from_over(k_pl.line, k_pl.fair_over_prob, max_lam=18.0)
                delta_pts += 3.0 * (k_market - bpp_k)
                n_terms += 1
            if out_pl is not None and bpp_ip is not None:
                outs_market = max(3.0, out_pl.line + (out_pl.fair_over_prob - 0.5) * 2.5)
                delta_pts += 1.0 * (outs_market - bpp_ip * 3.0)
                n_terms += 1
            if n_terms > 0:
                raw_vegas_fpts.at[idx] = max(1.0, proj0 + delta_pts)
                matched_p += 1
        else:
            hr_pl = index.get("batter_hr", cname, tm, "batter")
            tb_pl = index.get("batter_tb", cname, tm, "batter")
            hit_pl = index.get("batter_hits", cname, tm, "batter")
            hrr_pl = index.get("batter_hrr", cname, tm, "batter")
            if hr_pl is None and tb_pl is None and hit_pl is None and hrr_pl is None:
                continue

            bpp_hr_prob = _opt_pos_float(df, idx, "bpp_home_run_probability")
            bpp_hit_prob = _opt_pos_float(df, idx, "bpp_hit_probability")
            bpp_hr_explicit = _opt_pos_float(df, idx, "bpp_home_runs")
            bpp_tb_explicit = _opt_pos_float(df, idx, "bpp_total_bases") or _opt_pos_float(df, idx, "bpp_tb")
            bpp_runs = _opt_pos_float(df, idx, "bpp_runs")
            bpp_rbis = _opt_pos_float(df, idx, "bpp_rbis")
            bpp_hits_explicit = _opt_pos_float(df, idx, "bpp_hits")
            bpp_hrr_explicit = _opt_pos_float(df, idx, "bpp_hrr")

            bpp_hr_mean = (
                bpp_hr_explicit
                if bpp_hr_explicit is not None
                else (-math.log(max(1e-4, 1.0 - min(0.95, bpp_hr_prob))) if bpp_hr_prob is not None else None)
            )
            bpp_hit_mean = (
                bpp_hits_explicit
                if bpp_hits_explicit is not None
                else (-math.log(max(1e-4, 1.0 - min(0.95, bpp_hit_prob))) if bpp_hit_prob is not None else None)
            )

            # Pure stat-for-stat market disagreements (never comparing TB/HRR proxies against proj0!)
            delta_terms: List[float] = []

            if hr_pl is not None and bpp_hr_mean is not None:
                hr_mean_mkt = poisson_mean_from_over(0.5, hr_pl.fair_over_prob, max_lam=2.5)
                delta_terms.append(15.0 * (hr_mean_mkt - bpp_hr_mean))

            if tb_pl is not None:
                bpp_tb_mean = bpp_tb_explicit
                if bpp_tb_mean is None and bpp_hit_mean is not None:
                    hr_m = bpp_hr_mean if bpp_hr_mean is not None else 0.10 * bpp_hit_mean
                    non_hr_hits = max(0.0, bpp_hit_mean - hr_m)
                    bpp_tb_mean = 4.0 * hr_m + 1.28 * non_hr_hits
                if bpp_tb_mean is not None:
                    tb_mean_mkt = negbin_mean_from_over(
                        tb_pl.line, tb_pl.fair_over_prob, dispersion=TB_DISPERSION_VAR_OVER_MEAN, max_mean=10.0
                    )
                    delta_terms.append(3.0 * (tb_mean_mkt - bpp_tb_mean))

            if hrr_pl is not None:
                bpp_hrr_mean = bpp_hrr_explicit
                if bpp_hrr_mean is None and bpp_hit_mean is not None and bpp_runs is not None:
                    rbi_est = bpp_rbis if bpp_rbis is not None else (0.95 * bpp_runs)
                    bpp_hrr_mean = bpp_hit_mean + bpp_runs + rbi_est
                if bpp_hrr_mean is not None:
                    hrr_mean_mkt = negbin_mean_from_over(
                        hrr_pl.line, hrr_pl.fair_over_prob, dispersion=HRR_DISPERSION_VAR_OVER_MEAN, max_mean=12.0
                    )
                    delta_terms.append(3.3 * (hrr_mean_mkt - bpp_hrr_mean))

            if hit_pl is not None and tb_pl is None and bpp_hit_mean is not None:
                hit_mean_mkt = poisson_mean_from_over(hit_pl.line, hit_pl.fair_over_prob, max_lam=5.0)
                delta_terms.append(4.5 * (hit_mean_mkt - bpp_hit_mean))

            if delta_terms:
                avg_delta = float(np.mean(delta_terms))
                raw_vegas_fpts.at[idx] = max(0.5, proj0 + avg_delta)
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
    "HRR_DISPERSION_VAR_OVER_MEAN",
    "MLB_PROP_MARKETS",
    "PropLine",
    "TB_DISPERSION_VAR_OVER_MEAN",
    "apply_mlb_props_blend",
    "fetch_market_markdown",
    "fetch_mlb_props_frame",
    "load_mlb_props_csv",
    "negbin_mean_from_over",
    "parse_prop_markdown_table",
    "poisson_mean_from_over",
]
