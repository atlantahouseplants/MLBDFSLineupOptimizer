"""Tests for Phase 2 live FanDuel MLB sportsbook props parser and market-anchored blend."""
from __future__ import annotations

import urllib.error

import numpy as np
import pandas as pd
from scipy.stats import poisson

from slate_optimizer.ingestion import mlb_props_api as mpa


SAMPLE_OU_MD = """
# Pitcher Strikeouts
| Player | Team | Open | Line | Over | Under | Fair Over % | Moves |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Tarik Skubal](https://fanduelapi.com/props/mlb/players/tarik-skubal) | DET | 7.5 | 7.5 | -130 | +105 | 55.2% | 2 |
| [Paul Skenes](/props/mlb/players/paul-skenes) | PIT | 6.5 | 7.5 | +110 | -140 | 45.0% | 1 |
"""

SAMPLE_HR_MD = """
# To Hit a Home Run
| Player | Team | Odds | Fair Over % |
| --- | --- | --- | --- |
| [Aaron Judge](/props/mlb/players/aaron-judge) | NYY | +220 | 28.5% |
| Shohei Ohtani headshot | LAD | +240 | 26.0% |
"""


def test_poisson_mean_from_over_matches_exact_scipy_sf() -> None:
    for line_val, p_over in ((0.5, 0.28), (1.5, 0.42), (6.5, 0.55), (7.5, 0.48)):
        lam = mpa.poisson_mean_from_over(line_val, p_over)
        implied = float(poisson.sf(int(line_val), lam))
        assert abs(implied - p_over) < 1e-4


def test_parse_prop_markdown_tables_ou_and_milestone() -> None:
    ks = mpa.parse_prop_markdown_table(SAMPLE_OU_MD, "pitcher_ks")
    assert "tarik skubal" in ks
    assert "paul skenes" in ks
    assert abs(ks["tarik skubal"].line - 7.5) < 1e-9
    assert abs(ks["tarik skubal"].fair_over_prob - 0.552) < 1e-6
    assert ks["tarik skubal"].moves == 2

    hrs = mpa.parse_prop_markdown_table(SAMPLE_HR_MD, "batter_hr")
    assert "aaron judge" in hrs
    assert "shohei ohtani" in hrs
    assert abs(hrs["aaron judge"].line - 0.5) < 1e-9
    assert abs(hrs["aaron judge"].fair_over_prob - 0.285) < 1e-6

    # 5-column milestone table with trailing Moves column must keep line=0.5 (not Moves=3!)
    hr_5col_md = """
    | Player | Team | Odds | Fair Over % | Moves |
    | --- | --- | --- | --- | --- |
    | [Aaron Judge](/props/mlb/players/aaron-judge) | NYY | +220 | 28.5% | 3 |
    """
    hrs5 = mpa.parse_prop_markdown_table(hr_5col_md, "batter_hr")
    assert abs(hrs5["aaron judge"].line - 0.5) < 1e-9
    assert hrs5["aaron judge"].moves == 3

    # 7-column O/U table (without Moves) must read Line=7.5 (not Open=6.5!)
    ou_7col_md = """
    | Player | Team | Open | Line | Over | Under | Fair Over % |
    | --- | --- | --- | --- | --- | --- | --- |
    | [Paul Skenes](/props/mlb/players/paul-skenes) | PIT | 6.5 | 7.5 | +110 | -140 | 45.0% |
    """
    ks7 = mpa.parse_prop_markdown_table(ou_7col_md, "pitcher_ks")
    assert abs(ks7["paul skenes"].open_line - 6.5) < 1e-9
    assert abs(ks7["paul skenes"].line - 7.5) < 1e-9
    assert abs(ks7["paul skenes"].fair_over_prob - 0.45) < 1e-6


def test_apply_mlb_props_blend_preserves_ownership_and_falls_back_gracefully() -> None:
    players = pd.DataFrame(
        [
            {
                "fd_player_id": "p1",
                "full_name": "Tarik Skubal",
                "player_type": "pitcher",
                "proj_fd_mean": 40.0,
                "proj_fd_ownership": 0.24,
                "bpp_strikeouts": 6.5,
                "bpp_innings": 6.0,
            },
            {
                "fd_player_id": "p2",
                "full_name": "Unposted Pitcher",
                "player_type": "pitcher",
                "proj_fd_mean": 30.0,
                "proj_fd_ownership": 0.11,
                "bpp_strikeouts": 5.0,
                "bpp_innings": 5.5,
            },
            {
                "fd_player_id": "b1",
                "full_name": "Aaron Judge",
                "player_type": "batter",
                "proj_fd_mean": 14.0,
                "proj_fd_ownership": 0.19,
                "bpp_home_run_probability": 0.18,
                "bpp_hit_probability": 0.68,
            },
            {
                "fd_player_id": "b2",
                "full_name": "Unposted Batter",
                "player_type": "batter",
                "proj_fd_mean": 9.5,
                "proj_fd_ownership": 0.06,
                "bpp_home_run_probability": 0.07,
                "bpp_hit_probability": 0.62,
            },
        ]
    )

    # Empty props fallback -> identical to base proj_fd_mean, zero exceptions
    fb_df, fb_stats = mpa.apply_mlb_props_blend(players, pd.DataFrame())
    assert fb_stats["total_matched"] == 0
    assert np.allclose(fb_df["proj_market_anchored"], players["proj_fd_mean"])
    assert np.allclose(fb_df["proj_fd_ownership"], players["proj_fd_ownership"])

    # Live props present -> matched players move toward higher market K / HR implied pts; ownership strictly untouched
    props_df = pd.DataFrame(
        [
            {"player_name": "Tarik Skubal", "canonical_name": "tarik skubal", "market": "pitcher_ks", "open_line": 7.5, "line": 7.5, "fair_over_prob": 0.56, "moves": 2},
            {"player_name": "Aaron Judge", "canonical_name": "aaron judge", "market": "batter_hr", "open_line": 0.5, "line": 0.5, "fair_over_prob": 0.30, "moves": 1},
        ]
    )
    out_df, stats = mpa.apply_mlb_props_blend(players, props_df)
    assert stats == {"matched_pitchers": 1, "matched_batters": 1, "total_matched": 2}
    # Ownership strictly untouched!
    assert np.allclose(out_df["proj_fd_ownership"], players["proj_fd_ownership"])
    # Matched players adjusted upward cleanly within clip bounds; unmatched stay exact baseline
    assert out_df.loc[0, "proj_market_anchored"] > 40.0
    assert out_df.loc[1, "proj_market_anchored"] == 30.0
    assert out_df.loc[2, "proj_market_anchored"] > 14.0
    assert out_df.loc[3, "proj_market_anchored"] == 9.5


def test_fetch_mlb_props_frame_offline_graceful_fallback(monkeypatch) -> None:
    def _boom(*_args, **_kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(mpa, "fetch_market_markdown", _boom)
    df = mpa.fetch_mlb_props_frame()
    assert isinstance(df, pd.DataFrame)
    assert df.empty
    assert {"player_name", "canonical_name", "market", "line", "fair_over_prob"}.issubset(df.columns)
