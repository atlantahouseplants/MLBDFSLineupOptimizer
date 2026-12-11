"""Sprint 1 Workstream 1 regression tests: normalization, Vegas API, game_pk, UTC start time, live ingest, stances/weather."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from portfolio_qc_mlb import validate_portfolio_csv
from run_mlb_slate import _ingest_live_bpp_slate, run_canonical_mlb_slate
from slate_optimizer.ingestion.ballparkpal import BallparkPalBundle, BallparkPalLoader
from slate_optimizer.ingestion.mlb_lineups_api import MLBGameLineupState, MLBLineupPlayer
from slate_optimizer.ingestion.preflight import PreflightError
from slate_optimizer.ingestion.slate_builder import (
    _collapse_duplicate_player_rows,
    build_player_dataset,
)
from slate_optimizer.ingestion.text_utils import normalize_mlb_team
from slate_optimizer.ingestion.vegas import implied_team_totals
from slate_optimizer.ingestion.vegas_api import parse_odds_api_events
from slate_optimizer.optimizer.dataset import build_optimizer_dataset, parse_bpp_game_time_to_utc
from slate_optimizer.optimizer.export import _lineup_to_row
from slate_optimizer.optimizer.pool_builder import _filter_eligible_pool
from slate_optimizer.optimizer.stances import (
    WeatherFlagRule,
    apply_stances_to_dataset,
    apply_weather_flags_to_dataset,
    load_stances_csv,
    load_weather_flags_csv,
)


def test_canonical_normalize_mlb_team_covers_all_aliases_and_whitespace() -> None:
    expected = {
        "CHW": "CWS",
        " chw ": "CWS",
        "CWS": "CWS",
        "WAS": "WSH",
        "WSN": "WSH",
        "OAK": "ATH",
        "Athletics": "ATH",
        "Oakland Athletics": "ATH",
        "TBR": "TB",
        " tb ": "TB",
        "SDP": "SD",
        "SFG": "SF",
        "KCR": "KC",
        "AZ": "ARI",
        "Arizona Diamondbacks": "ARI",
    }
    for raw, canon in expected.items():
        assert normalize_mlb_team(raw) == canon, f"Failed for {raw!r}"


def test_vegas_api_uses_pythagorean_filters_commence_and_averages_major_books() -> None:
    now_utc = datetime(2027, 5, 1, 18, 0, tzinfo=timezone.utc)  # 2:00 PM ET
    events = [
        # Already started (in-play) -> must be dropped
        {
            "commence_time": "2027-05-01T17:10:00Z",
            "away_team": "New York Yankees",
            "home_team": "Boston Red Sox",
            "bookmakers": [
                {
                    "key": "fanduel",
                    "markets": [
                        {"key": "totals", "outcomes": [{"name": "Over", "point": 2.5}]},
                        {"key": "h2h", "outcomes": [{"name": "New York Yankees", "price": -500}, {"name": "Boston Red Sox", "price": 380}]},
                    ],
                }
            ],
        },
        # Tomorrow's game (May 2 ET) -> must be dropped when slate_date=2027-05-01
        {
            "commence_time": "2027-05-02T17:10:00Z",
            "away_team": "Athletics",
            "home_team": "Seattle Mariners",
            "bookmakers": [
                {
                    "key": "fanduel",
                    "markets": [
                        {"key": "totals", "outcomes": [{"name": "Over", "point": 7.5}]},
                        {"key": "h2h", "outcomes": [{"name": "Athletics", "price": 150}, {"name": "Seattle Mariners", "price": -180}]},
                    ],
                }
            ],
        },
        # Valid upcoming May 1 ET game with noisy book[0] + major books (FanDuel + Pinnacle)
        {
            "commence_time": "2027-05-01T23:10:00Z",  # 7:10 PM ET
            "away_team": "Athletics",
            "home_team": "Los Angeles Dodgers",
            "bookmakers": [
                # Fringe book[0] with stale outlier line -> should be ignored when preferred books exist
                {
                    "key": "fringe_book",
                    "markets": [
                        {"key": "totals", "outcomes": [{"name": "Over", "point": 12.0}]},
                        {"key": "h2h", "outcomes": [{"name": "Athletics", "price": 100}, {"name": "Los Angeles Dodgers", "price": -100}]},
                    ],
                },
                {
                    "key": "fanduel",
                    "markets": [
                        {"key": "totals", "outcomes": [{"name": "Over", "point": 8.5}]},
                        {"key": "h2h", "outcomes": [{"name": "Athletics", "price": 220}, {"name": "Los Angeles Dodgers", "price": -260}]},
                    ],
                },
                {
                    "key": "pinnacle",
                    "markets": [
                        {"key": "totals", "outcomes": [{"name": "Over", "point": 9.5}]},
                        {"key": "h2h", "outcomes": [{"name": "Athletics", "price": 200}, {"name": "Los Angeles Dodgers", "price": -240}]},
                    ],
                },
            ],
        },
    ]

    vegas = parse_odds_api_events(events, slate_date="2027-05-01", now_utc=now_utc)
    assert len(vegas.games) == 1
    row = vegas.games.iloc[0]
    assert row["game_code"] == "ATH@LAD"
    assert row["away_team"] == "ATH"
    assert row["home_team"] == "LAD"
    # Average of FanDuel (8.5) and Pinnacle (9.5) = 9.0 (NOT fringe_book 12.0)
    assert float(row["total"]) == pytest.approx(9.0, abs=1e-6)
    # Pythagorean implied totals != naive total * prob
    exp_away, exp_home = implied_team_totals(9.0, float(row["away_prob"]))
    assert float(row["away_implied_total"]) == pytest.approx(exp_away, abs=1e-6)
    assert float(row["home_implied_total"]) == pytest.approx(exp_home, abs=1e-6)
    assert abs(float(row["home_implied_total"]) - 9.0 * float(row["home_prob"])) > 0.35


def test_collapse_duplicates_never_averages_id_columns_and_filters_active_slate() -> None:
    df = pd.DataFrame(
        [
            {"canonical_name": "aaron judge", "team_code": "NYY", "game_pk": 745100, "player_id": 592450, "points_fd": 12.0},
            {"canonical_name": "aaron judge", "team_code": "NYY", "game_pk": 745102, "player_id": 592450, "points_fd": 14.0},
        ]
    )
    collapsed = _collapse_duplicate_player_rows(df)
    assert len(collapsed) == 1
    assert int(collapsed.loc[0, "game_pk"]) == 745100  # NOT 745101 mean!
    assert int(collapsed.loc[0, "player_id"]) == 592450
    assert float(collapsed.loc[0, "points_fd"]) == pytest.approx(13.0)

    # Doubleheader game-window disambiguation: FD has 7:05PM game, BPP has 1:05PM + 7:05PM
    bundle = BallparkPalBundle(
        batters=pd.DataFrame(
            [
                {"full_name": "Aaron Judge", "team": "NYY", "opponent": "BOS", "game_pk": 745100, "game_time": "1:05", "points_fd": 10.0},
                {"full_name": "Aaron Judge", "team": "NYY", "opponent": "BOS", "game_pk": 745101, "game_time": "7:05", "points_fd": 15.0},
            ]
        ),
        pitchers=pd.DataFrame(
            [{"full_name": "Gerrit Cole", "team": "NYY", "opponent": "BOS", "game_pk": 745101, "game_time": "7:05", "points_fd": 38.0}]
        ),
        games=pd.DataFrame(),
        teams=pd.DataFrame(),
    )
    fd_players = pd.DataFrame(
        [
            {"fd_player_id": "B1", "full_name": "Aaron Judge", "first_name": "Aaron", "last_name": "Judge", "position": "OF", "team": "NYY", "opponent": "BOS", "game": "NYY@BOS 5/01 7:05PM", "salary": 4700},
            {"fd_player_id": "P1", "full_name": "Gerrit Cole", "first_name": "Gerrit", "last_name": "Cole", "position": "P", "team": "NYY", "opponent": "BOS", "game": "NYY@BOS 5/01 7:05PM", "salary": 10200},
        ]
    )
    combined, _ = build_player_dataset(bundle, fd_players)
    judge = combined[combined["fd_player_id"] == "B1"].iloc[0]
    assert int(judge["bpp_game_pk"]) == 745101
    assert float(judge["bpp_points_fd"]) == pytest.approx(15.0)


def test_bpp_ampm_to_utc_game_pk_propagation_and_latest_start_util() -> None:
    # 12:15 PM ET (noon) vs 10:10 PM ET (West Coast) on 2027-05-01 (EDT = UTC-4)
    ts_noon = parse_bpp_game_time_to_utc("2027-05-01", "12:15")
    ts_west = parse_bpp_game_time_to_utc("2027-05-01", "10:10")
    assert ts_noon == pd.Timestamp("2027-05-01T16:15:00Z")
    assert ts_west == pd.Timestamp("2027-05-02T02:10:00Z")
    assert ts_west > ts_noon

    players = pd.DataFrame(
        [
            {"fd_player_id": "P1", "full_name": "Ace P", "position": "P", "roster_position": "P", "player_type": "pitcher", "team": "NYY", "opponent": "BOS", "salary": 10000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "C1", "full_name": "Noon C", "position": "C", "roster_position": "C/1B", "player_type": "batter", "team": "NYY", "opponent": "BOS", "salary": 3000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "2B1", "full_name": "Noon 2B", "position": "2B", "roster_position": "2B", "player_type": "batter", "team": "NYY", "opponent": "BOS", "salary": 3000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "3B1", "full_name": "Noon 3B", "position": "3B", "roster_position": "3B", "player_type": "batter", "team": "NYY", "opponent": "BOS", "salary": 3000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "SS1", "full_name": "Noon SS", "position": "SS", "roster_position": "SS", "player_type": "batter", "team": "NYY", "opponent": "BOS", "salary": 3000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "OF1", "full_name": "Noon OF1", "position": "OF", "roster_position": "OF", "player_type": "batter", "team": "LAD", "opponent": "SD", "salary": 3000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "OF2", "full_name": "Noon OF2", "position": "OF", "roster_position": "OF", "player_type": "batter", "team": "LAD", "opponent": "SD", "salary": 3000, "bpp_game_pk": 745901, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "OF3", "full_name": "Noon OF3", "position": "OF", "roster_position": "OF", "player_type": "batter", "team": "LAD", "opponent": "SD", "salary": 3000, "bpp_game_pk": 0, "bpp_game_date": "2027-05-01", "bpp_game_time": "12:15"},
            {"fd_player_id": "OF4_WEST", "full_name": "West Coast OF", "position": "OF", "roster_position": "OF", "player_type": "batter", "team": "LAD", "opponent": "SD", "salary": 3200, "bpp_game_pk": 745999, "bpp_game_date": "2027-05-01", "bpp_game_time": "10:10"},
        ]
    )
    projs = pd.DataFrame([{"fd_player_id": pid, "proj_fd_mean": 12.0} for pid in players["fd_player_id"]])
    ds = build_optimizer_dataset(players, projs)

    # Non-zero game_pk propagated; 0 becomes pd.NA (never 0)
    assert int(ds.loc[ds["fd_player_id"] == "OF4_WEST", "game_pk"].iloc[0]) == 745999
    assert pd.isna(ds.loc[ds["fd_player_id"] == "OF3", "game_pk"].iloc[0])

    # game_start_utc persisted as ISO-8601 UTC and 10:10 PM West Coast occupies UTIL over 12:15 PM noon hitters
    assert ds.loc[ds["fd_player_id"] == "OF4_WEST", "game_start_utc"].iloc[0] == "2027-05-02T02:10:00Z"
    assert ds.loc[ds["fd_player_id"] == "OF1", "game_start_utc"].iloc[0] == "2027-05-01T16:15:00Z"
    row_slots = _lineup_to_row(ds, enforce_latest_util=True)
    assert row_slots[8] == "OF4_WEST"


def test_non_probable_sp_hard_excluded_in_pool_builder_and_qc(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"fd_player_id": "P_OK", "full_name": "Good Starter", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "NYY", "opponent_code": "BOS", "salary": 9500, "proj_fd_mean": 38.0, "bpp_innings": 6.0, "starter_tag": "CONFIRMED_SP"},
            {"fd_player_id": "P_BAD", "full_name": "Scratched Starter", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "PHI", "opponent_code": "NYM", "salary": 9200, "proj_fd_mean": 37.0, "bpp_innings": 6.0, "starter_tag": "NON_PROBABLE_SP"},
            {"fd_player_id": "C1", "full_name": "H1", "player_type": "batter", "position": "C", "roster_position": "C/1B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "2B1", "full_name": "H2", "player_type": "batter", "position": "2B", "roster_position": "2B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "3B1", "full_name": "H3", "player_type": "batter", "position": "3B", "roster_position": "3B", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "SS1", "full_name": "H4", "player_type": "batter", "position": "SS", "roster_position": "SS", "team_code": "NYY", "opponent_code": "BOS", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF1", "full_name": "H5", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF2", "full_name": "H6", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF3", "full_name": "H7", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF4", "full_name": "H8", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
        ]
    )
    elig, counts = _filter_eligible_pool(df)
    assert counts["non_probable_sp"] == 1
    assert "P_BAD" not in set(elig["fd_player_id"])

    upload = tmp_path / "bad_sp.csv"
    upload.write_text(
        "P,C/1B,2B,3B,SS,OF,OF,OF,UTIL\nP_BAD,C1,2B1,3B1,SS1,OF1,OF2,OF3,OF4\n",
        encoding="utf-8",
    )
    rep = validate_portfolio_csv(upload, players_df=df)
    assert not rep.passed
    assert any("NON_PROBABLE_SP" in v for v in rep.hard_violations)


def test_weather_flag_unknown_team_raises_and_stances_disambiguate_team_pos_alias_and_qc_fail(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"fd_player_id": "P_WS", "full_name": "Will Smith", "player_type": "pitcher", "position": "P", "roster_position": "P", "team_code": "KC", "opponent_code": "CWS", "salary": 9000, "proj_fd_mean": 36.0, "bpp_innings": 6.0},
            {"fd_player_id": "C_WS", "full_name": "Will Smith", "player_type": "batter", "position": "C", "roster_position": "C/1B", "team_code": "LAD", "opponent_code": "SD", "salary": 3400, "proj_fd_mean": 11.0},
            {"fd_player_id": "B_BOB", "full_name": "Robert Witt", "player_type": "batter", "position": "SS", "roster_position": "SS", "team_code": "KC", "opponent_code": "CWS", "salary": 4200, "proj_fd_mean": 13.0},
            {"fd_player_id": "2B1", "full_name": "H2", "player_type": "batter", "position": "2B", "roster_position": "2B", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "3B1", "full_name": "H3", "player_type": "batter", "position": "3B", "roster_position": "3B", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF1", "full_name": "H5", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF2", "full_name": "H6", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "KC", "opponent_code": "CWS", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF3", "full_name": "H7", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "KC", "opponent_code": "CWS", "salary": 3000, "proj_fd_mean": 10.0},
            {"fd_player_id": "OF4", "full_name": "H8", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "KC", "opponent_code": "CWS", "salary": 3000, "proj_fd_mean": 10.0},
        ]
    )

    # Weather flag alias CHW@KCR normalizes cleanly to CWS@KC
    wf_ok = tmp_path / "wf_ok.csv"
    wf_ok.write_text("Game,Flag,Reason\nCHW@KCR,YELLOW_DELAY,Storm\n", encoding="utf-8")
    df_w, wsum = apply_weather_flags_to_dataset(df, load_weather_flags_csv(wf_ok))
    assert wsum["yellow_delay_sp_excluded"] == 1
    assert bool(df_w.loc[df_w["fd_player_id"] == "P_WS", "weather_excluded"].iloc[0]) is True

    # Unknown team code raises ValueError (no partial-game fallback)
    with pytest.raises(ValueError, match="unrecognized|unmatched"):
        apply_weather_flags_to_dataset(df, [WeatherFlagRule(game="CHX@KC", teams=("CHX", "KC"), flag="RED_PPD")])

    # Wrong opponent pair on slate raises ValueError (refuses partial-game exclusion)
    with pytest.raises(ValueError, match="partial-game|full slate matchup"):
        apply_weather_flags_to_dataset(df, [WeatherFlagRule(game="KC@LAD", teams=("KC", "LAD"), flag="RED_PPD")])

    # Optional Team & Pos columns disambiguate Will Smith (LAD C vs KC P) + alias resolution
    stances_csv = tmp_path / "stances.csv"
    stances_csv.write_text(
        "\n".join(
            [
                "Name,MinPct,MaxPct,Reason,Team,Pos",
                "Will Smith,50%,100%,Dodgers C core,LAD,C",
                "Bobby Witt,0,0,Alias ban,KCR,SS",
            ]
        ),
        encoding="utf-8",
    )
    alias_map = {"bobby witt": "robert witt"}
    rules = load_stances_csv(stances_csv, alias_map=alias_map)
    df_s, matched, unmatched = apply_stances_to_dataset(df, rules, alias_map=alias_map)
    assert unmatched == []
    assert set(matched.keys()) == {"C_WS", "B_BOB"}
    assert bool(df_s.loc[df_s["fd_player_id"] == "P_WS", "stance_banned"].iloc[0]) is False
    assert float(df_s.loc[df_s["fd_player_id"] == "C_WS", "stance_min_exposure"].iloc[0]) == pytest.approx(0.50)

    # QC hard-fails on unmatched stances unless allow_unmatched_stances=True, and enforces MinPct floors
    upload = tmp_path / "lineups.csv"
    upload.write_text(
        "\n".join(
            [
                "P,C/1B,2B,3B,SS,OF,OF,OF,UTIL",
                "P_WS,C_WS,2B1,3B1,B_BOB,OF1,OF2,OF3,OF4",
            ]
        ),
        encoding="utf-8",
    )
    unmatched_csv = tmp_path / "stances_unmatched.csv"
    unmatched_csv.write_text("Name,MinPct,MaxPct,Reason\nGhost Player,0,20,Typo\n", encoding="utf-8")
    rep_fail = validate_portfolio_csv(upload, players_df=df, stances_csv=unmatched_csv)
    assert not rep_fail.passed
    assert any("Unmatched stances" in v for v in rep_fail.hard_violations)

    rep_allow = validate_portfolio_csv(upload, players_df=df, stances_csv=unmatched_csv, allow_unmatched_stances=True)
    assert rep_allow.passed
    assert any("Unmatched stances" in w for w in rep_allow.warnings)

    # MinPct floor violation check (2 entries, C_WS appears in 0 -> violates 50% floor; test with a 2-row CSV)
    df2 = pd.concat(
        [
            df,
            pd.DataFrame([{"fd_player_id": "1B_ALT", "full_name": "Alt First", "player_type": "batter", "position": "1B", "roster_position": "C/1B", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0}]),
        ],
        ignore_index=True,
    )
    min_csv = tmp_path / "stances_min.csv"
    min_csv.write_text("Name,MinPct,MaxPct,Reason,Team,Pos\nWill Smith,80%,100%,Must play,LAD,C\n", encoding="utf-8")
    upload2 = tmp_path / "lineups_min.csv"
    upload2.write_text(
        "\n".join(
            [
                "P,C/1B,2B,3B,SS,OF,OF,OF,UTIL",
                "P_WS,1B_ALT,2B1,3B1,B_BOB,OF1,OF2,OF3,OF4",
            ]
        ),
        encoding="utf-8",
    )
    # 1 entry with 0% usage vs 80% floor (tol = 1.0 -> need 2+ entries to exceed 1/N tol)
    upload3 = tmp_path / "lineups_min3.csv"
    df3 = pd.concat(
        [
            df2,
            pd.DataFrame([{"fd_player_id": "OF_ALT", "full_name": "Alt OF", "player_type": "batter", "position": "OF", "roster_position": "OF", "team_code": "LAD", "opponent_code": "SD", "salary": 3000, "proj_fd_mean": 10.0}]),
        ],
        ignore_index=True,
    )
    upload3.write_text(
        "\n".join(
            [
                "P,C/1B,2B,3B,SS,OF,OF,OF,UTIL",
                "P_WS,1B_ALT,2B1,3B1,B_BOB,OF1,OF2,OF3,OF4",
                "P_WS,1B_ALT,2B1,3B1,B_BOB,OF1,OF2,OF3,OF_ALT",
                "P_WS,1B_ALT,2B1,3B1,B_BOB,OF1,OF2,OF4,OF_ALT",
            ]
        ),
        encoding="utf-8",
    )
    rep_min = validate_portfolio_csv(upload3, players_df=df3, stances_csv=min_csv)
    assert not rep_min.passed
    assert any("MinPct floor violated" in v for v in rep_min.hard_violations)


def test_live_bpp_ingest_date_pinned_vegas_preflight_separation_and_starter_gate(tmp_path: Path) -> None:
    slate_date = "2027-05-01"
    bpp_dir = tmp_path / "bpp"
    bpp_dir.mkdir()

    # Create a stale unpinned Excel file that must NEVER be loaded by load_date_pinned_bundle
    (bpp_dir / "BallparkPal_Batters (99).xlsx").write_bytes(b"not-a-valid-date-pinned-file")
    with pytest.raises(FileNotFoundError, match="refusing newest-mtime fallback"):
        BallparkPalLoader(bpp_dir).load_date_pinned_bundle(slate_date)

    # Write date-pinned BPP CSVs + Vegas lines CSV (strongly higher Vegas total for NYY -> moves market_anchored != raw_bpp)
    pd.DataFrame(
        [
            {"GamePk": 745201, "GameDate": slate_date, "GameTime": "7:05", "FullName": "Aaron Judge", "LastName": "Judge", "Team": "NYY", "Opponent": "BOS", "Side": "H", "PointsFD": 14.0, "HomeRunProbability": 0.25, "HitProbability": 0.68},
            {"GamePk": 745201, "GameDate": slate_date, "GameTime": "7:05", "FullName": "Rafael Devers", "LastName": "Devers", "Team": "BOS", "Opponent": "NYY", "Side": "A", "PointsFD": 12.0, "HomeRunProbability": 0.20, "HitProbability": 0.65},
        ]
    ).to_csv(bpp_dir / f"bpp_batters_{slate_date}.csv", index=False)
    pd.DataFrame(
        [
            {"GamePk": 745201, "GameDate": slate_date, "GameTime": "7:05", "FullName": "Gerrit Cole", "LastName": "Cole", "Team": "NYY", "Opponent": "BOS", "Side": "H", "PointsFD": 40.0, "Innings": 6.2, "Strikeouts": 7.5},
            {"GamePk": 745201, "GameDate": slate_date, "GameTime": "7:05", "FullName": "Wrong Starter", "LastName": "Starter", "Team": "NYY", "Opponent": "BOS", "Side": "H", "PointsFD": 30.0, "Innings": 5.5, "Strikeouts": 5.0},
        ]
    ).to_csv(bpp_dir / f"bpp_pitchers_{slate_date}.csv", index=False)
    pd.DataFrame(
        [
            {"GamePk": 745201, "GameDate": slate_date, "AwayTeam": "BOS", "HomeTeam": "NYY", "RunsAway": 4.0, "RunsHome": 4.2},
        ]
    ).to_csv(bpp_dir / f"bpp_games_{slate_date}.csv", index=False)
    pd.DataFrame(
        [
            {"GamePk": 745201, "GameDate": slate_date, "Team": "NYY", "Opponent": "BOS", "Runs": 4.2},
            {"GamePk": 745201, "GameDate": slate_date, "Team": "BOS", "Opponent": "NYY", "Runs": 4.0},
        ]
    ).to_csv(bpp_dir / f"bpp_teams_{slate_date}.csv", index=False)
    pd.DataFrame(
        [
            {"game": "BOS@NYY", "total": 11.0, "home_ml": -180, "away_ml": 155},
        ]
    ).to_csv(bpp_dir / f"vegas_lines_{slate_date}.csv", index=False)

    # FanDuel CSV matching date + all required positions so preflight passes
    fd_csv = tmp_path / f"FanDuel-MLB-{slate_date}-999999-players-list.csv"
    fd_rows = [
        {"Id": "P1", "Position": "P", "Roster Position": "P", "First Name": "Gerrit", "Last Name": "Cole", "Nickname": "Gerrit Cole", "Salary": 10000, "Game": "BOS@NYY", "Team": "NYY", "Opponent": "BOS", "Injury Indicator": "", "Probable Pitcher": "Yes"},
        {"Id": "P2", "Position": "P", "Roster Position": "P", "First Name": "Wrong", "Last Name": "Starter", "Nickname": "Wrong Starter", "Salary": 8000, "Game": "BOS@NYY", "Team": "NYY", "Opponent": "BOS", "Injury Indicator": "", "Probable Pitcher": "Yes"},
        {"Id": "B1", "Position": "OF", "Roster Position": "OF/UTIL", "First Name": "Aaron", "Last Name": "Judge", "Nickname": "Aaron Judge", "Salary": 4500, "Game": "BOS@NYY", "Team": "NYY", "Opponent": "BOS", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B2", "Position": "3B", "Roster Position": "3B/UTIL", "First Name": "Rafael", "Last Name": "Devers", "Nickname": "Rafael Devers", "Salary": 4000, "Game": "BOS@NYY", "Team": "BOS", "Opponent": "NYY", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B3", "Position": "C", "Roster Position": "C/1B/UTIL", "First Name": "A", "Last Name": "Catcher", "Nickname": "A Catcher", "Salary": 2500, "Game": "BOS@NYY", "Team": "NYY", "Opponent": "BOS", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B4", "Position": "2B", "Roster Position": "2B/UTIL", "First Name": "B", "Last Name": "Second", "Nickname": "B Second", "Salary": 2500, "Game": "BOS@NYY", "Team": "NYY", "Opponent": "BOS", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B5", "Position": "SS", "Roster Position": "SS/UTIL", "First Name": "C", "Last Name": "Short", "Nickname": "C Short", "Salary": 2500, "Game": "BOS@NYY", "Team": "NYY", "Opponent": "BOS", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B6", "Position": "OF", "Roster Position": "OF/UTIL", "First Name": "D", "Last Name": "Out1", "Nickname": "D Out1", "Salary": 2500, "Game": "BOS@NYY", "Team": "BOS", "Opponent": "NYY", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B7", "Position": "OF", "Roster Position": "OF/UTIL", "First Name": "E", "Last Name": "Out2", "Nickname": "E Out2", "Salary": 2500, "Game": "BOS@NYY", "Team": "BOS", "Opponent": "NYY", "Injury Indicator": "", "Probable Pitcher": ""},
        {"Id": "B8", "Position": "OF", "Roster Position": "OF/UTIL", "First Name": "F", "Last Name": "Out3", "Nickname": "F Out3", "Salary": 2500, "Game": "BOS@NYY", "Team": "BOS", "Opponent": "NYY", "Injury Indicator": "", "Probable Pitcher": ""},
    ]
    pd.DataFrame(fd_rows).to_csv(fd_csv, index=False)

    # Stale FD filename must be blocked by preflight
    stale_fd = tmp_path / "FanDuel-MLB-2027-04-28-999999-players-list.csv"
    pd.DataFrame(fd_rows).to_csv(stale_fd, index=False)
    with pytest.raises(PreflightError):
        _ingest_live_bpp_slate(bpp_dir, slate_date, stale_fd, None, skip_live_lineups=True)

    # Inject live lineup state naming Gerrit Cole as probable starter (Wrong Starter -> NON_PROBABLE_SP)
    state = MLBGameLineupState(
        game_pk=745201,
        game_date_utc="2027-05-01T23:05:00Z",
        start_minutes_et=19 * 60 + 5,
        away_team="BOS",
        home_team="NYY",
        abstract_state="Preview",
        detailed_state="Scheduled",
        weather_flag="GREEN",
        home_status="POSTED",
        home_pitcher=MLBLineupPlayer(0, 543037, "Gerrit Cole", "gerrit cole"),
        home_lineup=[MLBLineupPlayer(2, 592450, "Aaron Judge", "aaron judge")],
    )
    ds, _, meta = _ingest_live_bpp_slate(
        bpp_dir,
        slate_date,
        fd_csv,
        None,
        lineup_states=[state],
    )
    assert meta["vegas_games"] == 1
    assert meta["preflight_ok"] is True

    judge = ds[ds["fd_player_id"] == "B1"].iloc[0]
    assert int(judge["game_pk"]) == 745201
    assert judge["game_start_utc"] == "2027-05-01T23:05:00Z"
    # Raw BPP (14.0) is cleanly separated from Vegas market-anchored (>14.0 because Vegas NYY total >> BPP 4.2)
    assert float(judge["proj_fd_mean"]) == pytest.approx(14.0, abs=1e-4)
    assert float(judge["proj_raw_bpp"]) == pytest.approx(14.0, abs=1e-4)
    assert float(judge["proj_market_anchored"]) > float(judge["proj_raw_bpp"]) + 0.5

    # Starter gate tagged Gerrit Cole CONFIRMED_SP and Wrong Starter NON_PROBABLE_SP
    assert ds.loc[ds["fd_player_id"] == "P1", "starter_tag"].iloc[0] == "CONFIRMED_SP"
    assert ds.loc[ds["fd_player_id"] == "P2", "starter_tag"].iloc[0] == "NON_PROBABLE_SP"
