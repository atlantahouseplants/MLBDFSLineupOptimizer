"""Tests for Phase 4 doubleheader-safe (team, gamePk) 3-state starter gate and MLB weather status."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from slate_optimizer.ingestion.mlb_lineups_api import (
    apply_three_state_starter_gate,
    parse_mlb_schedule_payload,
)


def _doubleheader_schedule_payload() -> dict:
    # NYY@BOS Doubleheader:
    #   Game 1 (gamePk 1001): 1:05 PM ET (17:05Z) - afternoon game, POSTED (Player A starts, Player B benched)
    #   Game 2 (gamePk 1002): 7:10 PM ET (23:10Z) - main slate game, POSTED (Player B starts, Player A benched)
    # LAD@SD (gamePk 1003): 10:10 PM ET (02:10Z+1) - NOT YET POSTED (late West Coast)
    # PHI@NYM (gamePk 1004): 7:10 PM ET (23:10Z) - Rain Delay (YELLOW_DELAY)
    # CHC@STL (gamePk 1005): 7:15 PM ET (23:15Z) - Postponed (RED_PPD)
    def _lu(prefix: str, names: list[str]) -> list[dict]:
        return [{"id": 100 + i, "fullName": n} for i, n in enumerate(names)]

    g1_nyy = ["Player A", "Aaron Judge", "Juan Soto", "Gleyber Torres", "Anthony Rizzo", "Alex Verdugo", "Anthony Volpe", "Austin Wells", "Oswaldo Cabrera"]
    g2_nyy = ["Player B", "Aaron Judge", "Juan Soto", "Gleyber Torres", "Anthony Rizzo", "Alex Verdugo", "Anthony Volpe", "Austin Wells", "Oswaldo Cabrera"]
    bos_lu = [f"Bos Bat {i}" for i in range(1, 10)]

    return {
        "dates": [
            {
                "date": "2027-07-20",
                "games": [
                    {
                        "gamePk": 1001,
                        "gameDate": "2027-07-20T17:05:00Z",
                        "doubleHeader": "Y",
                        "gameNumber": 1,
                        "status": {"abstractGameState": "Final", "detailedState": "Final"},
                        "teams": {
                            "away": {"team": {"name": "New York Yankees"}, "probablePitcher": {"id": 901, "fullName": "Gerrit Cole"}},
                            "home": {"team": {"name": "Boston Red Sox"}, "probablePitcher": {"id": 902, "fullName": "Brayan Bello"}},
                        },
                        "lineups": {"awayPlayers": _lu("g1", g1_nyy), "homePlayers": _lu("b1", bos_lu)},
                    },
                    {
                        "gamePk": 1002,
                        "gameDate": "2027-07-20T23:10:00Z",
                        "doubleHeader": "Y",
                        "gameNumber": 2,
                        "status": {"abstractGameState": "Preview", "detailedState": "Pre-Game"},
                        "teams": {
                            "away": {"team": {"name": "New York Yankees"}, "probablePitcher": {"id": 903, "fullName": "Carlos Rodon"}},
                            "home": {"team": {"name": "Boston Red Sox"}, "probablePitcher": {"id": 904, "fullName": "Kutter Crawford"}},
                        },
                        "lineups": {"awayPlayers": _lu("g2", g2_nyy), "homePlayers": _lu("b2", bos_lu)},
                    },
                    {
                        "gamePk": 1003,
                        "gameDate": "2027-07-21T02:10:00Z",
                        "doubleHeader": "N",
                        "gameNumber": 1,
                        "status": {"abstractGameState": "Preview", "detailedState": "Scheduled"},
                        "teams": {
                            "away": {"team": {"name": "Los Angeles Dodgers"}, "probablePitcher": {"id": 905, "fullName": "Tyler Glasnow"}},
                            "home": {"team": {"name": "San Diego Padres"}, "probablePitcher": {"id": 906, "fullName": "Dylan Cease"}},
                        },
                        "lineups": {"awayPlayers": [], "homePlayers": []},
                    },
                    {
                        "gamePk": 1004,
                        "gameDate": "2027-07-20T23:10:00Z",
                        "doubleHeader": "N",
                        "gameNumber": 1,
                        "status": {"abstractGameState": "Preview", "detailedState": "Delayed Start: Rain", "reason": "Rain"},
                        "teams": {
                            "away": {"team": {"name": "Philadelphia Phillies"}, "probablePitcher": {"id": 907, "fullName": "Zack Wheeler"}},
                            "home": {"team": {"name": "New York Mets"}, "probablePitcher": {"id": 908, "fullName": "Sean Manaea"}},
                        },
                        "lineups": {"awayPlayers": [], "homePlayers": []},
                    },
                    {
                        "gamePk": 1005,
                        "gameDate": "2027-07-20T23:15:00Z",
                        "doubleHeader": "N",
                        "gameNumber": 1,
                        "status": {"abstractGameState": "Preview", "detailedState": "Postponed", "reason": "Inclement Weather"},
                        "teams": {
                            "away": {"team": {"name": "Chicago Cubs"}, "probablePitcher": {"id": 909, "fullName": "Shota Imanaga"}},
                            "home": {"team": {"name": "St. Louis Cardinals"}, "probablePitcher": {"id": 910, "fullName": "Sonny Gray"}},
                        },
                        "lineups": {"awayPlayers": [], "homePlayers": []},
                    },
                ],
            }
        ]
    }


def test_doubleheader_game1_never_leaks_into_main_slate_game2_and_three_states() -> None:
    payload = _doubleheader_schedule_payload()
    # Main slate locks at 7:05 PM ET (23:05Z) -> Game 1 (17:05Z) MUST be excluded!
    states = parse_mlb_schedule_payload(
        payload,
        slate_lock_utc=datetime(2027, 7, 20, 23, 5, tzinfo=timezone.utc),
    )
    pks = {s.game_pk for s in states}
    assert 1001 not in pks  # Afternoon Game 1 strictly filtered out!
    assert {1002, 1003, 1004, 1005} == pks

    players = pd.DataFrame(
        [
            {"fd_player_id": "NYY_A", "full_name": "Player A", "player_type": "batter", "team_code": "NYY", "opponent_code": "BOS", "game_pk": 1002},
            {"fd_player_id": "NYY_B", "full_name": "Player B", "player_type": "batter", "team_code": "NYY", "opponent_code": "BOS", "game_pk": 1002},
            {"fd_player_id": "NYY_P1", "full_name": "Gerrit Cole", "player_type": "pitcher", "team_code": "NYY", "opponent_code": "BOS", "game_pk": 1002},
            {"fd_player_id": "NYY_P2", "full_name": "Carlos Rodon", "player_type": "pitcher", "team_code": "NYY", "opponent_code": "BOS", "game_pk": 1002},
            {"fd_player_id": "LAD_1", "full_name": "Shohei Ohtani", "player_type": "batter", "team_code": "LAD", "opponent_code": "SD", "game_pk": 1003},
            {"fd_player_id": "PHI_SP", "full_name": "Zack Wheeler", "player_type": "pitcher", "team_code": "PHI", "opponent_code": "NYM", "game_pk": 1004},
            {"fd_player_id": "PHI_BAT", "full_name": "Bryce Harper", "player_type": "batter", "team_code": "PHI", "opponent_code": "NYM", "game_pk": 1004},
            {"fd_player_id": "CHC_BAT", "full_name": "Ian Happ", "player_type": "batter", "team_code": "CHC", "opponent_code": "STL", "game_pk": 1005},
        ]
    )

    gated, summary = apply_three_state_starter_gate(players, states)
    by_id = gated.set_index("fd_player_id")

    # Game 2 POSTED: Player B confirmed, Player A bench-excluded (Game 1 never leaked!)
    assert by_id.loc["NYY_B", "lineup_status"] == "POSTED"
    assert bool(by_id.loc["NYY_B", "is_confirmed_lineup"]) is True
    assert by_id.loc["NYY_B", "starter_tag"] == "CONFIRMED"
    assert int(by_id.loc["NYY_B", "batting_order_position"]) == 1

    assert by_id.loc["NYY_A", "lineup_status"] == "POSTED"
    assert bool(by_id.loc["NYY_A", "is_confirmed_lineup"]) is False
    assert by_id.loc["NYY_A", "starter_tag"] == "BENCH_EXCLUDED"

    # Game 2 SP Rodon confirmed; Game 1 SP Cole marked NON_PROBABLE_SP for Game 2
    assert by_id.loc["NYY_P2", "starter_tag"] == "CONFIRMED_SP"
    assert by_id.loc["NYY_P1", "starter_tag"] == "NON_PROBABLE_SP"

    # Late West Coast game NOT_YET_POSTED -> tagged UNCONFIRMED_LATE (eligible)
    assert by_id.loc["LAD_1", "lineup_status"] == "NOT_YET_POSTED"
    assert by_id.loc["LAD_1", "starter_tag"] == "UNCONFIRMED_LATE"

    # Rain delay (YELLOW_DELAY): SP hard-excluded, batter stays eligible tagged YELLOW_DELAY
    assert by_id.loc["PHI_SP", "weather_flag"] == "YELLOW_DELAY"
    assert bool(by_id.loc["PHI_SP", "weather_excluded"]) is True
    assert by_id.loc["PHI_BAT", "weather_flag"] == "YELLOW_DELAY"
    assert bool(by_id.loc["PHI_BAT", "weather_excluded"]) is False

    # Postponed (RED_PPD): hard-excluded
    assert by_id.loc["CHC_BAT", "weather_flag"] == "RED_PPD"
    assert bool(by_id.loc["CHC_BAT", "weather_excluded"]) is True
    assert summary["bench_excluded"] == 1
    assert summary["red_ppd_players"] == 1
    assert summary["yellow_delay_sp_excluded"] == 1

    # Verify KCR / CHW / WSN team-code normalization matches MLB Stats API KC / CWS / WSH
    from slate_optimizer.ingestion.mlb_lineups_api import _normalize_team
    assert _normalize_team("KCR") == "KC"
    assert _normalize_team("CHW") == "CWS"
    assert _normalize_team("WSN") == "WSH"
    assert _normalize_team("OAK") == "ATH"
