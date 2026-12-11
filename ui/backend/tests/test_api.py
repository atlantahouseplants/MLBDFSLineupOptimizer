"""Comprehensive Phase 5 tests for MLB DFS 2027 Command Center FastAPI backend."""
from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.backend.app.config import UIConfig
from ui.backend.app.copilot import GEMINI_ENDPOINT, GEMINI_MODEL_ID, answer_copilot_query
from ui.backend.app.main import create_app
from ui.backend.app.sweat_room import build_sweat_room_payload, filter_schedule_to_slate_game_pks


def _build_synthetic_slate(tmp_path: Path, *, corrupt_alignment: bool = False) -> UIConfig:
    out_dir = tmp_path / "output"
    exp_dir = tmp_path / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "slates.db"

    # Build a clean 2-game legal MLB player pool (4 pitchers, 24 batters across 4 teams)
    rows = []
    # 4 pitchers (2 per game, >= $6,500, >= 5.0 IP)
    pitcher_specs = [
        ("P1", "Ace One", "NYY", "BOS", 101, 10200, 38.0, 0.25, 6.0, "GREEN", "CONFIRMED"),
        ("P2", "Ace Two", "BOS", "NYY", 101, 9400, 34.0, 0.18, 5.8, "GREEN", "CONFIRMED"),
        ("P3", "Ace Three", "LAD", "SF", 102, 10500, 40.0, 0.28, 6.2, "GREEN", "CONFIRMED"),
        ("P4", "Ace Four", "SF", "LAD", 102, 8600, 31.0, 0.12, 5.2, "GREEN", "CONFIRMED"),
    ]
    for pid, nm, tm, opp, gpk, sal, proj, own, ip, wf, stag in pitcher_specs:
        rows.append(
            {
                "fd_player_id": pid,
                "full_name": nm,
                "player_type": "pitcher",
                "position": "P",
                "roster_position": "P",
                "team_code": tm,
                "opponent_code": opp,
                "game_pk": gpk,
                "salary": sal,
                "proj_fd_mean": proj,
                "proj_market_anchored": proj + 0.5,
                "proj_fd_ownership": own,
                "bpp_innings": ip,
                "weather_flag": wf,
                "starter_tag": stag,
                "lineup_status": "POSTED",
                "is_confirmed_lineup": True,
                "game_start_minutes": 1150 if gpk == 101 else 1330,
                "game_start_utc": "2026-07-20T23:10:00Z" if gpk == 101 else "2026-07-21T02:10:00Z",
                "mlb_id": 500000 + gpk * 10 + len(rows),
                "actual_fd_points": proj + 4.0,
            }
        )

    positions = ["C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B"]
    team_specs = [
        ("NYY", "BOS", 101, "GREEN", "CONFIRMED"),
        ("BOS", "NYY", 101, "YELLOW_DELAY", "CONFIRMED"),
        ("LAD", "SF", 102, "GREEN", "UNCONFIRMED_LATE"),
        ("SF", "LAD", 102, "GREEN", "CONFIRMED"),
    ]
    for tm, opp, gpk, wf, stag in team_specs:
        for i, pos in enumerate(positions, start=1):
            pid = f"{tm}_B{i}"
            rows.append(
                {
                    "fd_player_id": pid,
                    "full_name": f"{tm} Hitter {i}",
                    "player_type": "batter",
                    "position": pos.split("/")[0],
                    "roster_position": pos,
                    "team_code": tm,
                    "opponent_code": opp,
                    "game_pk": gpk,
                    "salary": 2800 + i * 100,
                    "proj_fd_mean": 9.5 + (i % 4) * 1.1,
                    "proj_market_anchored": 10.0 + (i % 4) * 1.1,
                    "proj_fd_ownership": 0.08 + (i % 3) * 0.03,
                    "bpp_innings": np.nan,
                    "weather_flag": wf,
                    "starter_tag": stag,
                    "lineup_status": "NOT_YET_POSTED" if stag == "UNCONFIRMED_LATE" else "POSTED",
                    "is_confirmed_lineup": stag != "UNCONFIRMED_LATE",
                    "game_start_minutes": 1150 if gpk == 101 else 1330,
                    "game_start_utc": "2026-07-20T23:10:00Z" if gpk == 101 else "2026-07-21T02:10:00Z",
                    "mlb_id": 600000 + gpk * 100 + len(rows),
                    "actual_fd_points": 12.0 + i,
                }
            )

    players_df = pd.DataFrame(rows)
    players_df.to_csv(out_dir / "players_2026-07-20.csv", index=False)

    # Build 20 legal unique candidate lineups (each has 1 P + 4 stack + 4 non-opposing batters, <= $35,000)
    pid_to_idx = {pid: i for i, pid in enumerate(players_df["fd_player_id"].tolist())}
    cand_rows = []
    cand_idx_list = []
    # Pairings: P1 (NYY vs BOS) with LAD/SF/NYY batters; P3 (LAD vs SF) with NYY/BOS/LAD batters
    pairings = [
        ("P1", "NYY", "LAD"),
        ("P1", "LAD", "NYY"),
        ("P2", "BOS", "LAD"),
        ("P2", "LAD", "BOS"),
        ("P3", "LAD", "NYY"),
        ("P3", "NYY", "LAD"),
        ("P4", "SF", "NYY"),
        ("P4", "NYY", "SF"),
    ]
    c_id = 0
    for p_id, st_a, st_b in pairings:
        for shift in (0, 1, 2):
            # Pick 4 from st_a (slots 1..4) and 4 from st_b (slots 5..8), rotating UTIL (slot 8)
            a_slots = [f"{st_a}_B1", f"{st_a}_B2", f"{st_a}_B3", f"{st_a}_B4"]
            b_slots = [f"{st_b}_B5", f"{st_b}_B6", f"{st_b}_B7", f"{st_b}_B8"]
            if shift == 1:
                a_slots[0], b_slots[3] = f"{st_a}_B8", f"{st_b}_B1"
            elif shift == 2:
                a_slots[1], b_slots[2] = f"{st_a}_B5", f"{st_b}_B2"
            # Assign exact legal FanDuel slots: P, C/1B, 2B, 3B, SS, OF1, OF2, OF3, UTIL
            # Guaranteed legal when using positions 1..8 across st_a (1-4) and st_b (5-8)
            if shift == 0:
                slots = [p_id, f"{st_a}_B1", f"{st_a}_B2", f"{st_a}_B3", f"{st_a}_B4", f"{st_b}_B5", f"{st_b}_B6", f"{st_b}_B7", f"{st_b}_B8"]
            elif shift == 1:
                slots = [p_id, f"{st_b}_B1", f"{st_a}_B2", f"{st_a}_B3", f"{st_a}_B4", f"{st_b}_B5", f"{st_b}_B6", f"{st_b}_B7", f"{st_a}_B8"]
            else:
                slots = [p_id, f"{st_a}_B1", f"{st_b}_B2", f"{st_a}_B3", f"{st_a}_B4", f"{st_a}_B5", f"{st_b}_B6", f"{st_b}_B7", f"{st_b}_B8"]
            lkey = "|".join(sorted(slots))
            if any(r["lineup_key"] == lkey for r in cand_rows):
                continue
            sal = sum(int(players_df.loc[pid_to_idx[s], "salary"]) for s in slots)
            if sal > 35000:
                continue
            from slate_optimizer.optimizer.export import _lineup_to_row

            ordered_slots = _lineup_to_row(
                players_df.iloc[[pid_to_idx[s] for s in slots]].copy(),
                enforce_latest_util=True,
            )
            proj = sum(float(players_df.loc[pid_to_idx[s], "proj_fd_mean"]) for s in ordered_slots)
            cand_idx_list.append([pid_to_idx[s] for s in ordered_slots])
            cand_rows.append(
                {
                    "cand_idx": c_id,
                    "lineup_key": lkey,
                    "P": ordered_slots[0],
                    "C/1B": ordered_slots[1],
                    "2B": ordered_slots[2],
                    "3B": ordered_slots[3],
                    "SS": ordered_slots[4],
                    "OF1": ordered_slots[5],
                    "OF2": ordered_slots[6],
                    "OF3": ordered_slots[7],
                    "UTIL": ordered_slots[8],
                    "salary": sal,
                    "proj_mean": round(proj, 2),
                    "pitcher_id": p_id,
                    "pitcher_name": str(players_df.loc[pid_to_idx[p_id], "full_name"]),
                    "primary_stack": f"{st_a}x4",
                    "win_pct": 0.05 + 0.01 * (c_id % 4),
                    "top1_pct": 1.2 + 0.2 * (c_id % 5),
                    "cash21_pct": 24.0,
                    "ev_quarter_150": 1.15 + 0.02 * (c_id % 6),
                    "oos_ev_quarter_150": 1.05 + 0.01 * (c_id % 5),
                }
            )
            c_id += 1

    pool_df = pd.DataFrame(cand_rows)
    pool_df.to_csv(out_dir / "pool_2026-07-20.csv", index=False)

    rng = np.random.default_rng(42)
    n_draws = 500
    n_c = len(pool_df)
    payout_q = rng.choice([0.0, 0.0, 0.0, 2.0, 5.0, 15.0], size=(n_draws, n_c)).astype(np.float32)

    sim_keys = pool_df["lineup_key"].astype(str).tolist()
    if corrupt_alignment:
        sim_keys[0] = "CORRUPTED|LINEUP|KEY"

    np.savez_compressed(
        out_dir / "sim_matrices_2026-07-20.npz",
        payout_quarter_150=payout_q,
        lineup_keys=np.array(sim_keys, dtype=str),
        cand_player_idx=np.array(cand_idx_list, dtype=np.int64),
        player_ids=np.array(players_df["fd_player_id"].astype(str).tolist(), dtype=str),
    )

    # Active grading portfolio (6 entries in quarter_150)
    g_rows = []
    for i in range(6):
        r = pool_df.iloc[i]
        g_rows.append(
            {
                "entry_id": str(900001 + i),
                "contest_id": "12345-999",
                "contest_name": "MLB $0.25 Quarter Arcade",
                "entry_fee": 0.25,
                "sleeve": "quarter_150",
                "P": r["P"],
                "C/1B": r["C/1B"],
                "2B": r["2B"],
                "3B": r["3B"],
                "SS": r["SS"],
                "OF1": r["OF1"],
                "OF2": r["OF2"],
                "OF3": r["OF3"],
                "UTIL": r["UTIL"],
                "salary": r["salary"],
                "proj_mean": r["proj_mean"],
                "oos_ev": r["oos_ev_quarter_150"],
                "pitcher_id": r["pitcher_id"],
                "pitcher_name": r["pitcher_name"],
                "primary_stack": r["primary_stack"],
            }
        )
    pd.DataFrame(g_rows).to_csv(out_dir / "fd_portfolio_for_grading_2026-07-20.csv", index=False)

    # Summary JSON & review markdown
    (out_dir / "slate_run_2026-07-20_summary.json").write_text(
        '{"slate_date": "2026-07-20", "n_games": 2, "slate_profile": "small_2_4", "pool": {"n_candidates": '
        + str(n_c)
        + '}, "export": {"filled_entries": 6}, "qc": {"passed": true}}',
        encoding="utf-8",
    )
    (out_dir / "mlb_review_2026-07-20.md").write_text("# Review 2026-07-20\nVerified grading review.\n", encoding="utf-8")

    # Minimal read-only slates.db for Mode 3 scoreboard
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE slate_results (id INTEGER PRIMARY KEY, slate_tag TEXT, date TEXT, contest_type TEXT, entry_fee REAL, num_entries INTEGER, winning_score REAL, cash_line REAL, created_at TEXT);
        CREATE TABLE lineup_results (id INTEGER PRIMARY KEY, date TEXT, lineup_id INTEGER, total_actual_points REAL, rank INTEGER, payout REAL, roi REAL, strategy_config_json TEXT, created_at TEXT);
        CREATE TABLE simulation_accuracy (id INTEGER PRIMARY KEY, date TEXT, metric_name TEXT, metric_value REAL, num_players INTEGER, created_at TEXT);
        CREATE TABLE ownership_history (id INTEGER PRIMARY KEY, date TEXT, fd_player_id TEXT, player_name TEXT, player_type TEXT, predicted_own REAL, actual_own REAL, features TEXT, created_at TEXT);
        INSERT INTO slate_results VALUES (1, '2026-07-20', '2026-07-20', 'quarter_150', 0.25, 6, 310.0, 140.0, '2026-07-21');
        INSERT INTO lineup_results VALUES (1, '2026-07-20', 1, 205.5, NULL, NULL, NULL, '{}', '2026-07-21');
        INSERT INTO simulation_accuracy VALUES (1, '2026-07-20', 'raw_bpp_rmse', 10.40, 28, '2026-07-21');
        INSERT INTO simulation_accuracy VALUES (2, '2026-07-20', 'market_anchored_rmse', 10.12, 28, '2026-07-21');
        INSERT INTO ownership_history VALUES (1, '2026-07-20', 'P1', 'Ace One', 'pitcher', 0.25, 0.23, '{}', '2026-07-21');
        """
    )
    conn.commit()
    conn.close()

    return UIConfig(
        repo_root=REPO_ROOT,
        output_dir=out_dir,
        exports_dir=exp_dir,
        data_dir=tmp_path,
        db_path=db_path,
        frontend_dist_dir=REPO_ROOT / "ui" / "frontend" / "dist",
    )


def test_strict_local_cors_no_wildcards(tmp_path: Path) -> None:
    cfg = _build_synthetic_slate(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    # Allowed local origins
    r_ok = client.options(
        "/api/health",
        headers={"Origin": "http://127.0.0.1:8766", "Access-Control-Request-Method": "GET"},
    )
    assert r_ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8766"

    r_lh = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:8766", "Access-Control-Request-Method": "GET"},
    )
    assert r_lh.headers.get("access-control-allow-origin") == "http://localhost:8766"

    # Arbitrary external origin MUST be rejected (never "*")
    r_bad = client.options(
        "/api/health",
        headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert r_bad.headers.get("access-control-allow-origin") is None
    assert "*" not in cfg.cors_origins


def test_pool_to_sim_alignment_hard_error_no_silent_fallback(tmp_path: Path) -> None:
    cfg = _build_synthetic_slate(tmp_path, corrupt_alignment=True)
    app = create_app(cfg)
    client = TestClient(app)

    res = client.get("/api/slate/2026-07-20")
    assert res.status_code == 200
    body = res.json()
    assert body["alignment_ok"] is False
    assert "mismatch" in (body["alignment_error"] or "").lower()
    assert body["has_rebalancer"] is False

    # Re-balance MUST return HTTP 409 Conflict instead of silently falling back
    reb = client.post(
        "/api/slate/2026-07-20/rebalance",
        json={"sleeve": "quarter_150", "max_pitcher_exposure": 0.4},
    )
    assert reb.status_code == 409


def test_rebalance_apply_revert_and_validated_export_strictly_to_exports(tmp_path: Path) -> None:
    cfg = _build_synthetic_slate(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    # Snapshot mtimes of output/ files to verify strictly read-only contract
    output_mtimes_before = {p.name: p.stat().st_mtime_ns for p in cfg.output_dir.iterdir()}

    # Preview re-balance banning pitcher P1
    reb = client.post(
        "/api/slate/2026-07-20/rebalance",
        json={
            "sleeve": "quarter_150",
            "b_mult": 2.0,
            "max_pitcher_exposure": 0.50,
            "max_batter_exposure": 0.60,
            "max_stack_exposure": 0.60,
            "min_uniques": 1,
            "oos_ev_floor": 0.80,
            "stance_max_pct": {"P1": 0.0},
        },
    )
    assert reb.status_code == 200
    rbody = reb.json()
    assert rbody["elapsed_ms"] < 2000.0
    assert rbody["has_pending_draft"] is True

    # Apply draft -> verify P1 is banned (0%)
    applied = client.post("/api/slate/2026-07-20/apply-draft?sleeve=quarter_150")
    assert applied.status_code == 200
    abody = applied.json()
    assert abody["has_applied_draft"] is True
    p1_row = next(p for p in abody["pitchers"] if p["fd_player_id"] == "P1")
    assert p1_row["port_pct"] == 0.0

    # Export validated FanDuel CSV -> writes to exports/ AND atomically syncs grading manifest (with .prev.csv backup)
    exp = client.post("/api/slate/2026-07-20/export", json={"tag": "test_ban"})
    assert exp.status_code == 200
    ebody = exp.json()
    assert ebody["qc_passed"] is True
    assert ebody["hard_violations"] == []
    assert ebody["grading_synced"] is True
    exported_file = Path(ebody["export_path"])
    assert exported_file.exists()
    assert exported_file.parent.resolve() == cfg.exports_dir.resolve()
    # Grading manifest synced with P1 banned and .prev.csv backup preserved
    prev_grading = cfg.output_dir / "fd_portfolio_for_grading_2026-07-20.prev.csv"
    assert prev_grading.exists()
    synced_gdf = pd.read_csv(cfg.output_dir / "fd_portfolio_for_grading_2026-07-20.csv")
    assert "P1" not in set(synced_gdf["P"].astype(str))

    # Revert draft clears in-memory override
    reverted = client.post("/api/slate/2026-07-20/revert-draft?sleeve=quarter_150")
    assert reverted.status_code == 200
    assert reverted.json()["has_applied_draft"] is False

    # Verify all non-grading output/ artifacts (summary, players, pool, sim_matrices, review) were NEVER mutated
    for fname, mtime_before in output_mtimes_before.items():
        if fname == "fd_portfolio_for_grading_2026-07-20.csv":
            continue
        assert (cfg.output_dir / fname).stat().st_mtime_ns == mtime_before


def test_stress_test_and_surgical_late_swap(tmp_path: Path) -> None:
    cfg = _build_synthetic_slate(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    st = client.post("/api/slate/2026-07-20/stress-test", json={"sleeve": "quarter_150", "shock_player_id": "P1"})
    assert st.status_code == 200
    scenarios = [s["scenario"] for s in st.json()["scenarios"]]
    assert "Base 4-Regime" in scenarios
    assert "Top Pitchers Bust" in scenarios
    assert any(s.startswith("Shock:") for s in scenarios)

    # Preview surgical late-swap with synthetic scratch (should NOT write to exports/)
    ls = client.post(
        "/api/slate/2026-07-20/late-swap-preview",
        json={"now_str": "19:20", "scratch_player_ids": ["LAD_B5"], "apply_export": False},
    )
    assert ls.status_code == 200
    lbody = ls.json()
    assert lbody["applied"] is False
    assert lbody["qc_passed"] is True
    assert list(cfg.exports_dir.glob("*lateswap*")) == []


def test_copilot_deterministic_zero_dollar_and_live_gemini_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _build_synthetic_slate(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    # Default mode is 100% deterministic $0 Python Copilot
    resp = client.post(
        "/api/slate/2026-07-20/copilot",
        json={"query": "Risk & weather exposure check", "sleeve": "quarter_150", "use_llm": False},
    )
    assert resp.status_code == 200
    cbody = resp.json()
    assert cbody["mode"] == "deterministic_python"
    assert "UNCONFIRMED_LATE" in cbody["answer"]
    assert "YELLOW_DELAY" in cbody["answer"]

    # Verify optional LLM mode uses live gemini-3.1-flash-lite + x-goog-api-key header (NEVER ?key= or gemini-2.5-*)
    assert GEMINI_MODEL_ID == "gemini-3.1-flash-lite"
    assert "gemini-2.5" not in GEMINI_ENDPOINT
    assert "?key=" not in GEMINI_ENDPOINT

    slate_payload = client.get("/api/slate/2026-07-20?sleeve=quarter_150").json()
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "- Verified synthesis bullet"}]}}]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("ui.backend.app.copilot.httpx.post", return_value=mock_resp) as m_post:
        out = answer_copilot_query("Audit portfolio", slate_payload, use_llm=True)
        assert out["mode"] == "gemini_llm"
        assert out["model"] == "gemini-3.1-flash-lite"
        call_args = m_post.call_args
        assert call_args.args[0] == GEMINI_ENDPOINT
        assert call_args.kwargs["headers"]["x-goog-api-key"] == "test-dummy-key"


def test_sweat_room_strict_gamepk_filter_never_leaks_offslate_games(tmp_path: Path) -> None:
    cfg = _build_synthetic_slate(tmp_path)
    fake_schedule = {
        "dates": [
            {
                "games": [
                    {
                        "gamePk": 101,
                        "status": {"abstractGameState": "Live", "detailedState": "In Progress"},
                        "linescore": {"currentInning": 4, "inningHalf": "Top", "outs": 1},
                        "teams": {
                            "away": {"team": {"abbreviation": "NYY"}, "score": 3},
                            "home": {"team": {"abbreviation": "BOS"}, "score": 1},
                        },
                        "boxscore": {"teams": {"away": {"players": {}}, "home": {"players": {}}}},
                    },
                    {
                        # Early afternoon off-slate game that MUST NEVER leak!
                        "gamePk": 999999,
                        "status": {"abstractGameState": "Final", "detailedState": "Final"},
                        "linescore": {"currentInning": 9, "inningHalf": "Bottom", "outs": 3},
                        "teams": {
                            "away": {"team": {"abbreviation": "CHC"}, "score": 9},
                            "home": {"team": {"abbreviation": "STL"}, "score": 2},
                        },
                        "boxscore": {"teams": {"away": {"players": {}}, "home": {"players": {}}}},
                    },
                ]
            }
        ]
    }
    filtered = filter_schedule_to_slate_game_pks(fake_schedule, {101, 102})
    assert [g["gamePk"] for g in filtered] == [101]

    from ui.backend.app.data_loader import load_slate_bundle

    bundle = load_slate_bundle("2026-07-20", cfg)
    payload = build_sweat_room_payload(
        bundle,
        bundle.grading_df,
        sleeve="quarter_150",
        replay_pct=None,
        fetch_live=True,
        schedule_fetcher=lambda _dt: fake_schedule,
    )
    assert payload["data_source"] == "mlb_stats_api_live"
    assert [g["game_pk"] for g in payload["games"]] == [101]
    assert all(g["game_pk"] != 999999 for g in payload["games"])


def test_season_scoreboard_readonly_db_and_review_viewer(tmp_path: Path) -> None:
    cfg = _build_synthetic_slate(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    res = client.get("/api/scoreboard")
    assert res.status_code == 200
    body = res.json()
    assert body["db_exists"] is True
    assert body["kpis"]["graded_slates"] == 1
    assert body["kpis"]["mean_raw_bpp_rmse"] == 10.4
    assert body["kpis"]["mean_market_rmse"] == 10.12
    assert body["kpis"]["ownership_refit_slates"] == 1
    assert body["kpis"]["ownership_refit_target"] == 10
    assert body["kpis"]["verified_net_pnl"] is None
    assert len(body["reviews"]) == 1
    assert "Verified grading review." in body["reviews"][0]["markdown"]


def test_bundle_cache_invalidation_top1_parity_disk_stances_sweat_fallback_and_dynamic_cors(tmp_path: Path) -> None:
    import json
    import os
    from ui.backend.app.config import build_cors_origins
    from ui.backend.app.data_loader import TOP_HIT_PAYOUT_MULT, load_slate_bundle

    # 1. Dynamic CORS derives origins from host/port and never emits wildcard
    origins = build_cors_origins(host="192.168.1.50", port=9001, extra_origins="*,http://myhost:9001")
    assert "http://127.0.0.1:9001" in origins
    assert "http://localhost:9001" in origins
    assert "http://192.168.1.50:9001" in origins
    assert "http://myhost:9001" in origins
    assert "*" not in origins

    cfg = _build_synthetic_slate(tmp_path)

    # Seed a disk stance ban on P2 in players_2026-07-20.csv and add template_csv in summary JSON
    p_path = cfg.output_dir / "players_2026-07-20.csv"
    pdf = pd.read_csv(p_path)
    pdf["stance_min_exposure"] = 0.0
    pdf["stance_max_exposure"] = 1.0
    pdf["stance_banned"] = False
    pdf.loc[pdf["fd_player_id"] == "P2", "stance_max_exposure"] = 0.0
    pdf.loc[pdf["fd_player_id"] == "P2", "stance_banned"] = True
    pdf.to_csv(p_path, index=False)

    # Populate a payout matrix with draws >= 25.0 so before/after top1_pct parity is non-trivial
    npz_path = cfg.output_dir / "sim_matrices_2026-07-20.npz"
    with np.load(npz_path, allow_pickle=False) as zf:
        pm_new = zf["payout_quarter_150"].copy()
        pm_new[:50, :] = 30.0  # 10% of 500 draws hit >= 25x (TOP_HIT_PAYOUT_MULT)
        pm_new[50:150, :] = 15.0  # between 10x and 25x (would diverge under old 10x vs 25x mismatch!)
        np.savez_compressed(
            npz_path,
            payout_quarter_150=pm_new,
            lineup_keys=zf["lineup_keys"],
            cand_player_idx=zf["cand_player_idx"],
            player_ids=zf["player_ids"],
        )

    app = create_app(cfg)
    client = TestClient(app)

    # 2. Bundle cache auto-invalidates when summary JSON mtime changes
    v1 = client.get("/api/slate/2026-07-20").json()
    assert v1["n_games"] == 2
    sum_path = cfg.output_dir / "slate_run_2026-07-20_summary.json"
    meta = json.loads(sum_path.read_text(encoding="utf-8"))
    meta["n_games"] = 4
    sum_path.write_text(json.dumps(meta), encoding="utf-8")
    # Bump mtime explicitly to avoid filesystem coarse timestamp granularity
    st = sum_path.stat()
    os.utime(sum_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    v2 = client.get("/api/slate/2026-07-20").json()
    assert v2["n_games"] == 4

    # 3. top1_pct parity (before == after == 10.0% at >=25x, NOT 30.0% at >=10x) AND disk stance P2 ban preserved even when UI sends {}!
    reb = client.post(
        "/api/slate/2026-07-20/rebalance",
        json={
            "sleeve": "quarter_150",
            "b_mult": 2.0,
            "max_pitcher_exposure": 0.50,
            "max_batter_exposure": 0.60,
            "max_stack_exposure": 0.60,
            "min_uniques": 1,
            "oos_ev_floor": 0.80,
            "stance_min_pct": {},
            "stance_max_pct": {},
        },
    )
    assert reb.status_code == 200
    rbody = reb.json()
    assert TOP_HIT_PAYOUT_MULT == 25.0
    assert rbody["before"]["top1_pct"] == pytest.approx(10.0, abs=0.1)
    assert rbody["after"]["top1_pct"] == pytest.approx(10.0, abs=0.1)
    assert rbody["diff"]["top1_pct"] == pytest.approx(0.0, abs=0.1)
    assert rbody["params"]["n_bans"] >= 1  # Disk P2 ban preserved!

    # 4. Sweat Room (away_team, home_team) fallback when game_pk is absent/0
    pdf_no_pk = pdf.copy()
    pdf_no_pk["game_pk"] = 0
    pdf_no_pk.to_csv(p_path, index=False)
    bundle_no_pk = load_slate_bundle("2026-07-20", cfg)
    fake_sched = {
        "dates": [
            {
                "games": [
                    {
                        "gamePk": 777001,
                        "status": {"abstractGameState": "Live", "detailedState": "In Progress"},
                        "linescore": {"currentInning": 3, "inningHalf": "Top", "outs": 1},
                        "teams": {
                            "away": {"team": {"abbreviation": "NYY"}, "score": 2},
                            "home": {"team": {"abbreviation": "BOS"}, "score": 1},
                        },
                        "boxscore": {"teams": {"away": {"players": {}}, "home": {"players": {}}}},
                    },
                    {
                        "gamePk": 777999,
                        "status": {"abstractGameState": "Final", "detailedState": "Final"},
                        "linescore": {"currentInning": 9, "inningHalf": "Bottom", "outs": 3},
                        "teams": {
                            "away": {"team": {"abbreviation": "CHC"}, "score": 5},
                            "home": {"team": {"abbreviation": "STL"}, "score": 1},
                        },
                        "boxscore": {"teams": {"away": {"players": {}}, "home": {"players": {}}}},
                    },
                ]
            }
        ]
    }
    sweat = build_sweat_room_payload(
        bundle_no_pk,
        bundle_no_pk.grading_df,
        sleeve="quarter_150",
        replay_pct=None,
        fetch_live=True,
        schedule_fetcher=lambda _dt: fake_sched,
    )
    assert sweat["data_source"] == "mlb_stats_api_live"
    assert [g["game_pk"] for g in sweat["games"]] == [777001]  # Matched NYY@BOS, excluded off-slate CHC@STL!


def test_small_slate_rebalancer_fills_single_contest_above_mme_cap_with_zero_stale_banned_rows(tmp_path: Path) -> None:
    """Verify small_2_4 slate rebalancer never leaves stale pre-rebalance rows when max_single_contest > max_mme_uniques."""
    from slate_optimizer.optimizer.slate_profiles import SLATE_SIZE_PROFILES, SlateSizeProfile
    from ui.backend.app.data_loader import load_slate_bundle
    from ui.backend.app.rebalancer import run_interactive_rebalance

    cfg = _build_synthetic_slate(tmp_path)
    bundle = load_slate_bundle("2026-07-20", cfg)
    # 6 entries in ONE contest ("12345-999"), pool has >= 18 candidates; patch small_2_4 max_mme_uniques=3 < 6
    small_prof = SLATE_SIZE_PROFILES["small_2_4"]
    tight_prof = SlateSizeProfile(
        **{**small_prof.__dict__, "max_mme_uniques": 3}
    )
    with patch("ui.backend.app.rebalancer.classify_slate_size", return_value=tight_prof):
        payload, draft_gdf = run_interactive_rebalance(
            bundle,
            bundle.grading_df,
            sleeve="quarter_150",
            b_mult=2.0,
            max_pitcher_exposure=0.80,
            max_batter_exposure=0.80,
            max_stack_exposure=0.80,
            min_uniques=1,
            oos_ev_floor=0.50,
            stance_max_pct={"P1": 0.0},
        )
    # Must select all 6 uniques to cover the single 6-entry contest (NOT truncate to 3 and leave 3 stale P1 rows!)
    assert payload["after"]["n_selected"] == 6
    assert "P1" not in set(draft_gdf["P"].astype(str))
    assert len(draft_gdf) == 6
    # Verify 0 intra-contest duplicate lineups
    sigs = [frozenset(draft_gdf.iloc[i][["P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL"]].astype(str)) for i in range(len(draft_gdf))]
    assert len(set(sigs)) == 6

    # Also verify multi-contest sleeve (2 contests x 3 entries = 6 total) DOES cap uniques at max_mme_uniques=3
    multi_gdf = bundle.grading_df.copy()
    multi_gdf.loc[multi_gdf.index >= 3, "contest_id"] = "12345-888"
    with patch("ui.backend.app.rebalancer.classify_slate_size", return_value=tight_prof):
        payload_m, draft_m = run_interactive_rebalance(
            bundle,
            multi_gdf,
            sleeve="quarter_150",
            b_mult=2.0,
            max_pitcher_exposure=0.80,
            max_batter_exposure=0.80,
            max_stack_exposure=0.80,
            min_uniques=1,
            oos_ev_floor=0.50,
            stance_max_pct={"P1": 0.0},
        )
    assert payload_m["after"]["n_selected"] == 3
    assert "P1" not in set(draft_m["P"].astype(str))
    assert len(draft_m) == 6


@pytest.mark.skipif(
    not (REPO_ROOT / "output" / "sim_matrices_2026-07-20.npz").exists(),
    reason="Real 2026-07-20 GPU sim matrices not yet generated in output/",
)
def test_real_300_entry_2500_pool_rebalancer_under_2s(tmp_path: Path) -> None:
    """Benchmark the Interactive Re-Balancer on the real 300-entry / 2,500-pool 2026-07-20 slate (<2s)."""
    iso_out = tmp_path / "output"
    iso_out.mkdir(parents=True, exist_ok=True)
    for fname in (
        "sim_matrices_2026-07-20.npz",
        "pool_2026-07-20.csv",
        "players_2026-07-20.csv",
        "slate_run_2026-07-20_summary.json",
    ):
        src_f = REPO_ROOT / "output" / fname
        if src_f.exists():
            (iso_out / fname).symlink_to(src_f)
    shutil.copy2(
        REPO_ROOT / "output" / "fd_portfolio_for_grading_2026-07-20.csv",
        iso_out / "fd_portfolio_for_grading_2026-07-20.csv",
    )

    cfg = UIConfig(
        repo_root=REPO_ROOT,
        output_dir=iso_out,
        exports_dir=tmp_path / "exports",
        data_dir=REPO_ROOT / "data",
        db_path=REPO_ROOT / "data" / "slates.db",
        frontend_dist_dir=REPO_ROOT / "ui" / "frontend" / "dist",
    )
    app = create_app(cfg)
    client = TestClient(app)

    view = client.get("/api/slate/2026-07-20")
    assert view.status_code == 200
    vbody = view.json()
    assert vbody["alignment_ok"] is True
    assert vbody["kpis"]["pool_size"] >= 2000

    sleeve = vbody["selected_sleeve"]
    reb = client.post(
        "/api/slate/2026-07-20/rebalance",
        json={
            "sleeve": sleeve,
            "b_mult": 2.0,
            "max_pitcher_exposure": 0.35,
            "max_batter_exposure": 0.40,
            "max_stack_exposure": 0.30,
            "min_uniques": 2,
            "oos_ev_floor": 0.85,
        },
    )
    assert reb.status_code == 200
    rbody = reb.json()
    assert rbody["elapsed_ms"] < 2000.0, f"Re-balancer took {rbody['elapsed_ms']}ms (>= 2000ms)"
    assert rbody["after"]["n_selected"] > 0

    # Validated export on the real 300-entry portfolio must pass QC with 0 violations
    exp = client.post("/api/slate/2026-07-20/export", json={"tag": "real_bench"})
    assert exp.status_code == 200
    assert exp.json()["qc_passed"] is True
    assert exp.json()["hard_violations"] == []
