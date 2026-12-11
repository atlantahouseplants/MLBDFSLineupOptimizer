"""Tests for Phase 4 1-command FanDuel contest & post-lock ownership ingestion."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ingest_fd_contest_export import ingest_fd_contest_export
from slate_optimizer.data.storage import SlateDatabase
from slate_optimizer.simulation.field_generator_fast import load_field_tier_profile


def _mock_players(n_teams: int = 4) -> pd.DataFrame:
    rows = []
    pos_cycle = ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]
    for t in range(n_teams):
        tm = f"T{t}"
        opp = f"T{t ^ 1}"
        rows.append(
            {
                "fd_player_id": f"P_{tm}",
                "full_name": f"Starter {chr(65 + t)}",
                "player_type": "pitcher",
                "team_code": tm,
                "opponent_code": opp,
                "position": "P",
                "salary": 8500 + t * 400,
                "proj_fd_mean": 32.0 + t * 2.5,
                "proj_fd_ownership": 0.25,
                "bpp_strikeouts": 6.0 + t * 0.5,
                "bpp_win_pct": 0.45 + t * 0.05,
                "is_confirmed_lineup": True,
            }
        )
        for bi, pos in enumerate(pos_cycle):
            rows.append(
                {
                    "fd_player_id": f"B_{tm}_{bi}",
                    "full_name": f"Hitter {chr(65 + t)}{chr(65 + bi)}",
                    "player_type": "batter",
                    "team_code": tm,
                    "opponent_code": opp,
                    "position": pos,
                    "salary": 2600 + (bi % 4) * 500,
                    "proj_fd_mean": 8.5 + (bi % 4) * 1.4,
                    "proj_fd_ownership": 0.25,
                    "bpp_home_run_probability": 0.08 + (bi % 3) * 0.04,
                    "batting_order_position": bi + 1,
                    "is_confirmed_lineup": True,
                }
            )
    return pd.DataFrame(rows)


def test_ingest_contest_csv_updates_field_profile_and_db_without_fallback_leakage(tmp_path: Path) -> None:
    players = _mock_players(n_teams=4)
    db_path = tmp_path / "slates.db"
    cfg_dir = tmp_path / "config"

    # Mock FanDuel contest standings CSV (Lineup column format like desktop FD export)
    contest_csv = tmp_path / "fd_contest.csv"
    lu1 = "P Starter A C/1B Hitter AA 2B Hitter AC 3B Hitter AD SS Hitter AE OF Hitter AF OF Hitter AG OF Hitter AH UTIL Hitter BA"
    lu2 = "P Starter B C/1B Hitter BA 2B Hitter BC 3B Hitter BD SS Hitter BE OF Hitter BF OF Hitter BG OF Hitter BH UTIL Hitter AA"
    pd.DataFrame(
        [
            {"Rank": 1, "EntryId": "1", "Lineup": lu1, "Points": 180.0},
            {"Rank": 2, "EntryId": "2", "Lineup": lu1, "Points": 180.0},  # duplicate entry
            {"Rank": 3, "EntryId": "3", "Lineup": lu2, "Points": 155.0},
        ]
    ).to_csv(contest_csv, index=False)

    res = ingest_fd_contest_export(
        "2027-07-20",
        players_df=players,
        contest_csv=contest_csv,
        tier="quarter_150",
        db_path=db_path,
        config_dir=cfg_dir,
        min_slates_for_refit=10,
    )
    assert res.ownership_rows_written == len(players)
    assert res.matched_actual_players >= 10
    assert res.field_profile_updated is True
    assert res.ownership_refit_triggered is False  # only 1 slate < 10

    # Verify config/field_profile_quarter_150.json loads cleanly via Phase 2 load_field_tier_profile!
    fp_path = cfg_dir / "field_profile_quarter_150.json"
    assert fp_path.exists()
    raw_fp = json.loads(fp_path.read_text(encoding="utf-8"))
    assert raw_fp["slates_observed"] == 1
    assert "stack_shape_distribution" in raw_fp
    assert "duplication_profile" in raw_fp
    prof = load_field_tier_profile("quarter_150", config_dir=cfg_dir)
    assert prof.tier == "quarter_150"

    # Test third-party post-lock ownership CSV with partial coverage: unmatched players MUST remain NULL in DB!
    own_csv = tmp_path / "postlock_own.csv"
    pd.DataFrame([{"Name": "Starter A", "Own%": "42.0%"}, {"Name": "Hitter AA", "Own%": "28.5%"}]).to_csv(own_csv, index=False)
    res2 = ingest_fd_contest_export(
        "2027-07-21",
        players_df=players,
        postlock_own_csv=own_csv,
        tier="quarter_150",
        db_path=db_path,
        config_dir=cfg_dir,
        min_slates_for_refit=10,
    )
    assert res2.matched_actual_players == 2
    db = SlateDatabase(db_path)
    h2 = db.fetch_ownership_history(start_date="2027-07-21", end_date="2027-07-21")
    db.close()
    non_null = h2[h2["actual_own"].notna()]
    assert len(non_null) == 2
    assert set(non_null["fd_player_id"].astype(str)) == {"P_T0", "B_T0_0"}


def test_auto_refit_triggers_at_10_slates_and_respects_mae_gate(tmp_path: Path) -> None:
    db_path = tmp_path / "slates_10.db"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    rng = np.random.default_rng(42)

    # Seed 10 synthetic slates where actual ownership strongly follows salary (opposite of weak prior weight)
    players = _mock_players(n_teams=8)  # 8 pitchers + 64 batters per slate -> >=60 rows over 10 slates
    last_res = None
    for day_i in range(1, 11):
        dt = f"2027-07-{day_i:02d}"
        own_csv = tmp_path / f"own_{dt}.csv"
        p_df = players.copy()
        p_df["salary"] = p_df["salary"] + rng.integers(-300, 300, size=len(p_df))
        # Generate clean synthetic actual ownership driven sharply by salary + proj_mean
        own_vals = []
        for role, budget in (("pitcher", 1.0), ("batter", 8.0)):
            sub = p_df[p_df["player_type"] == role]
            score = (sub["salary"] - sub["salary"].mean()) / max(1.0, sub["salary"].std()) * 1.2 + rng.normal(0, 0.1, size=len(sub))
            ex = np.exp(score - score.max())
            probs = (ex / ex.sum()) * budget
            for pid, nm, pr in zip(sub["fd_player_id"], sub["full_name"], probs):
                own_vals.append({"FD ID": pid, "Name": nm, "Own%": f"{pr * 100.0:.2f}%"})
        pd.DataFrame(own_vals).to_csv(own_csv, index=False)

        last_res = ingest_fd_contest_export(
            dt,
            players_df=p_df,
            postlock_own_csv=own_csv,
            tier="quarter_150",
            db_path=db_path,
            config_dir=cfg_dir,
            min_slates_for_refit=10,
        )

    assert last_res is not None
    assert last_res.total_slates_in_db == 10
    assert last_res.ownership_refit_triggered is True
    assert last_res.ownership_mae_before is not None and last_res.ownership_mae_after is not None
    # Verify MAE gate strictly respected
    if last_res.ownership_mae_after < last_res.ownership_mae_before:
        assert last_res.ownership_refit_written is True
        assert (cfg_dir / "ownership_model.json").exists()
    else:
        assert last_res.ownership_refit_written is False


def test_real_fd_desktop_entryname_isolation_and_accented_initialed_names(tmp_path: Path) -> None:
    # Real MLB accented/punctuated/initialed names + real FD desktop EntryName column
    players = pd.DataFrame(
        [
            {"fd_player_id": "P1", "full_name": "Tarik Skubal", "player_type": "pitcher", "team_code": "DET", "opponent_code": "CLE", "position": "P", "salary": 10500, "proj_fd_mean": 42.0, "is_confirmed_lineup": True},
            {"fd_player_id": "B1", "full_name": "Vladimir Guerrero Jr.", "player_type": "batter", "team_code": "TOR", "opponent_code": "NYY", "position": "1B", "salary": 3900, "proj_fd_mean": 12.0, "is_confirmed_lineup": True},
            {"fd_player_id": "B2", "full_name": "José Altuve", "player_type": "batter", "team_code": "HOU", "opponent_code": "TEX", "position": "2B", "salary": 3400, "proj_fd_mean": 10.5, "is_confirmed_lineup": True},
            {"fd_player_id": "B3", "full_name": "José Ramírez", "player_type": "batter", "team_code": "CLE", "opponent_code": "DET", "position": "3B", "salary": 4100, "proj_fd_mean": 12.8, "is_confirmed_lineup": True},
            {"fd_player_id": "B4", "full_name": "J.P. Crawford", "player_type": "batter", "team_code": "SEA", "opponent_code": "LAA", "position": "SS", "salary": 2700, "proj_fd_mean": 8.2, "is_confirmed_lineup": True},
            {"fd_player_id": "B5", "full_name": "Ronald Acuña Jr.", "player_type": "batter", "team_code": "ATL", "opponent_code": "NYM", "position": "OF", "salary": 4400, "proj_fd_mean": 14.0, "is_confirmed_lineup": True},
            {"fd_player_id": "B6", "full_name": "Pete Crow-Armstrong", "player_type": "batter", "team_code": "CHC", "opponent_code": "STL", "position": "OF", "salary": 2600, "proj_fd_mean": 8.0, "is_confirmed_lineup": True},
            {"fd_player_id": "B7", "full_name": "Tyler O'Neill", "player_type": "batter", "team_code": "BOS", "opponent_code": "BAL", "position": "OF", "salary": 3100, "proj_fd_mean": 9.8, "is_confirmed_lineup": True},
            {"fd_player_id": "B8", "full_name": "Teoscar Hernández", "player_type": "batter", "team_code": "LAD", "opponent_code": "SD", "position": "OF", "salary": 3500, "proj_fd_mean": 11.2, "is_confirmed_lineup": True},
        ]
    )
    # Note "SS J P Crawford" (space-separated initial P!) and two DIFFERENT EntryName users with identical lineups
    lu_str = (
        "P Tarik Skubal C/1B Vladimir Guerrero Jr. 2B Jose Altuve 3B Jose Ramirez "
        "SS J P Crawford OF Ronald Acuna Jr. OF Pete Crow-Armstrong OF Tyler O'Neill UTIL Teoscar Hernandez"
    )
    contest_csv = tmp_path / "fd_desktop_real.csv"
    pd.DataFrame(
        [
            {"Rank": 1, "EntryId": "101", "EntryName": "sharp_user1 (1/150)", "TimeRemaining": 0, "Points": 195.2, "Lineup": lu_str},
            {"Rank": 1, "EntryId": "102", "EntryName": "sharp_user2 (2/150)", "TimeRemaining": 0, "Points": 195.2, "Lineup": lu_str},
        ]
    ).to_csv(contest_csv, index=False)

    res = ingest_fd_contest_export(
        "2027-07-22",
        players_df=players,
        contest_csv=contest_csv,
        tier="quarter_150",
        db_path=tmp_path / "slates_real.db",
        config_dir=tmp_path / "cfg_real",
        min_slates_for_refit=10,
    )
    # 9/9 real accented/initialed/punctuated players matched, 0 usernames leaked, exact 100% dup rate!
    assert res.matched_actual_players == 9
    dup = res.field_stats["duplication_profile"]
    assert dup["unique_lineups"] == 1
    assert dup["duplicate_lineup_pct"] == 1.0
    assert res.field_stats["salary_used_mean"] == 38200.0 or res.field_stats["salary_used_mean"] > 30000.0


def test_loso_cv_gate_rejects_overfit_refit_and_aligns_slate_gamma(tmp_path: Path) -> None:
    """Verify ownership refit uses leave-one-slate-out CV MAE (not in-sample) and aligns slate_gamma."""
    import fit_ownership_model as fom
    from slate_optimizer.projection.ownership_model import (
        DEFAULT_HITTER_WEIGHTS,
        DEFAULT_PITCHER_WEIGHTS,
        StructuralOwnershipParams,
        build_ownership_features,
        estimate_structural_ownership,
        save_ownership_params,
    )

    # 1. Verify slate_gamma temperature alignment across 4-game and 15-game slates
    rng = np.random.default_rng(2027)
    true_gamma = 0.25
    true_h = {k: 0.0 for k in DEFAULT_HITTER_WEIGHTS}
    true_h["value"] = 0.90
    true_h["proj_mean"] = 0.60
    true_p = {k: 0.0 for k in DEFAULT_PITCHER_WEIGHTS}
    true_p["proj_mean"] = 1.10
    true_p["k_proj"] = 0.50
    true_params = StructuralOwnershipParams(
        hitter_weights=true_h,
        pitcher_weights=true_p,
        hitter_temperature=1.0,
        pitcher_temperature=1.0,
        slate_gamma=true_gamma,
    )

    synth_frames = []
    for day_i in range(1, 13):
        n_teams = 8 if day_i % 2 == 0 else 20  # mix of 4-game and 10-game slates
        p_df = _mock_players(n_teams=n_teams)
        p_df["salary"] = p_df["salary"] + rng.integers(-400, 400, size=len(p_df))
        p_df["proj_fd_mean"] = p_df["proj_fd_mean"] * rng.uniform(0.85, 1.15, size=len(p_df))
        feats = build_ownership_features(p_df, p_df)
        own = estimate_structural_ownership(p_df, p_df, params=true_params, features=feats)
        feats["date"] = f"2027-08-{day_i:02d}"
        feats["actual_own"] = feats["fd_player_id"].map(own)
        synth_frames.append(feats)
    full_frame = pd.concat(synth_frames, ignore_index=True)

    fitted_h = fom.fit_pool_weights(
        full_frame[full_frame["player_type"] != "pitcher"],
        list(DEFAULT_HITTER_WEIGHTS.keys()),
        ridge=0.1,
        slate_gamma=true_gamma,
    )
    assert fitted_h is not None
    # Aligned regression recovers the true scale accurately (not distorted by slate_factor!)
    assert abs(fitted_h["value"] - 0.90) < 0.25
    assert abs(fitted_h["proj_mean"] - 0.60) < 0.25

    # 2. Verify LOSO-CV gate rejects an overfit refit when current params are already optimal
    # and actual ownership is pure noisy perturbation around current_params
    db_path = tmp_path / "slates_loso.db"
    cfg_dir = tmp_path / "cfg_loso"
    cfg_dir.mkdir()
    params_path = cfg_dir / "ownership_model.json"
    save_ownership_params(true_params, params_path)

    base_players = _mock_players(n_teams=8)
    last_res = None
    for day_i in range(1, 11):
        dt = f"2027-09-{day_i:02d}"
        p_df = base_players.copy()
        p_df["salary"] = p_df["salary"] + rng.integers(-300, 300, size=len(p_df))
        p_df["proj_fd_mean"] = p_df["proj_fd_mean"] * rng.uniform(0.9, 1.1, size=len(p_df))
        # Generate actuals from true_params + heavy idiosyncratic slate noise so ridge overfits!
        base_own = estimate_structural_ownership(p_df, p_df, params=true_params)
        noisy_own = np.clip(base_own.to_numpy() * np.exp(rng.normal(0.0, 0.35, size=len(p_df))), 0.002, 0.50)
        own_csv = tmp_path / f"own_loso_{dt}.csv"
        pd.DataFrame(
            [
                {"FD ID": pid, "Name": nm, "Own%": f"{ov * 100.0:.2f}%"}
                for pid, nm, ov in zip(p_df["fd_player_id"], p_df["full_name"], noisy_own)
            ]
        ).to_csv(own_csv, index=False)
        last_res = ingest_fd_contest_export(
            dt,
            players_df=p_df,
            postlock_own_csv=own_csv,
            tier="quarter_150",
            db_path=db_path,
            config_dir=cfg_dir,
            ownership_params_path=params_path,
            min_slates_for_refit=10,
        )

    assert last_res is not None
    assert last_res.ownership_refit_triggered is True
    assert last_res.ownership_mae_before is not None and last_res.ownership_mae_after is not None
    # Ridge overfits the noisy slates -> LOSO-CV MAE is worse than true_params -> gate MUST reject!
    assert last_res.ownership_mae_after >= last_res.ownership_mae_before
    assert last_res.ownership_refit_written is False
