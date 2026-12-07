"""Tests for Phase 2 vendor-agnostic MLB projected ownership CSV importer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from slate_optimizer.ingestion.ownership_vendor import import_vendor_ownership


def _sample_slate() -> tuple[pd.DataFrame, pd.DataFrame]:
    players = pd.DataFrame(
        [
            {"fd_player_id": "101", "full_name": "Tarik Skubal", "player_type": "pitcher", "team_code": "DET", "opponent_code": "CLE", "salary": 10500, "position": "P"},
            {"fd_player_id": "102", "full_name": "Paul Skenes", "player_type": "pitcher", "team_code": "PIT", "opponent_code": "STL", "salary": 10000, "position": "P"},
            {"fd_player_id": "201", "full_name": "José Ramírez", "player_type": "batter", "team_code": "CLE", "opponent_code": "DET", "salary": 4200, "position": "3B"},
            {"fd_player_id": "202", "full_name": "Ronald Acuña Jr.", "player_type": "batter", "team_code": "ATL", "opponent_code": "NYM", "salary": 4400, "position": "OF"},
            {"fd_player_id": "203", "full_name": "Bench Zero Guy", "player_type": "batter", "team_code": "NYM", "opponent_code": "ATL", "salary": 2200, "position": "C"},
            {"fd_player_id": "204", "full_name": "Uncovered Bat", "player_type": "batter", "team_code": "STL", "opponent_code": "PIT", "salary": 3100, "position": "2B"},
        ]
    )
    projs = players[["fd_player_id", "player_type", "team_code", "opponent_code", "salary"]].copy()
    projs["proj_fd_mean"] = [41.0, 38.0, 12.5, 13.8, 5.0, 9.2]
    projs["vegas_team_total"] = [4.0, 4.2, 4.5, 5.4, 4.1, 3.8]
    return players, projs


def test_structural_fallback_when_no_vendor_csv() -> None:
    players, projs = _sample_slate()
    res = import_vendor_ownership(players, projs, vendor_csv=None)
    assert res.source_name == "structural_model"
    assert res.vendor_matched == 0
    assert res.fallback_filled == len(players)
    assert len(res.ownership) == len(players)
    assert (res.ownership > 0).all()


def test_vendor_csv_percent_accents_zero_preservation_and_partial_fallback(tmp_path: Path) -> None:
    players, projs = _sample_slate()
    csv_path = tmp_path / "rg_mlb_own.csv"
    csv_path.write_text(
        "\n".join(
            [
                "Player,Team,Pos,pOwn%",
                "Tarik Skubal,DET,SP,32.5%",
                "Jose Ramirez,CLE,3B,14.0%",
                "Ronald Acuna Jr.,ATL,OF,18.2%",
                "Bench Zero Guy,NYM,C,0.0%",
                "Ghost Player,BOS,OF,9.5%",
            ]
        ),
        encoding="utf-8",
    )

    res = import_vendor_ownership(players, projs, vendor_csv=csv_path, renormalize_budgets=False)
    assert res.source_name == "rg_mlb_own.csv"
    assert res.vendor_matched == 4
    assert res.fallback_filled == 2
    assert abs(res.ownership["101"] - 0.325) < 1e-6
    assert abs(res.ownership["201"] - 0.140) < 1e-6
    assert abs(res.ownership["202"] - 0.182) < 1e-6
    # Explicit 0.0% from vendor must be preserved under BOTH renormalize_budgets=False AND default True!
    assert res.ownership["203"] == 0.0
    res_renorm = import_vendor_ownership(players, projs, vendor_csv=csv_path)
    assert res_renorm.ownership["203"] == 0.0
    # Uncovered players fall back cleanly to positive structural ownership
    assert res.ownership["102"] > 0.0
    assert res.ownership["204"] > 0.0
    assert "Ghost Player" in res.unmatched_vendor_names


def test_vendor_csv_by_fd_id_and_decimal_scale(tmp_path: Path) -> None:
    players, projs = _sample_slate()
    csv_path = tmp_path / "sabersim_own.csv"
    csv_path.write_text(
        "\n".join(
            [
                "FD ID,Name,My Own",
                "101,Wrong Alias Name,0.40",
                "102,Paul Skenes,0.60",
            ]
        ),
        encoding="utf-8",
    )
    res = import_vendor_ownership(players, projs, vendor_csv=csv_path, renormalize_budgets=False)
    assert res.vendor_matched == 2
    assert abs(res.ownership["101"] - 0.40) < 1e-6
    assert abs(res.ownership["102"] - 0.60) < 1e-6
    assert np.isfinite(res.ownership.to_numpy()).all()
