"""Tests for Phase 2 vectorized Pitcher-first MLB field generator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slate_optimizer.simulation.field_generator_fast import (
    check_field_too_weak,
    generate_mlb_field_fast,
    load_field_tier_profile,
)


def _synthetic_mlb_slate(n_games: int = 6) -> pd.DataFrame:
    rows = []
    pos_cycle = ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B/OF"]
    teams = [f"T{i:02d}" for i in range(n_games * 2)]
    for g in range(n_games):
        t_a, t_b = teams[2 * g], teams[2 * g + 1]
        for tm, opp in ((t_a, t_b), (t_b, t_a)):
            # Normal starter pitcher (>= $6,500, >= 5.0 IP), deterministic across PYTHONHASHSEED
            p_sal = 7200 + (int(tm[1:]) % 4) * 900
            rows.append(
                {
                    "fd_player_id": f"P_{tm}",
                    "full_name": f"Starter {tm}",
                    "player_type": "pitcher",
                    "position": "P",
                    "roster_position": "P",
                    "team_code": tm,
                    "opponent_code": opp,
                    "salary": p_sal,
                    "proj_fd_mean": 28.0 + (p_sal - 7000) * 0.004,
                    "proj_fd_ownership": 1.0 / (n_games * 2),
                    "bpp_innings": 5.8,
                }
            )
            # 9 starting batters covering every FanDuel MLB slot
            for b_i, pos in enumerate(pos_cycle):
                b_sal = 2400 + ((b_i * 300 + g * 100) % 2100)
                rows.append(
                    {
                        "fd_player_id": f"B_{tm}_{b_i}",
                        "full_name": f"Batter {tm} {b_i}",
                        "player_type": "batter",
                        "position": pos.split("/")[0],
                        "roster_position": pos,
                        "team_code": tm,
                        "opponent_code": opp,
                        "salary": b_sal,
                        "proj_fd_mean": 8.0 + (b_sal - 2400) * 0.0025,
                        "proj_fd_ownership": 8.0 / (n_games * 2 * 9),
                        "bpp_innings": np.nan,
                    }
                )
    # Add two disallowed pitchers: cheap reliever ($5,800) and true opener (1.8 IP at $7,200)
    rows.append(
        {
            "fd_player_id": "P_CHEAP_RELIEVER",
            "full_name": "Cheap Reliever",
            "player_type": "pitcher",
            "position": "P",
            "roster_position": "P",
            "team_code": "T00",
            "opponent_code": "T01",
            "salary": 5800,
            "proj_fd_mean": 26.0,
            "proj_fd_ownership": 0.15,
            "bpp_innings": 5.0,
        }
    )
    rows.append(
        {
            "fd_player_id": "P_TRUE_OPENER",
            "full_name": "True Opener",
            "player_type": "pitcher",
            "position": "P",
            "roster_position": "P",
            "team_code": "T01",
            "opponent_code": "T00",
            "salary": 7200,
            "proj_fd_mean": 18.0,
            "proj_fd_ownership": 0.12,
            "bpp_innings": 1.8,
        }
    )
    return pd.DataFrame(rows)


def test_field_generator_enforces_pitcher_floor_opener_exclusion_and_fd_rules() -> None:
    df = _synthetic_mlb_slate(n_games=6)
    res = generate_mlb_field_fast(df, field_size=12_000, tier="quarter_150", seed=2027)

    assert res.total_entries == 12_000
    assert res.elapsed_s < 4.0
    assert res.ownership_mae <= 0.020
    assert not res.ownership_mae_warning

    lu = res.all_lineups_idx
    roles = df["player_type"].to_numpy()
    sals = df["salary"].to_numpy()
    ips = df["bpp_innings"].fillna(5.0).to_numpy()
    teams = df["team_code"].to_numpy()
    opps = df["opponent_code"].to_numpy()
    pids = df["fd_player_id"].to_numpy()

    # Exactly 1 pitcher per lineup, zero cheap relievers (<$6,500), zero openers (<2.5 IP)
    p_mask = roles[lu] == "pitcher"
    assert np.all(p_mask.sum(axis=1) == 1)
    p_idx = lu[p_mask]
    assert sals[p_idx].min() >= 6500
    assert ips[p_idx].min() >= 2.5
    assert "P_CHEAP_RELIEVER" not in set(pids[p_idx])
    assert "P_TRUE_OPENER" not in set(pids[p_idx])

    # Hard FanDuel constraints on every unique lineup
    assert sals[lu].sum(axis=1).max() <= 35_000
    sorted_lu = np.sort(lu, axis=1)
    assert np.all(sorted_lu[:, 1:] != sorted_lu[:, :-1])

    # Zero hitters facing own pitcher & max 4 hitters per team
    for row in lu[:500]:
        p_r = row[roles[row] == "pitcher"][0]
        b_r = row[roles[row] != "pitcher"]
        assert len(b_r) == 8
        assert opps[p_r] not in set(teams[b_r])
        _, cnts = np.unique(teams[b_r], return_counts=True)
        assert cnts.max() <= 4


def test_candidate_prepending_and_exact_duplicate_merging() -> None:
    df = _synthetic_mlb_slate(n_games=5)
    base = generate_mlb_field_fast(df, field_size=4_000, tier="quarter_150", seed=77)
    # Take 5 known lineups from the generated field as candidates
    cands = base.all_lineups_idx[:5].copy()
    merged = generate_mlb_field_fast(df, candidate_lineups_idx=cands, field_size=4_000, tier="quarter_150", seed=77)

    assert merged.n_candidates == 5
    assert merged.total_entries == 4_000
    assert np.array_equal(merged.all_lineups_idx[:5], cands)
    assert np.all(merged.field_counts[:5] >= 1)


def test_duplicate_candidates_are_deduplicated_and_high_index_lookup_exceeds_256() -> None:
    # 16 games -> 320+ players (> 256) to catch little-endian np.void searchsorted bugs
    df = _synthetic_mlb_slate(n_games=16)
    assert len(df) > 256

    # Generate a field and pick 100 lineups that specifically include player indices >= 256
    base = generate_mlb_field_fast(df, field_size=6_000, tier="quarter_150", seed=99, calibrate_ownership=False)
    high_mask = (base.all_lineups_idx >= 256).any(axis=1)
    assert int(high_mask.sum()) >= 50
    cands_unique = base.all_lineups_idx[high_mask][:50].copy()

    # Inject duplicate candidates (exact copy + permuted slot order) to verify strict deduplication
    cands_with_dupes = np.vstack([cands_unique, cands_unique[:3], cands_unique[3:6, ::-1]])
    merged = generate_mlb_field_fast(
        df,
        candidate_lineups_idx=cands_with_dupes,
        field_size=6_000,
        tier="quarter_150",
        seed=99,
        calibrate_ownership=False,
    )

    # First-seen order preserved, duplicates collapsed to 50 unique candidates
    assert merged.n_candidates == 50
    assert merged.total_entries == 6_000
    assert np.array_equal(merged.all_lineups_idx[:50], cands_unique)
    # Every row in all_lineups_idx must be strictly unique as a 9-player set
    all_sorted_be = np.ascontiguousarray(np.sort(merged.all_lineups_idx, axis=1).astype(">i4"))
    uniq_all = np.unique(all_sorted_be, axis=0)
    assert len(uniq_all) == len(merged.all_lineups_idx)

    # Directly verify big-endian lookup matches 100% of field lineups containing index >= 256
    # when re-passed against the exact same field
    rem_sorted = np.sort(base.all_lineups_idx.astype(np.int32), axis=1)
    uniq_f, _ = np.unique(rem_sorted, axis=0, return_counts=True)
    row_dt = np.dtype((np.void, 36))
    uf_v = np.ascontiguousarray(uniq_f.astype(">i4")).view(row_dt).ravel()
    cs_v = np.ascontiguousarray(np.sort(cands_unique.astype(np.int32), axis=1).astype(">i4")).view(row_dt).ravel()
    pos = np.searchsorted(uf_v, cs_v)
    assert np.all((pos < len(uf_v)) & (uf_v[pos] == cs_v))


def test_field_too_weak_guardrail_and_json_profile_override(tmp_path: Path) -> None:
    bad, msg_bad = check_field_too_weak(0.62, threshold=0.50)
    assert bad is True
    assert "FIELD_TOO_WEAK" in msg_bad

    ok, msg_ok = check_field_too_weak(0.08, threshold=0.50)
    assert ok is False
    assert "OK" in msg_ok

    (tmp_path / "field_profile_quarter_150.json").write_text(
        json.dumps({"sharp_pct": 0.42, "min_pitcher_salary": 7000}),
        encoding="utf-8",
    )
    prof = load_field_tier_profile("quarter_150", config_dir=tmp_path)
    assert prof.sharp_pct == 0.42
    assert prof.min_pitcher_salary == 7000


def test_disjoint_stack_shapes_match_config_non_zero_dupes_and_batting_order_clusters() -> None:
    """Verify disjoint (T1, T2, fill) slot partitioning, non-zero dupes, and 1-5 / 8-9-1-2 clustering."""
    df = _synthetic_mlb_slate(n_games=6)
    # Assign realistic MLB batting orders (OFs spread across 1-5 and 6-9, not all buried in 6-8)
    realistic_order_map = [9, 3, 6, 4, 2, 1, 5, 7, 8]  # maps [C,1B,2B,3B,SS,OF,OF,OF,1B/OF] -> realistic spots 1..9
    df["batting_order_position"] = np.nan
    df["is_confirmed_lineup"] = True
    for tm, grp in df[df["player_type"] == "batter"].groupby("team_code"):
        idxs = grp.index.tolist()
        for bi, r_idx in enumerate(idxs):
            slot_i = realistic_order_map[bi % len(realistic_order_map)]
            df.loc[r_idx, "batting_order_position"] = slot_i
            # Realistic top-of-order projection/ownership skew
            if tm in ("T00", "T02"):
                df.loc[r_idx, "proj_fd_ownership"] = 0.24 if slot_i <= 5 else 0.10
                df.loc[r_idx, "proj_fd_mean"] = 12.2 - 0.3 * abs(slot_i - 3)
            else:
                df.loc[r_idx, "proj_fd_ownership"] = 0.06 if slot_i <= 5 else 0.03
    df.loc[df["fd_player_id"] == "P_T04", "proj_fd_ownership"] = 0.35
    df.loc[df["fd_player_id"] == "P_T04", "proj_fd_mean"] = 41.0
    df.loc[df["fd_player_id"] == "P_T05", "proj_fd_ownership"] = 0.25
    df.loc[df["fd_player_id"] == "P_T05", "proj_fd_mean"] = 39.0

    prof = load_field_tier_profile("quarter_150")
    res = generate_mlb_field_fast(df, field_size=15_000, tier="quarter_150", profile=prof, seed=2027)
    exp = prof.expected_overall_shape_shares()

    assert res.total_entries == 15_000
    assert res.ownership_mae <= 0.020
    # Disjoint slot partitioning keeps 4-4 and 4-3-1 aligned to config (no clobbering!)
    assert abs(res.stack_shape_shares["4-4"] - exp["4-4"]) <= 0.025
    assert abs(res.stack_shape_shares["4-3-1"] - exp["4-3-1"]) <= 0.025
    # Chalk concentration produces realistic non-zero duplicates (> 0%)
    assert res.duplicate_rate > 0.0
    assert int(res.field_counts.max()) >= 2

    # Verify adjacent 1-5 / wraparound 8-9-1-2 clustering on T00 stacks
    t00_bats = df[(df["team_code"] == "T00") & (df["player_type"] == "batter")].sort_values("batting_order_position")
    bo_to_idx = {int(r["batting_order_position"]): int(i) for i, r in t00_bats.iterrows()}
    top5_set = {bo_to_idx[b] for b in (1, 2, 3, 4, 5)}
    wrap_set = {bo_to_idx[b] for b in (8, 9, 1, 2, 3)}
    t00_all = set(bo_to_idx.values())
    # Count how often a 4-man T00 stack has >= 3 hitters inside 1-5 or wraparound 8-9-1-2-3
    t00_4stacks = 0
    clustered_4stacks = 0
    for row, cnt in zip(res.all_lineups_idx, res.field_counts):
        t00_in = set(int(x) for x in row[1:]) & t00_all
        if len(t00_in) == 4:
            t00_4stacks += int(cnt)
            if len(t00_in & top5_set) >= 3 or len(t00_in & wrap_set) >= 3:
                clustered_4stacks += int(cnt)
    assert t00_4stacks >= 50
    # Under uniform C(9,4)=126, P(>=3 in 1-5 or >=3 in 8-9-1-2-3) is ~0.58; cluster weighting must push well above 0.72
    assert (clustered_4stacks / t00_4stacks) >= 0.72
