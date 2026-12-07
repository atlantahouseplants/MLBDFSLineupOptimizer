"""Tests for Phase 2 RTX 5070 CUDA GPU kernel parity, MLB correlation invariants, and 4-regime ensemble."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from slate_optimizer.simulation.gpu_kernel import (
    MLB_CURVE_NAMES,
    apply_mlb_iman_conover_and_shocks_torch,
    build_mlb_game_specs,
    generate_mlb_slate_chunk_torch,
    run_mlb_ensemble_gpu,
    score_mlb_contest_cpu_reference,
    score_mlb_contest_torch,
)

HAS_CUDA = torch.cuda.is_available()


def _mini_mlb_slate() -> pd.DataFrame:
    rows = []
    for g, (ta, tb) in enumerate((("NYY", "BOS"), ("LAD", "SDP"), ("HOU", "TEX"))):
        for tm, opp in ((ta, tb), (tb, ta)):
            rows.append(
                {
                    "fd_player_id": f"P_{tm}",
                    "full_name": f"SP {tm}",
                    "player_type": "pitcher",
                    "position": "P",
                    "roster_position": "P",
                    "team_code": tm,
                    "opponent_code": opp,
                    "salary": 9200 + g * 300,
                    "proj_fd_mean": 34.0 + g * 1.5,
                    "proj_market_anchored": 35.0 + g * 1.2,
                    "bpp_innings": 5.8,
                }
            )
            for bi in range(9):
                rows.append(
                    {
                        "fd_player_id": f"B_{tm}_{bi}",
                        "full_name": f"Bat {tm} {bi}",
                        "player_type": "batter",
                        "position": ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B"][bi],
                        "roster_position": ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B"][bi],
                        "team_code": tm,
                        "opponent_code": opp,
                        "salary": 2800 + (bi % 4) * 400,
                        "proj_fd_mean": 10.5 - bi * 0.35,
                        "proj_market_anchored": 10.8 - bi * 0.32,
                        "bpp_home_run_probability": 0.14 if bi < 4 else 0.06,
                        "bpp_hit_probability": 0.65,
                        "bpp_innings": np.nan,
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_score_mlb_contest_exact_parity_vs_cpu_reference(device: str) -> None:
    rng = np.random.default_rng(2027)
    n_players = 40
    n_unique = 250
    n_iters = 300
    n_cand = 25
    n_ret = 120

    # Unique 9-player lineups with realistic duplicate counts (including ties in scores)
    lu_idx = np.array([rng.choice(n_players, size=9, replace=False) for _ in range(n_unique)], dtype=np.int64)
    counts = rng.integers(1, 7, size=n_unique, dtype=np.int64)
    # Quantized draws intentionally introduce exact score ties to verify stable sort parity
    draws = np.round(rng.uniform(0.0, 25.0, size=(n_players, n_iters)), 1).astype(np.float32)

    total_entries = int(counts.sum())
    custom_pay = np.zeros(total_entries, dtype=np.float64)
    custom_pay[: max(1, total_entries // 5)] = np.linspace(25.0, 1.5, max(1, total_entries // 5))

    ref = score_mlb_contest_cpu_reference(
        lu_idx,
        counts,
        draws,
        payout_array=custom_pay,
        n_candidates_retain=n_cand,
        retain_payout_draws=n_ret,
    )
    got = score_mlb_contest_torch(
        lu_idx,
        counts,
        player_draws=draws,
        payout_array=custom_pay,
        n_candidates_retain=n_cand,
        retain_payout_draws=n_ret,
        chunk_size=77,
        device=device,
    )

    assert np.array_equal(got.wins, ref.wins)
    assert np.array_equal(got.top01_counts, ref.top01_counts)
    assert np.array_equal(got.top1_counts, ref.top1_counts)
    assert np.array_equal(got.top10_counts, ref.top10_counts)
    assert np.array_equal(got.cash21_counts, ref.cash21_counts)
    assert np.max(np.abs(got.top01_pct - ref.top01_pct)) <= 1e-6

    for attr in ("ev_nickel_150", "ev_quarter_150", "ev_small_mid_gpp", "ev_se_20max", "ev_custom"):
        a = getattr(got, attr)
        b = getattr(ref, attr)
        assert a is not None and b is not None
        assert float(np.max(np.abs(a - b))) <= 1e-5, f"{attr} parity mismatch on {device}"

    # Verify retained float32 (S_retained x N_candidates) payout matrices match CPU reference <= 1e-5
    for key in (*MLB_CURVE_NAMES, "custom"):
        assert got.payout_matrices[key].shape == (n_ret, n_cand)
        assert got.payout_matrices[key].dtype == np.float32
        assert float(np.max(np.abs(got.payout_matrices[key] - ref.payout_matrices[key]))) <= 1e-5


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU")
@pytest.mark.parametrize("mu_scale", [0.0, 1.0])
def test_iman_conover_and_shocks_cuda_vs_cpu_parity(mu_scale: float) -> None:
    rng = np.random.default_rng(123)
    n_p, n_it = 12, 500
    uncorr = rng.gamma(2.0, 4.0, size=(n_p, n_it))
    # Inject exact zeros for batters
    uncorr[2:, :100] = 0.0
    # Pitchers at indices 0, 1
    uncorr[0] = rng.normal(32.0, 12.0, size=n_it)
    uncorr[1] = rng.normal(30.0, 12.0, size=n_it)

    sides = [0, 1] + [0] * 5 + [1] * 5
    is_p = [True, True] + [False] * 10
    corr = np.eye(n_p)
    for i in range(n_p):
        for j in range(i + 1, n_p):
            if not is_p[i] and not is_p[j]:
                v = 0.12 if sides[i] == sides[j] else -0.01
            elif is_p[i] != is_p[j]:
                v = -0.30 if sides[i] != sides[j] else 0.05
            else:
                v = 0.0
            corr[i, j] = corr[j, i] = v

    z_n = rng.standard_normal((n_it, n_p))
    t_err = rng.standard_normal((2, n_it)) * 0.06
    p_err = rng.standard_normal((n_p, n_it)) * 0.05

    cpu_out = apply_mlb_iman_conover_and_shocks_torch(
        uncorr, corr, sides, is_p, mu_scale=mu_scale, z_normals=z_n, team_err=t_err, player_err=p_err, device="cpu"
    ).numpy()
    gpu_out = apply_mlb_iman_conover_and_shocks_torch(
        uncorr, corr, sides, is_p, mu_scale=mu_scale, z_normals=z_n, team_err=t_err, player_err=p_err, device="cuda"
    ).cpu().numpy()

    assert float(np.max(np.abs(cpu_out - gpu_out))) <= 1e-5
    # Verify batters preserve exact zeros even under shocks
    assert np.all((cpu_out[2:] == 0.0) == (gpu_out[2:] == 0.0))
    assert int((gpu_out[2:] == 0.0).sum()) == int((uncorr[2:] == 0.0).sum())


@pytest.mark.parametrize("device", ["cuda"] if HAS_CUDA else ["cpu"])
def test_mlb_shocks_zero_opposing_hitter_correlation_and_seed_determinism(device: str) -> None:
    slate = _mini_mlb_slate()
    specs = build_mlb_game_specs(slate, proj_col="proj_fd_mean")

    # Determinism check
    d1 = generate_mlb_slate_chunk_torch(specs, 2_000, len(slate), mu_scale=1.0, device=device, seed=777)
    d2 = generate_mlb_slate_chunk_torch(specs, 2_000, len(slate), mu_scale=1.0, device=device, seed=777)
    assert torch.equal(d1, d2)

    # Empirical correlation structure check (15,000 draws)
    draws = generate_mlb_slate_chunk_torch(specs, 15_000, len(slate), mu_scale=1.0, device=device, seed=42).cpu().numpy()
    tm_c, opp_c, p_opp_c = [], [], []
    for sp in specs:
        idx = sp["player_indices"]
        sides = sp["team_sides"]
        isp = sp["is_pitcher"]
        cmat = np.corrcoef(draws[idx])
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if not isp[i] and not isp[j]:
                    (tm_c if sides[i] == sides[j] else opp_c).append(cmat[i, j])
                elif isp[i] != isp[j] and sides[i] != sides[j]:
                    p_opp_c.append(cmat[i, j])

    assert 0.08 <= float(np.mean(tm_c)) <= 0.17
    assert -0.04 <= float(np.mean(opp_c)) <= 0.025  # Zero fake opposing-hitter shootout correlation!
    assert -0.38 <= float(np.mean(p_opp_c)) <= -0.24


def test_run_mlb_ensemble_gpu_regimes_oos_and_weak_field_guardrail() -> None:
    slate = _mini_mlb_slate()
    # Make top pitcher & first 8 batters dramatically stronger than bottom pool so weak field triggers FIELD_TOO_WEAK
    p_idx = slate.index[slate["player_type"] == "pitcher"].to_numpy()
    b_idx = slate.index[slate["player_type"] == "batter"].to_numpy()
    slate.loc[p_idx[:2], ["proj_fd_mean", "proj_market_anchored"]] = 48.0
    slate.loc[p_idx[-1], ["proj_fd_mean", "proj_market_anchored"]] = 16.0
    slate.loc[b_idx[:8], ["proj_fd_mean", "proj_market_anchored"]] = 16.0
    slate.loc[b_idx[-18:], ["proj_fd_mean", "proj_market_anchored"]] = 4.5

    raw_specs = build_mlb_game_specs(slate, proj_col="proj_fd_mean")
    mkt_specs = build_mlb_game_specs(slate, proj_col="proj_market_anchored")
    rng = np.random.default_rng(55)

    strong_cands = np.array(
        [[p_idx[0], *b_idx[:8]] for _ in range(10)]
        + [[p_idx[1], *b_idx[:8]] for _ in range(10)],
        dtype=np.int64,
    )
    weak_field = np.array(
        [[p_idx[-1], *rng.choice(b_idx[-18:], size=8, replace=False)] for _ in range(180)],
        dtype=np.int64,
    )
    all_lu = np.vstack([strong_cands, weak_field])
    counts = np.ones(len(all_lu), dtype=np.int64)

    res = run_mlb_ensemble_gpu(
        all_lu,
        counts,
        raw_specs,
        mkt_specs,
        len(slate),
        n_candidates=20,
        iters_per_regime=250,
        oos_iters=200,
        retain_draws_per_regime=100,
        device="auto",
    )

    assert set(res["regimes"].keys()) == {
        "reg1_raw_bpp",
        "reg2_raw_bpp_shocks",
        "reg3_market_anchored",
        "reg4_market_shocks",
    }
    assert res["oos"].n_iters == 200
    assert res["ensemble"]["total_draws"] == 1000
    assert res["ensemble"]["oos_draws"] == 200
    for curve in MLB_CURVE_NAMES:
        pm = res["payout_matrices"][curve]
        assert pm.shape == (400, 20)
        assert pm.dtype == np.float32
    assert res["ensemble"]["field_too_weak_warning"] is True
    assert "FIELD_TOO_WEAK" in str(res["ensemble"]["field_realism_note"])
