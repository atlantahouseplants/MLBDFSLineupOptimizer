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


@pytest.mark.parametrize("device", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
def test_marginal_scoring_zero_self_crowding_exact_tie_splitting_and_entry_rank_pcts(device: str) -> None:
    """Verify: (1) 0 candidate self-crowding, (2) exact distinct-lineup tie-splitting,
    (3) cumulative entry-rank percentiles, (4) 15%-20% 1st-place shares, and (5) CUDA-vs-CPU 1e-5 parity."""
    from slate_optimizer.simulation.gpu_kernel import (
        CANONICAL_MLB_NOMINAL_FIELD_SIZE,
        build_canonical_mlb_cum_curves,
    )

    # 1. Verify all 4 canonical curves anchor 1st place strictly inside 15%-20% of prize pool
    curves = build_canonical_mlb_cum_curves(50_000, tier_entries=CANONICAL_MLB_NOMINAL_FIELD_SIZE)
    for name, cum in curves.items():
        p1 = float(cum[1] - cum[0])
        pool = float(cum[-1])
        share = p1 / pool
        assert 0.15 <= share <= 0.20, f"{name} 1st-place share {share:.4f} outside [0.15, 0.20]"

    # 2. Exact distinct-lineup tie-splitting (zero stable=True candidate-first bias)
    # Construct 3 distinct lineups with identical score 90.0 (cand0 + oppA x2 + oppB x3) + 94 weaker opponents
    n_players = 30
    draws = np.full((n_players, 4), 10.0, dtype=np.float32)  # every player scores 10.0 -> players 0..26 score 90.0
    draws[27:, :] = 5.0  # weaker players
    cand0 = np.arange(0, 9, dtype=np.int64)
    opp_a = np.arange(9, 18, dtype=np.int64)   # distinct lineup, same score 90.0!
    opp_b = np.arange(18, 27, dtype=np.int64)  # distinct lineup, same score 90.0!
    opp_weak = np.array([0, 1, 2, 3, 4, 5, 27, 28, 29], dtype=np.int64)  # score 75.0
    lu = np.vstack([cand0, opp_a, opp_b, opp_weak])
    counts = np.array([1, 2, 3, 94], dtype=np.int64)  # 99 opponents + 1 marginal candidate = 100 entries!
    pay = np.zeros(100, dtype=np.float64)
    pay[:6] = [100.0, 50.0, 30.0, 20.0, 10.0, 6.0]  # sum(1..6) = 216.0 -> 6-way tie = 36.0!

    res_tie = score_mlb_contest_torch(
        lu, counts, player_draws=draws, payout_array=pay, n_candidates=1, device=device
    )
    assert res_tie.total_entries == 100
    assert abs(float(res_tie.ev_custom[0]) - 36.0) < 1e-5, (
        f"Expected exact 6-way tie split 36.0, got {res_tie.ev_custom[0]} (tie bias!)"
    )

    # 3. Zero candidate self-crowding: adding 40 extra super-strong candidates must NOT alter cand0's EV!
    rng = np.random.default_rng(314)
    p_draws = np.round(rng.uniform(0.0, 20.0, size=(36, 150)), 1).astype(np.float32)
    opp_lu = np.array([rng.choice(36, size=9, replace=False) for _ in range(120)], dtype=np.int64)
    opp_cnt = rng.integers(1, 5, size=120, dtype=np.int64)
    sub_lu = opp_lu[:40].copy()
    sub_cnt = opp_cnt[:40].copy()
    c0 = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
    extra_cands = np.array([rng.choice(36, size=9, replace=False) for _ in range(40)], dtype=np.int64)

    r_solo = score_mlb_contest_torch(
        np.vstack([c0, opp_lu]),
        np.concatenate([[1], opp_cnt]),
        player_draws=p_draws,
        n_candidates=1,
        n_candidates_retain=1,
        retain_payout_draws=60,
        tier_opponent_fields={"se_20max": (sub_lu, sub_cnt)},
        device=device,
    )
    r_many = score_mlb_contest_torch(
        np.vstack([c0, extra_cands, opp_lu]),
        np.concatenate([np.ones(41, dtype=np.int64), opp_cnt]),
        player_draws=p_draws,
        n_candidates=41,
        n_candidates_retain=41,
        retain_payout_draws=60,
        tier_opponent_fields={"se_20max": (sub_lu, sub_cnt)},
        device=device,
    )
    assert r_solo.total_entries == r_many.total_entries == int(opp_cnt.sum()) + 1
    assert r_many.tier_contest_sizes["se_20max"] == int(sub_cnt.sum()) + 1
    for attr in ("ev_nickel_150", "ev_quarter_150", "ev_small_mid_gpp", "ev_se_20max", "win_pct", "top1_pct", "cash21_pct"):
        assert abs(float(getattr(r_solo, attr)[0]) - float(getattr(r_many, attr)[0])) <= 1e-6

    # 4. CUDA-vs-CPU parity <= 1e-5 in marginal candidate mode + tier_opponent_fields
    ref_many = score_mlb_contest_cpu_reference(
        np.vstack([c0, extra_cands, opp_lu]),
        np.concatenate([np.ones(41, dtype=np.int64), opp_cnt]),
        p_draws,
        n_candidates=41,
        n_candidates_retain=41,
        retain_payout_draws=60,
        tier_opponent_fields={"se_20max": (sub_lu, sub_cnt)},
    )
    for attr in ("ev_nickel_150", "ev_quarter_150", "ev_small_mid_gpp", "ev_se_20max"):
        assert float(np.max(np.abs(getattr(r_many, attr) - getattr(ref_many, attr)))) <= 1e-5
    assert np.array_equal(r_many.wins, ref_many.wins)
    assert np.array_equal(r_many.top1_counts, ref_many.top1_counts)
    assert np.array_equal(r_many.cash21_counts, ref_many.cash21_counts)
    for key in MLB_CURVE_NAMES:
        assert float(np.max(np.abs(r_many.payout_matrices[key] - ref_many.payout_matrices[key]))) <= 1e-5

    # 5. Cumulative entry-rank percentiles (beg_p < frac * total_entries, NOT n_unique slices)
    # 1 heavyweight opponent with count=25 beats cand0 -> beg_p=25 out of 100 entries (outside top 1%, 10%, 21%!)
    # Under old n_unique slicing (n_unique=20), rank index 1 would falsely count as top 10% and cash21!
    d_pct = np.zeros((20, 2), dtype=np.float32)
    d_pct[:9, :] = 15.0    # heavyweight opponent scores 135
    d_pct[9:18, :] = 10.0  # cand0 scores 90
    d_pct[18:, :] = 1.0    # weaker opponents score < 90
    lu_pct = np.vstack(
        [
            np.arange(9, 18, dtype=np.int64),  # cand0 (score 90)
            np.arange(0, 9, dtype=np.int64),   # heavyweight opp (count=25, score 135)
            *[np.array([10, 11, 12, 13, 14, 15, 16, 18, 19], dtype=np.int64) for _ in range(18)],
        ]
    )
    cnt_pct = np.array([1, 25] + [4] * 18 + [], dtype=np.int64)  # 25 + 72 = 97 opponents + 1 cand = 98 entries
    # beg_p for cand0 is 25, while 0.21 * 98 = 20.58 -> cand0 must have 0% top1, 0% top10, 0% cash21!
    r_pct = score_mlb_contest_torch(lu_pct, cnt_pct, player_draws=d_pct, n_candidates=1, device=device)
    assert float(r_pct.top1_pct[0]) == 0.0
    assert float(r_pct.top10_pct[0]) == 0.0
    assert float(r_pct.cash21_pct[0]) == 0.0
