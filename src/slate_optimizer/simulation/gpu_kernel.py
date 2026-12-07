"""RTX 5070 GPU-accelerated correlated Monte Carlo + exact duplicate-split FanDuel MLB GPP simulator.

Adapts the proven NFL GPU kernel architecture (``dfs-sim-gpu-rd/src/gpu_sim_kernel.py``)
natively for 2027 FanDuel MLB DFS:
  1. Per-game block-diagonal Iman-Conover rank correlation on GPU (zero cross-game
     leakage) with native CUDA hurdle-gamma (hitters, with upper tail cap) and
     truncated-normal (innings-bucketed pitchers) marginal samplers.
  2. Variance-preserving MLB model-uncertainty shocks (``mu_scale=1.0``): independent
     per-team offensive shocks coupled *inversely* to the opposing starting pitcher
     (zero fake opponent-hitter correlation injection, matching empirical -0.01).
  3. Memory-bounded streaming chunked lineup scoring (``<= 4 GB`` VRAM on RTX 5070)
     across 50k-100k draws and 50k-200k deduplicated entries with exact vectorized
     duplicate-split EV across real FanDuel MLB contest curves (``nickel_150``,
     ``quarter_150``, ``small_mid_gpp``, ``se_20max``) + optional custom payout ladder.
  4. Compact ``float32`` ``(S_joint x N_candidates)`` per-tier payout matrix retention
     for Phase 3's joint concave-utility portfolio selector.
  5. Production 4-regime MLB ensemble (Raw BPP, Raw BPP + Shocks, Market-Anchored,
     Market-Anchored + Shocks) + 10k unseen **Market-Anchored + Shocks** OOS gate.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from .calibration import SimulationCalibration, load_simulation_calibration
from .distributions import PlayerDistribution, fit_player_distributions
from .field_generator_fast import check_field_too_weak

# Canonical FanDuel MLB GPP payout curves:
# (paid_frac, power_alpha, pool_mult, min_cash_floor, nominal_entry_fee)
CANONICAL_MLB_CURVE_SPECS: Dict[str, Tuple[float, float, float, float, float]] = {
    "nickel_150": (0.21, 0.88, 0.840, 1.50, 0.05),
    "quarter_150": (0.21, 0.85, 0.845, 1.55, 0.25),
    "small_mid_gpp": (0.22, 0.72, 0.850, 1.75, 3.00),
    "se_20max": (0.23, 0.62, 0.855, 1.85, 5.00),
}

MLB_CURVE_NAMES: Tuple[str, ...] = tuple(CANONICAL_MLB_CURVE_SPECS.keys())


@dataclass
class MLBContestSimResult:
    """Aggregated exact duplicate-split contest simulation output per unique lineup."""

    wins: np.ndarray
    top01_counts: np.ndarray
    top1_counts: np.ndarray
    top10_counts: np.ndarray
    cash21_counts: np.ndarray
    win_pct: np.ndarray
    top01_pct: np.ndarray
    top1_pct: np.ndarray
    top10_pct: np.ndarray
    cash21_pct: np.ndarray
    ev_nickel_150: np.ndarray
    ev_quarter_150: np.ndarray
    ev_small_mid_gpp: np.ndarray
    ev_se_20max: np.ndarray
    ev_custom: Optional[np.ndarray]
    n_unique: int
    total_entries: int
    n_iters: int
    device: str
    elapsed_s: float
    # Retained float32 payout matrices of shape (S_retained, n_candidates) per curve (entry-fee multiples)
    payout_matrices: Dict[str, np.ndarray] = field(default_factory=dict)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch compute device with safe CUDA smoke check and CPU fallback."""
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        try:
            dev = torch.device("cuda")
            _ = (torch.ones(4, device=dev) + 1.0).sum().item()
            return dev
        except Exception as exc:
            if device == "cuda":
                raise RuntimeError(f"Requested CUDA device failed smoke check: {exc}") from exc
            return torch.device("cpu")
    return torch.device("cpu")


def ensure_psd_corr(corr_matrix: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Project a symmetric correlation matrix onto the PSD cone with unit diagonal."""
    arr = np.asarray(corr_matrix, dtype=np.float64)
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    diag = np.sqrt(np.maximum(np.diag(psd), eps))
    psd = psd / np.outer(diag, diag)
    psd = 0.5 * (psd + psd.T)
    np.fill_diagonal(psd, 1.0)
    return psd


def make_mlb_cum_payout_curve(
    total_entries: int,
    paid_frac: float,
    alpha: float,
    pool_mult: float,
    min_cash_floor: float,
) -> np.ndarray:
    """Build exact 1-indexed cumulative payout curve (in entry-fee multiples, length total_entries + 1)."""
    if total_entries <= 0:
        raise ValueError(f"total_entries must be positive, got {total_entries}")
    pos_idx = np.arange(1, total_entries + 1, dtype=np.float64)
    n_paid = min(total_entries, max(1, int(round(paid_frac * total_entries))))
    curve = np.zeros(total_entries, dtype=np.float64)
    base_pool = min_cash_floor * n_paid
    target_pool = pool_mult * total_entries
    if base_pool >= target_pool * 0.85:
        min_cash_floor = (target_pool * 0.55) / n_paid
        base_pool = min_cash_floor * n_paid
    surplus = target_pool - base_pool
    weights = np.power(pos_idx[:n_paid], -alpha)
    weights /= np.sum(weights)
    curve[:n_paid] = min_cash_floor + surplus * weights
    return np.concatenate(([0.0], np.cumsum(curve)))


def build_canonical_mlb_cum_curves(total_entries: int) -> Dict[str, np.ndarray]:
    """Return cumulative payout curves for all 4 canonical FanDuel MLB contest tiers."""
    return {
        name: make_mlb_cum_payout_curve(total_entries, pf, al, pm, mcf)
        for name, (pf, al, pm, mcf, _fee) in CANONICAL_MLB_CURVE_SPECS.items()
    }


def _std_normal_cdf_torch(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _std_normal_icdf_torch(p: torch.Tensor) -> torch.Tensor:
    return math.sqrt(2.0) * torch.erfinv(torch.clamp(2.0 * p - 1.0, min=-1.0 + 1e-12, max=1.0 - 1e-12))


def sample_mlb_marginal_torch(
    dist: PlayerDistribution,
    n_iters: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample one MLB player's calibrated marginal distribution on GPU/CPU in float64."""
    if dist.dist_type == "hurdle_gamma":
        p_zero = float(min(max(dist.p_zero, 0.0), 1.0 - 1e-9))
        u_zero = torch.rand((n_iters,), dtype=torch.float64, device=device, generator=generator)
        conc = torch.full((n_iters,), max(1e-6, float(dist.gamma_shape)), dtype=torch.float64, device=device)
        # torch._standard_gamma runs natively on CUDA and CPU; draw via standard gamma
        g = torch._standard_gamma(conc)
        positive = float(dist.shift) + g * max(1e-9, float(dist.gamma_scale))
        if math.isfinite(dist.upper_cap):
            positive = torch.minimum(positive, torch.tensor(float(dist.upper_cap), dtype=torch.float64, device=device))
            if dist.pos_cap_scale != 1.0:
                positive = float(dist.shift) + (positive - float(dist.shift)) * float(dist.pos_cap_scale)
        return torch.where(u_zero <= p_zero, torch.zeros_like(positive), positive)

    if dist.dist_type == "truncated_normal":
        mu = float(dist.mu)
        sigma = max(1e-6, float(dist.sigma))
        a = (float(dist.lower_bound) - mu) / sigma
        b = (float(dist.upper_bound) - mu) / sigma if math.isfinite(dist.upper_bound) else 12.0
        a_t = torch.tensor(a, dtype=torch.float64, device=device)
        b_t = torch.tensor(b, dtype=torch.float64, device=device)
        pa = _std_normal_cdf_torch(a_t)
        pb = _std_normal_cdf_torch(b_t)
        u = torch.rand((n_iters,), dtype=torch.float64, device=device, generator=generator)
        p_draw = pa + torch.clamp(u, min=1e-12, max=1.0 - 1e-12) * torch.clamp(pb - pa, min=1e-12)
        z = _std_normal_icdf_torch(p_draw)
        return mu + sigma * z

    # Fallback lognormal
    z = torch.randn((n_iters,), dtype=torch.float64, device=device, generator=generator)
    return torch.exp(float(dist.mu) + float(dist.sigma) * z) + float(dist.shift)


def apply_mlb_iman_conover_and_shocks_torch(
    uncorrelated_samples: Union[np.ndarray, torch.Tensor],
    corr_matrix: Union[np.ndarray, torch.Tensor],
    team_sides: Sequence[int],  # 0 for team A, 1 for team B
    is_pitcher: Sequence[bool],
    mu_scale: float = 0.0,
    z_normals: Optional[Union[np.ndarray, torch.Tensor]] = None,
    team_err: Optional[Union[np.ndarray, torch.Tensor]] = None,  # shape (2, T)
    player_err: Optional[Union[np.ndarray, torch.Tensor]] = None,  # shape (P, T)
    device: Union[str, torch.device] = "auto",
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Apply per-game Iman-Conover rank correlation + variance-preserving MLB team/SP shocks.

    Crucial MLB correlation invariant:
      - Team 0 batters receive ``+team_err[0]`` and Team 1's SP (facing Team 0) receives ``-0.85 * team_err[0]``.
      - Team 1 batters receive ``+team_err[1]`` and Team 0's SP (facing Team 1) receives ``-0.85 * team_err[1]``.
      - Because ``team_err[0]`` and ``team_err[1]`` are independent, shocks inject **ZERO**
        artificial correlation between opposing hitters (matching empirical MLB -0.01).
      - Draws are variance-preserved per player so shocks alter relative scenario realizations
        without inflating marginal SDs beyond the LOSO-CV calibrated targets.
    """
    dev = resolve_device(device) if isinstance(device, str) else device
    u = torch.as_tensor(uncorrelated_samples, dtype=torch.float64, device=dev)
    n_players, n_iters = u.shape

    corr_np = ensure_psd_corr(
        corr_matrix.detach().cpu().numpy() if isinstance(corr_matrix, torch.Tensor) else np.asarray(corr_matrix)
    )
    L = torch.linalg.cholesky(torch.as_tensor(corr_np, dtype=torch.float64, device=dev))

    gen: Optional[torch.Generator] = None
    if seed is not None:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

    if z_normals is None:
        Z = torch.randn((n_iters, n_players), dtype=torch.float64, device=dev, generator=gen)
    else:
        Z = torch.as_tensor(z_normals, dtype=torch.float64, device=dev)

    # Correlated normals -> per-player rank permutation (Iman-Conover)
    Z_corr = Z @ L.T  # (T, P)
    order = torch.argsort(Z_corr.T, dim=1, stable=True)  # (P, T)
    sorted_u, _ = torch.sort(u, dim=1)
    correlated = torch.empty_like(sorted_u)
    correlated.scatter_(1, order, sorted_u)

    if mu_scale > 0.0:
        # Record pre-shock mean and SD per player for variance preservation
        pre_mean = correlated.mean(dim=1, keepdim=True)
        pre_std = correlated.std(dim=1, unbiased=False, keepdim=True)

        if team_err is None:
            t_err = torch.randn((2, n_iters), dtype=torch.float64, device=dev, generator=gen) * (0.06 * mu_scale)
        else:
            t_err = torch.as_tensor(team_err, dtype=torch.float64, device=dev)

        # Build per-player team shock routing matrix:
        # batter on side s -> +1.0 * t_err[s]
        # pitcher on side s (faces side 1-s) -> -0.85 * t_err[1-s]
        p_sigmas = torch.tensor(
            [0.06 * mu_scale if isp else 0.05 * mu_scale for isp in is_pitcher],
            dtype=torch.float64,
            device=dev,
        ).unsqueeze(1)
        if player_err is None:
            p_err = torch.randn((n_players, n_iters), dtype=torch.float64, device=dev, generator=gen) * p_sigmas
        else:
            p_err = torch.as_tensor(player_err, dtype=torch.float64, device=dev)

        env_shock = torch.zeros((n_players, n_iters), dtype=torch.float64, device=dev)
        for i in range(n_players):
            s = int(team_sides[i]) & 1
            if is_pitcher[i]:
                env_shock[i] = -0.85 * t_err[1 - s]
            else:
                env_shock[i] = t_err[s]

        # Apply multiplicative shock to batters (preserving exact zeros!) and additive-scaled shock to pitchers
        is_p_mask = torch.tensor(list(is_pitcher), dtype=torch.bool, device=dev).unsqueeze(1)
        mult = torch.clamp(1.0 + env_shock + p_err, min=0.60, max=1.55)
        mult = mult / torch.clamp(mult.mean(dim=1, keepdim=True), min=1e-9)

        shocked_bat = correlated * mult
        # Pitchers can be negative, so apply additive shock proportional to pre_std to preserve sign
        shocked_pit = correlated + (env_shock + p_err) * torch.clamp(pre_std, min=5.0)
        shocked = torch.where(is_p_mask, shocked_pit, shocked_bat)

        # Variance-preserving rescaling: keep pre-shock mean and SD (for batters, preserve exact 0s)
        post_mean = shocked.mean(dim=1, keepdim=True)
        post_std = shocked.std(dim=1, unbiased=False, keepdim=True)
        scale_vp = torch.where(
            post_std > 1e-9,
            pre_std / torch.clamp(post_std, min=1e-9),
            torch.ones_like(post_std),
        )
        # Pitchers: full affine variance preservation
        pit_vp = (shocked - post_mean) * scale_vp + pre_mean
        # Batters: rescale positive scores around positive mean so 0-point starts stay strictly 0
        pos_mask = shocked > 0.0
        pos_cnt = pos_mask.to(torch.float64).sum(dim=1, keepdim=True).clamp(min=1.0)
        pre_pos_m = (correlated * pos_mask).sum(dim=1, keepdim=True) / pos_cnt
        post_pos_m = (shocked * pos_mask).sum(dim=1, keepdim=True) / pos_cnt
        bat_vp = torch.where(
            pos_mask,
            torch.clamp((shocked - post_pos_m) * scale_vp + pre_pos_m, min=0.5),
            torch.zeros_like(shocked),
        )
        correlated = torch.where(is_p_mask, pit_vp, bat_vp)

    return correlated


def build_mlb_game_specs(
    players_df: pd.DataFrame,
    *,
    proj_col: str = "proj_fd_mean",
    calibration: Optional[SimulationCalibration] = None,
    volatility_scale: float = 1.0,
) -> List[Dict]:
    """Build per-game PSD correlation matrices and calibrated PlayerDistributions for GPU sim."""
    cal = calibration or load_simulation_calibration() or SimulationCalibration()
    df = players_df.reset_index(drop=True).copy()
    if proj_col != "proj_fd_mean" and proj_col in df.columns:
        df["proj_fd_mean"] = pd.to_numeric(df[proj_col], errors="coerce").fillna(
            pd.to_numeric(df.get("proj_fd_mean", 0.0), errors="coerce").fillna(0.0)
        )

    dists_map = fit_player_distributions(df, volatility_scale=volatility_scale, calibration=cal)
    corr_cfg = cal.correlation_config()

    df["_idx"] = np.arange(len(df), dtype=np.int64)
    df["_team"] = df["team_code"].fillna("").astype(str).str.upper().str.strip()
    df["_opp"] = df["opponent_code"].fillna("").astype(str).str.upper().str.strip()
    df["_role"] = df["player_type"].fillna("batter").astype(str).str.lower().str.strip()
    df["_game"] = ["_vs_".join(sorted([t, o])) for t, o in zip(df["_team"], df["_opp"])]

    specs: List[Dict] = []
    for g_key, grp in df.groupby("_game", sort=True):
        grp = grp[pd.to_numeric(grp["proj_fd_mean"], errors="coerce").fillna(0.0) > 0.0]
        if grp.empty:
            continue
        teams_in_game = sorted(grp["_team"].unique().tolist())
        team_to_side = {t: (i & 1) for i, t in enumerate(teams_in_game)}

        p_indices = grp["_idx"].to_numpy(dtype=np.int64, copy=True)
        pids = grp["fd_player_id"].astype(str).tolist()
        roles = grp["_role"].tolist()
        teams = grp["_team"].tolist()
        opps = grp["_opp"].tolist()
        n_g = len(p_indices)

        corr_mat = np.eye(n_g, dtype=np.float64)
        for i in range(n_g):
            for j in range(i + 1, n_g):
                same_team = teams[i] == teams[j]
                if roles[i] == "batter" and roles[j] == "batter":
                    val = float(corr_cfg.teammate_base) if same_team else float(corr_cfg.same_game_opponent)
                elif roles[i] != roles[j]:
                    pi, bi = (i, j) if roles[i] == "pitcher" else (j, i)
                    if opps[pi] == teams[bi]:
                        val = float(corr_cfg.pitcher_vs_opposing)
                    elif teams[pi] == teams[bi]:
                        val = float(corr_cfg.pitcher_own_hitters)
                    else:
                        val = 0.0
                else:
                    val = 0.0
                corr_mat[i, j] = val
                corr_mat[j, i] = val

        specs.append(
            {
                "game": str(g_key),
                "player_indices": p_indices,
                "distributions": [dists_map[pid] for pid in pids],
                "team_sides": [team_to_side.get(t, 0) for t in teams],
                "is_pitcher": [r == "pitcher" for r in roles],
                "corr_matrix": ensure_psd_corr(corr_mat, eps=1e-8),
            }
        )
    return specs


def generate_mlb_slate_chunk_torch(
    game_specs: Sequence[Dict],
    chunk_iters: int,
    n_total_players: int,
    mu_scale: float = 0.0,
    device: Union[str, torch.device] = "auto",
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Generate one streaming chunk ``(P, B)`` of correlated MLB player scores on GPU/CPU."""
    dev = resolve_device(device) if isinstance(device, str) else device
    out = torch.zeros((n_total_players, chunk_iters), dtype=torch.float32, device=dev)

    gen: Optional[torch.Generator] = None
    if seed is not None:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

    for g_idx, spec in enumerate(game_specs):
        p_idx = torch.as_tensor(spec["player_indices"], dtype=torch.long, device=dev)
        dists = spec["distributions"]
        n_g = len(p_idx)
        if n_g == 0:
            continue

        g_seed = None if seed is None else int(seed) + 1009 * (g_idx + 1)
        uncorr = torch.empty((n_g, chunk_iters), dtype=torch.float64, device=dev)

        hg_rows: List[int] = []
        other_rows: List[int] = []
        for i, d in enumerate(dists):
            if d.dist_type == "hurdle_gamma":
                hg_rows.append(i)
            else:
                other_rows.append(i)

        if hg_rows:
            n_hg = len(hg_rows)
            p_zeros = torch.tensor(
                [min(max(float(dists[i].p_zero), 0.0), 1.0 - 1e-9) for i in hg_rows],
                dtype=torch.float64,
                device=dev,
            ).unsqueeze(1)
            shapes = torch.tensor(
                [max(1e-6, float(dists[i].gamma_shape)) for i in hg_rows],
                dtype=torch.float64,
                device=dev,
            ).unsqueeze(1)
            scales = torch.tensor(
                [max(1e-9, float(dists[i].gamma_scale)) for i in hg_rows],
                dtype=torch.float64,
                device=dev,
            ).unsqueeze(1)
            shifts = torch.tensor(
                [float(dists[i].shift) for i in hg_rows],
                dtype=torch.float64,
                device=dev,
            ).unsqueeze(1)
            caps = torch.tensor(
                [float(dists[i].upper_cap) if math.isfinite(dists[i].upper_cap) else 1e9 for i in hg_rows],
                dtype=torch.float64,
                device=dev,
            ).unsqueeze(1)
            cap_scales = torch.tensor(
                [float(dists[i].pos_cap_scale) for i in hg_rows],
                dtype=torch.float64,
                device=dev,
            ).unsqueeze(1)

            u_zero = torch.rand((n_hg, chunk_iters), dtype=torch.float64, device=dev, generator=gen)
            conc = shapes.expand(n_hg, chunk_iters)
            if g_seed is not None:
                devices_fork = [dev.index if dev.index is not None else 0] if dev.type == "cuda" else []
                with torch.random.fork_rng(devices=devices_fork):
                    torch.manual_seed(g_seed + 37)
                    g_draws = torch._standard_gamma(conc)
            else:
                g_draws = torch._standard_gamma(conc)
            pos = shifts + g_draws * scales
            pos = torch.minimum(pos, caps)
            pos = shifts + (pos - shifts) * cap_scales
            hg_vals = torch.where(u_zero <= p_zeros, torch.zeros_like(pos), pos)
            uncorr[torch.tensor(hg_rows, dtype=torch.long, device=dev)] = hg_vals

        for i in other_rows:
            uncorr[i] = sample_mlb_marginal_torch(dists[i], chunk_iters, device=dev, generator=gen)

        corr_draws = apply_mlb_iman_conover_and_shocks_torch(
            uncorrelated_samples=uncorr,
            corr_matrix=spec["corr_matrix"],
            team_sides=spec["team_sides"],
            is_pitcher=spec["is_pitcher"],
            mu_scale=mu_scale,
            device=dev,
            seed=g_seed,
        )
        out[p_idx] = corr_draws.to(torch.float32)

    return out


def _compute_auto_chunk_size(n_unique: int, device: torch.device, max_vram_mb: int = 1280) -> int:
    """Bound streaming batch size B so peak GPU memory stays comfortably <= 4 GB."""
    bytes_per_col = max(1, n_unique * 64)
    budget_bytes = max_vram_mb * 1024 * 1024
    est = max(32, budget_bytes // bytes_per_col)
    if device.type == "cpu":
        return int(min(est, 512))
    return int(min(est, 2048))


def score_mlb_contest_torch(
    lineup_player_idx: Union[np.ndarray, torch.Tensor],
    field_counts: Union[np.ndarray, torch.Tensor],
    *,
    player_draws: Optional[Union[np.ndarray, torch.Tensor]] = None,
    draw_chunk_fn: Optional[Callable[[int, int], torch.Tensor]] = None,
    n_iters: Optional[int] = None,
    payout_array: Optional[Union[np.ndarray, torch.Tensor]] = None,
    n_candidates_retain: int = 0,
    retain_payout_draws: int = 0,
    chunk_size: Optional[int] = None,
    device: Union[str, torch.device] = "auto",
) -> MLBContestSimResult:
    """Score unique MLB lineups with exact vectorized duplicate-split EV across 4 FanDuel MLB curves.

    Optionally retains the compact ``float32`` ``(retain_payout_draws, n_candidates_retain)``
    per-draw duplicate-split payout matrix per curve (in entry-fee multiples) for Phase 3's
    joint concave-utility portfolio selector.
    """
    if player_draws is None and draw_chunk_fn is None:
        raise ValueError("Provide either player_draws or draw_chunk_fn.")
    if player_draws is not None:
        total_iters = int(player_draws.shape[1])
    else:
        if n_iters is None or n_iters <= 0:
            raise ValueError("n_iters must be positive when using draw_chunk_fn.")
        total_iters = int(n_iters)

    dev = resolve_device(device) if isinstance(device, str) else device
    t0 = time.perf_counter()

    lu_idx = torch.as_tensor(lineup_player_idx, dtype=torch.long, device=dev)
    if lu_idx.ndim != 2 or lu_idx.shape[1] != 9:
        raise ValueError(f"lineup_player_idx must be 2D (N_unique, 9), got {tuple(lu_idx.shape)}")
    n_unique, n_slots = lu_idx.shape

    counts_np = np.asarray(
        field_counts.detach().cpu().numpy() if isinstance(field_counts, torch.Tensor) else field_counts,
        dtype=np.int64,
    )
    if counts_np.shape != (n_unique,):
        raise ValueError(f"field_counts shape {counts_np.shape} != ({n_unique},)")
    total_entries = int(counts_np.sum())
    counts_t = torch.as_tensor(counts_np, dtype=torch.long, device=dev)

    curves_np = build_canonical_mlb_cum_curves(total_entries)
    cum_curves = {
        name: torch.as_tensor(curves_np[name], dtype=torch.float64, device=dev)
        for name in MLB_CURVE_NAMES
    }

    cum_custom: Optional[torch.Tensor] = None
    if payout_array is not None:
        pay_np = np.asarray(
            payout_array.detach().cpu().numpy() if isinstance(payout_array, torch.Tensor) else payout_array,
            dtype=np.float64,
        )
        if len(pay_np) < total_entries:
            raise ValueError(f"payout_array len ({len(pay_np)}) < total_entries ({total_entries})")
        cum_custom = torch.as_tensor(
            np.concatenate(([0.0], np.cumsum(pay_np[:total_entries]))),
            dtype=torch.float64,
            device=dev,
        )

    k_top01 = max(1, math.ceil(0.001 * n_unique))
    k_top1 = math.ceil(0.01 * n_unique)
    k_top10 = math.ceil(0.10 * n_unique)
    k_cash21 = math.ceil(0.21 * n_unique)

    wins_acc = torch.zeros(n_unique, dtype=torch.long, device=dev)
    top01_acc = torch.zeros(n_unique, dtype=torch.long, device=dev)
    top1_acc = torch.zeros(n_unique, dtype=torch.long, device=dev)
    top10_acc = torch.zeros(n_unique, dtype=torch.long, device=dev)
    cash21_acc = torch.zeros(n_unique, dtype=torch.long, device=dev)

    ev_acc = {name: torch.zeros(n_unique, dtype=torch.float64, device=dev) for name in MLB_CURVE_NAMES}
    ev_custom_acc = torch.zeros(n_unique, dtype=torch.float64, device=dev) if cum_custom is not None else None

    # Compact CPU float32 buffers for retained per-draw candidate payouts
    n_ret_cand = min(max(0, int(n_candidates_retain)), n_unique)
    n_ret_draws = min(max(0, int(retain_payout_draws)), total_iters) if n_ret_cand > 0 else 0
    retained_bufs: Dict[str, np.ndarray] = {}
    if n_ret_draws > 0:
        for name in MLB_CURVE_NAMES:
            retained_bufs[name] = np.empty((n_ret_draws, n_ret_cand), dtype=np.float32)
        if cum_custom is not None:
            retained_bufs["custom"] = np.empty((n_ret_draws, n_ret_cand), dtype=np.float32)

    eff_chunk = chunk_size if chunk_size is not None else _compute_auto_chunk_size(n_unique, dev)
    eff_chunk = max(1, min(eff_chunk, total_iters))

    draws_src = torch.as_tensor(player_draws, dtype=torch.float32) if player_draws is not None else None

    with torch.no_grad():
        for start in range(0, total_iters, eff_chunk):
            end = min(start + eff_chunk, total_iters)
            bsz = end - start

            if draw_chunk_fn is not None:
                draws_b = draw_chunk_fn(start, bsz).to(device=dev, dtype=torch.float32)
            else:
                assert draws_src is not None
                draws_b = draws_src[:, start:end].to(device=dev, dtype=torch.float32, non_blocking=True)

            scores = torch.zeros((n_unique, bsz), dtype=torch.float32, device=dev)
            for s in range(n_slots):
                scores.add_(draws_b[lu_idx[:, s]])

            # Sort descending along lineup dimension; stable=True guarantees exact tie parity
            ranks = torch.argsort(scores, dim=0, descending=True, stable=True)  # (N_unique, B)

            wins_acc += torch.bincount(ranks[0, :].reshape(-1), minlength=n_unique)
            top01_acc += torch.bincount(ranks[:k_top01, :].reshape(-1), minlength=n_unique)
            top1_acc += torch.bincount(ranks[:k_top1, :].reshape(-1), minlength=n_unique)
            top10_acc += torch.bincount(ranks[:k_top10, :].reshape(-1), minlength=n_unique)
            cash21_acc += torch.bincount(ranks[:k_cash21, :].reshape(-1), minlength=n_unique)

            # Exact duplicate-split payout computation across all B draws simultaneously
            cnt_k = counts_t[ranks]  # (N_unique, B)
            end_p = torch.cumsum(cnt_k, dim=0)
            beg_p = end_p - cnt_k
            inv_cnt = 1.0 / cnt_k.to(torch.float64)
            flat_ranks = ranks.reshape(-1)

            # Compute inverse rank positions only if we need to retain candidate payouts in this chunk
            ret_take = max(0, min(end, n_ret_draws) - start)
            inv_rank_cand: Optional[torch.Tensor] = None
            if ret_take > 0:
                # Scatter row position into (N_unique, ret_take), then slice first n_ret_cand rows
                ranks_sub = ranks[:, :ret_take]
                pos_grid = torch.arange(n_unique, dtype=torch.long, device=dev).unsqueeze(1).expand(n_unique, ret_take)
                inv_pos = torch.empty((n_unique, ret_take), dtype=torch.long, device=dev)
                inv_pos.scatter_(0, ranks_sub, pos_grid)
                inv_rank_cand = inv_pos[:n_ret_cand, :]  # (n_ret_cand, ret_take)

            for name in MLB_CURVE_NAMES:
                cum_c = cum_curves[name]
                pay_ranked = (cum_c[end_p] - cum_c[beg_p]) * inv_cnt  # (N_unique, B)
                ev_acc[name].scatter_add_(0, flat_ranks, pay_ranked.reshape(-1))
                if ret_take > 0 and inv_rank_cand is not None:
                    cand_pay = torch.gather(pay_ranked[:, :ret_take], 0, inv_rank_cand)  # (n_ret_cand, ret_take)
                    retained_bufs[name][start : start + ret_take, :] = cand_pay.T.to(torch.float32).cpu().numpy()

            if cum_custom is not None and ev_custom_acc is not None:
                pay_c = (cum_custom[end_p] - cum_custom[beg_p]) * inv_cnt
                ev_custom_acc.scatter_add_(0, flat_ranks, pay_c.reshape(-1))
                if ret_take > 0 and inv_rank_cand is not None:
                    cand_pay_c = torch.gather(pay_c[:, :ret_take], 0, inv_rank_cand)
                    retained_bufs["custom"][start : start + ret_take, :] = cand_pay_c.T.to(torch.float32).cpu().numpy()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    wins_np = wins_acc.cpu().numpy()
    top01_np = top01_acc.cpu().numpy()
    top1_np = top1_acc.cpu().numpy()
    top10_np = top10_acc.cpu().numpy()
    cash21_np = cash21_acc.cpu().numpy()

    return MLBContestSimResult(
        wins=wins_np,
        top01_counts=top01_np,
        top1_counts=top1_np,
        top10_counts=top10_np,
        cash21_counts=cash21_np,
        win_pct=(wins_np / total_iters) * 100.0,
        top01_pct=(top01_np / total_iters) * 100.0,
        top1_pct=(top1_np / total_iters) * 100.0,
        top10_pct=(top10_np / total_iters) * 100.0,
        cash21_pct=(cash21_np / total_iters) * 100.0,
        ev_nickel_150=ev_acc["nickel_150"].cpu().numpy() / total_iters,
        ev_quarter_150=ev_acc["quarter_150"].cpu().numpy() / total_iters,
        ev_small_mid_gpp=ev_acc["small_mid_gpp"].cpu().numpy() / total_iters,
        ev_se_20max=ev_acc["se_20max"].cpu().numpy() / total_iters,
        ev_custom=(ev_custom_acc.cpu().numpy() / total_iters) if ev_custom_acc is not None else None,
        n_unique=n_unique,
        total_entries=total_entries,
        n_iters=total_iters,
        device=str(dev),
        elapsed_s=elapsed,
        payout_matrices=retained_bufs,
    )


def score_mlb_contest_cpu_reference(
    lineup_player_idx: np.ndarray,
    field_counts: np.ndarray,
    player_draws: np.ndarray,
    payout_array: Optional[np.ndarray] = None,
    n_candidates_retain: int = 0,
    retain_payout_draws: int = 0,
) -> MLBContestSimResult:
    """Exact NumPy CPU reference for numerical parity tests against ``score_mlb_contest_torch``."""
    t0 = time.perf_counter()
    lu_idx = np.asarray(lineup_player_idx, dtype=np.int64)
    counts = np.asarray(field_counts, dtype=np.int64)
    draws = np.asarray(player_draws, dtype=np.float32)
    n_unique = lu_idx.shape[0]
    n_iters = draws.shape[1]
    total_entries = int(counts.sum())

    scores = np.zeros((n_unique, n_iters), dtype=np.float32)
    for i in range(n_unique):
        scores[i] = draws[lu_idx[i]].sum(axis=0)

    ranks = np.argsort(-scores, axis=0, kind="stable").astype(np.int64)

    k_top01 = max(1, math.ceil(0.001 * n_unique))
    k_top1 = math.ceil(0.01 * n_unique)
    k_top10 = math.ceil(0.10 * n_unique)
    k_cash21 = math.ceil(0.21 * n_unique)

    wins = np.bincount(ranks[0, :].ravel(), minlength=n_unique)
    top01 = np.bincount(ranks[:k_top01, :].ravel(), minlength=n_unique)
    top1 = np.bincount(ranks[:k_top1, :].ravel(), minlength=n_unique)
    top10 = np.bincount(ranks[:k_top10, :].ravel(), minlength=n_unique)
    cash21 = np.bincount(ranks[:k_cash21, :].ravel(), minlength=n_unique)

    curves = build_canonical_mlb_cum_curves(total_entries)
    ev_acc = {name: np.zeros(n_unique, dtype=np.float64) for name in MLB_CURVE_NAMES}
    cum_custom = (
        np.concatenate(([0.0], np.cumsum(np.asarray(payout_array, dtype=np.float64)[:total_entries])))
        if payout_array is not None
        else None
    )
    ev_custom_acc = np.zeros(n_unique, dtype=np.float64) if cum_custom is not None else None

    n_ret_cand = min(max(0, int(n_candidates_retain)), n_unique)
    n_ret_draws = min(max(0, int(retain_payout_draws)), n_iters) if n_ret_cand > 0 else 0
    ret_bufs: Dict[str, np.ndarray] = {}
    if n_ret_draws > 0:
        for name in MLB_CURVE_NAMES:
            ret_bufs[name] = np.empty((n_ret_draws, n_ret_cand), dtype=np.float32)
        if cum_custom is not None:
            ret_bufs["custom"] = np.empty((n_ret_draws, n_ret_cand), dtype=np.float32)

    for k_it in range(n_iters):
        ord_k = ranks[:, k_it]
        cnt_k = counts[ord_k]
        end_p = np.cumsum(cnt_k)
        beg_p = end_p - cnt_k
        for name in MLB_CURVE_NAMES:
            cum_c = curves[name]
            pay_ord = (cum_c[end_p] - cum_c[beg_p]) / cnt_k
            ev_acc[name][ord_k] += pay_ord
            if k_it < n_ret_draws:
                full_p = np.empty(n_unique, dtype=np.float32)
                full_p[ord_k] = pay_ord.astype(np.float32)
                ret_bufs[name][k_it, :] = full_p[:n_ret_cand]
        if cum_custom is not None and ev_custom_acc is not None:
            pay_c = (cum_custom[end_p] - cum_custom[beg_p]) / cnt_k
            ev_custom_acc[ord_k] += pay_c
            if k_it < n_ret_draws:
                full_c = np.empty(n_unique, dtype=np.float32)
                full_c[ord_k] = pay_c.astype(np.float32)
                ret_bufs["custom"][k_it, :] = full_c[:n_ret_cand]

    elapsed = time.perf_counter() - t0
    return MLBContestSimResult(
        wins=wins,
        top01_counts=top01,
        top1_counts=top1,
        top10_counts=top10,
        cash21_counts=cash21,
        win_pct=(wins / n_iters) * 100.0,
        top01_pct=(top01 / n_iters) * 100.0,
        top1_pct=(top1 / n_iters) * 100.0,
        top10_pct=(top10 / n_iters) * 100.0,
        cash21_pct=(cash21 / n_iters) * 100.0,
        ev_nickel_150=ev_acc["nickel_150"] / n_iters,
        ev_quarter_150=ev_acc["quarter_150"] / n_iters,
        ev_small_mid_gpp=ev_acc["small_mid_gpp"] / n_iters,
        ev_se_20max=ev_acc["se_20max"] / n_iters,
        ev_custom=(ev_custom_acc / n_iters) if ev_custom_acc is not None else None,
        n_unique=n_unique,
        total_entries=total_entries,
        n_iters=n_iters,
        device="cpu-numpy-ref",
        elapsed_s=elapsed,
        payout_matrices=ret_bufs,
    )


def run_mlb_ensemble_gpu(
    lineup_player_idx: np.ndarray,
    field_counts: np.ndarray,
    raw_game_specs: Sequence[Dict],
    market_game_specs: Optional[Sequence[Dict]],
    n_total_players: int,
    *,
    n_candidates: int = 0,
    iters_per_regime: int = 12_500,
    oos_iters: int = 10_000,
    retain_draws_per_regime: int = 2_500,
    payout_array: Optional[np.ndarray] = None,
    chunk_size: Optional[int] = None,
    device: str = "auto",
    base_seed: int = 20270401,
) -> Dict[str, object]:
    """Run the 4-regime MLB GPU ensemble (50k default, 100k toggleable) + 10k Market-Anchored OOS gate.

    Regimes:
      1. ``reg1_raw_bpp``            (Raw BPP, mu_scale=0.0)
      2. ``reg2_raw_bpp_shocks``     (Raw BPP + MLB team/SP shocks, mu_scale=1.0)
      3. ``reg3_market_anchored``    (Market-Anchored Vegas+Props, mu_scale=0.0)
      4. ``reg4_market_shocks``      (Market-Anchored + MLB team/SP shocks, mu_scale=1.0)
    Unseen OOS Gate:
      - ``oos_market_shocks``        (Market-Anchored + Shocks, independent seed stream)
    """
    dev = resolve_device(device)
    mkt_specs = market_game_specs if market_game_specs is not None else raw_game_specs

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    regimes = [
        ("reg1_raw_bpp", raw_game_specs, 0.0, base_seed + 100_000),
        ("reg2_raw_bpp_shocks", raw_game_specs, 1.0, base_seed + 200_000),
        ("reg3_market_anchored", mkt_specs, 0.0, base_seed + 300_000),
        ("reg4_market_shocks", mkt_specs, 1.0, base_seed + 400_000),
    ]

    regime_results: Dict[str, MLBContestSimResult] = {}
    for label, specs, mu_scale, reg_seed in regimes:
        def _make_chunk_fn(sp=specs, ms=mu_scale, sd=reg_seed):
            def _chunk(start: int, bsz: int) -> torch.Tensor:
                return generate_mlb_slate_chunk_torch(
                    game_specs=sp,
                    chunk_iters=bsz,
                    n_total_players=n_total_players,
                    mu_scale=ms,
                    device=dev,
                    seed=sd + start,
                )
            return _chunk

        regime_results[label] = score_mlb_contest_torch(
            lineup_player_idx=lineup_player_idx,
            field_counts=field_counts,
            draw_chunk_fn=_make_chunk_fn(),
            n_iters=iters_per_regime,
            payout_array=payout_array,
            n_candidates_retain=n_candidates,
            retain_payout_draws=min(retain_draws_per_regime, iters_per_regime) if n_candidates > 0 else 0,
            chunk_size=chunk_size,
            device=dev,
        )

    # Independent unseen OOS Draw B gate on Market-Anchored + Shocks (verified sharpest prior)
    oos_seed = base_seed + 900_000
    oos_result = score_mlb_contest_torch(
        lineup_player_idx=lineup_player_idx,
        field_counts=field_counts,
        draw_chunk_fn=lambda start, bsz: generate_mlb_slate_chunk_torch(
            game_specs=mkt_specs,
            chunk_iters=bsz,
            n_total_players=n_total_players,
            mu_scale=1.0,
            device=dev,
            seed=oos_seed + start,
        ),
        n_iters=oos_iters,
        payout_array=payout_array,
        n_candidates_retain=0,
        retain_payout_draws=0,
        chunk_size=chunk_size,
        device=dev,
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        if dev.type == "cuda"
        else 0.0
    )

    regs = list(regime_results.values())
    ensemble: Dict[str, object] = {
        "win_pct": sum(0.25 * r.win_pct for r in regs),
        "top01_pct": sum(0.25 * r.top01_pct for r in regs),
        "top1_pct": sum(0.25 * r.top1_pct for r in regs),
        "top10_pct": sum(0.25 * r.top10_pct for r in regs),
        "cash21_pct": sum(0.25 * r.cash21_pct for r in regs),
        "ev_nickel_150": sum(0.25 * r.ev_nickel_150 for r in regs),
        "ev_quarter_150": sum(0.25 * r.ev_quarter_150 for r in regs),
        "ev_small_mid_gpp": sum(0.25 * r.ev_small_mid_gpp for r in regs),
        "ev_se_20max": sum(0.25 * r.ev_se_20max for r in regs),
        "ev_custom": (sum(0.25 * r.ev_custom for r in regs) if regs[0].ev_custom is not None else None),
        "total_draws": 4 * iters_per_regime,
        "oos_draws": oos_iters,
        "device": str(dev),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "total_elapsed_s": round(sum(r.elapsed_s for r in regs) + oos_result.elapsed_s, 3),
    }

    # Concatenate retained float32 (S_joint x N_candidates) payout matrices across all 4 regimes
    joint_payout_matrices: Dict[str, np.ndarray] = {}
    if n_candidates > 0 and regs[0].payout_matrices:
        for key in regs[0].payout_matrices:
            joint_payout_matrices[key] = np.vstack([r.payout_matrices[key] for r in regs]).astype(np.float32)

    # FIELD_TOO_WEAK realism guardrail on candidate pool mean ROI (EV - 1.0)
    field_warning = False
    field_note = ""
    if n_candidates > 0:
        mean_roi = float(np.mean(ensemble["ev_quarter_150"][:n_candidates]) - 1.0)
        field_warning, field_note = check_field_too_weak(mean_roi)
    ensemble["field_too_weak_warning"] = field_warning
    ensemble["field_realism_note"] = field_note

    return {
        "ensemble": ensemble,
        "regimes": regime_results,
        "oos": oos_result,
        "payout_matrices": joint_payout_matrices,
    }


__all__ = [
    "CANONICAL_MLB_CURVE_SPECS",
    "MLBContestSimResult",
    "MLB_CURVE_NAMES",
    "apply_mlb_iman_conover_and_shocks_torch",
    "build_canonical_mlb_cum_curves",
    "build_mlb_game_specs",
    "ensure_psd_corr",
    "generate_mlb_slate_chunk_torch",
    "make_mlb_cum_payout_curve",
    "resolve_device",
    "run_mlb_ensemble_gpu",
    "sample_mlb_marginal_torch",
    "score_mlb_contest_cpu_reference",
    "score_mlb_contest_torch",
]
