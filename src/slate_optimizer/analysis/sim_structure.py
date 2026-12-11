"""Measure real score distributions and correlations, and fit the simulator to them.

Input is the joined player-game table written by ``scripts/backtest_projections.py``
(projection inputs, projections and actual FanDuel points for every start).

Three things are measured and then reproduced in the simulator:

1. Hitter marginals - how often a starter scores zero, and how wide the
   non-zero scores are, as a function of the projection.
2. Pitcher marginals - spread of actual minus projected points.
3. Correlations - teammates, opposing hitters, pitcher vs the lineup he
   faces, pitcher vs his own hitters.

The copula parameters are *latent* correlations, not correlations of fantasy
points, so they are solved for by simulation: adjust each parameter until the
simulated fantasy-point correlation equals the measured one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gamma as gamma_dist
from scipy.stats import truncnorm

from slate_optimizer.projection.baseline import ProjectionConfig, compute_baseline_projections
from slate_optimizer.simulation.calibration import SimulationCalibration
from slate_optimizer.simulation.correlation import CorrelationConfig, build_correlation_matrix
from slate_optimizer.simulation.distributions import fit_player_distributions
from slate_optimizer.simulation.slate_simulator import simulate_slate

PAIR_CLASSES = ("teammates", "opposing_hitters", "pitcher_vs_opposing", "pitcher_own_hitters")
DEFAULT_PROJECTION_COLUMN = "proj_calibrated_config"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def starters(player_games: pd.DataFrame, proj_col: str = DEFAULT_PROJECTION_COLUMN) -> pd.DataFrame:
    """Rows for players who actually started and had a projection."""
    if proj_col not in player_games.columns:
        proj_col = "proj_raw_bpp"
    frame = player_games[player_games["actual_started"].astype(bool)].copy()
    frame["projection"] = pd.to_numeric(frame[proj_col], errors="coerce")
    frame["actual"] = pd.to_numeric(frame["actual_fd_points"], errors="coerce")
    frame = frame[frame["projection"].notna() & frame["actual"].notna() & (frame["projection"] > 0)]
    frame["resid"] = frame["actual"] - frame["projection"]
    frame["slot"] = pd.to_numeric(frame.get("actual_batting_order"), errors="coerce").fillna(0).astype(int)
    return frame


# ---------------------------------------------------------------------------
# Marginals
# ---------------------------------------------------------------------------

def fit_hitter_model(batters: pd.DataFrame, shift: float = 3.0) -> Dict[str, float]:
    """Zero-rate model + power-ratio conditioned non-zero spread for hitters."""
    proj = batters["projection"].to_numpy(dtype=float)
    actual = batters["actual"].to_numpy(dtype=float)
    is_zero = actual <= 0.0
    best_scale, best_ll = 6.0, -np.inf
    for scale in np.arange(3.0, 14.01, 0.05):
        p_zero = np.clip(np.exp(-proj / scale), 0.02, 0.90)
        ll = float(np.sum(np.where(is_zero, np.log(p_zero), np.log1p(-p_zero))))
        if ll > best_ll:
            best_scale, best_ll = float(scale), ll

    # Fit feature-conditioned logistic p_zero if BPP hit/HR probs are available.
    has_hit = "bpp_hit_probability" in batters.columns and pd.to_numeric(batters["bpp_hit_probability"], errors="coerce").notna().mean() > 0.8
    has_hr = "bpp_home_run_probability" in batters.columns and pd.to_numeric(batters["bpp_home_run_probability"], errors="coerce").notna().mean() > 0.8

    use_feat_pzero = False
    pzero_params = [1.2215, -0.1966, -1.3764, 1.2670]
    power_cv_slope = 0.0
    power_ratio_mean = 0.208

    if has_hit and has_hr and len(batters) >= 200:
        hit_p = pd.to_numeric(batters["bpp_hit_probability"], errors="coerce").fillna(0.60).clip(0.05, 0.98).to_numpy(dtype=float)
        hr_p = pd.to_numeric(batters["bpp_home_run_probability"], errors="coerce").fillna(0.10).clip(0.0, 0.60).to_numpy(dtype=float)
        y_z = is_zero.astype(float)

        def _neg_ll(params: np.ndarray) -> float:
            z = np.clip(params[0] + params[1] * proj + params[2] * hit_p + params[3] * hr_p, -20.0, 20.0)
            pz = np.clip(1.0 / (1.0 + np.exp(-z)), 0.02, 0.90)
            return float(-np.mean(y_z * np.log(pz) + (1.0 - y_z) * np.log1p(-pz)))

        res = minimize(_neg_ll, np.array(pzero_params, dtype=float))
        if res.success and np.all(np.isfinite(res.x)):
            pzero_params = [float(v) for v in res.x]
            use_feat_pzero = True
            z_hat = np.clip(pzero_params[0] + pzero_params[1] * proj + pzero_params[2] * hit_p + pzero_params[3] * hr_p, -20.0, 20.0)
            p_zero = np.clip(1.0 / (1.0 + np.exp(-z_hat)), 0.05, 0.60)
        else:
            p_zero = np.clip(np.exp(-proj / best_scale), 0.05, 0.60)

        positive = ~is_zero
        mean_positive = proj[positive] / (1.0 - p_zero[positive])
        cv = float(np.sqrt(np.mean(((actual[positive] - mean_positive) / mean_positive) ** 2)))
        pr = np.clip(hr_p[positive] / hit_p[positive], 0.0, 0.80)
        power_ratio_mean = float(np.mean(pr))
        abs_rel = np.abs(actual[positive] - mean_positive) / mean_positive
        var_pr = float(np.var(pr))
        if var_pr > 1e-6:
            slope = float(np.cov(pr - power_ratio_mean, abs_rel)[0, 1] / var_pr)
            power_cv_slope = float(np.clip(slope, 0.0, 1.0))
    else:
        p_zero = np.clip(np.exp(-proj / best_scale), 0.02, 0.90)
        positive = ~is_zero
        mean_positive = proj[positive] / (1.0 - p_zero[positive])
        cv = float(np.sqrt(np.mean(((actual[positive] - mean_positive) / mean_positive) ** 2)))

    return {
        "hitter_zero_scale": round(best_scale, 2),
        "hitter_positive_cv": round(cv, 3),
        "hitter_positive_shift": float(shift),
        "hitter_upper_sd_cap": 3.2,
        "hitter_use_feature_pzero": bool(use_feat_pzero),
        "hitter_pzero_intercept": round(pzero_params[0], 4),
        "hitter_pzero_proj_coef": round(pzero_params[1], 4),
        "hitter_pzero_hit_coef": round(pzero_params[2], 4),
        "hitter_pzero_hr_coef": round(pzero_params[3], 4),
        "hitter_power_cv_slope": round(power_cv_slope, 4),
        "hitter_power_ratio_mean": round(power_ratio_mean, 4),
        "observed_zero_rate": float(is_zero.mean()),
        "observed_sd": float(np.std(actual - proj)),
    }


def _classify_pitcher_roles_series(pitchers: pd.DataFrame) -> np.ndarray:
    """Classify pitcher rows into opener / short_leash / starter without defaulting NaN cheap/non-probable arms to 5.0 IP."""
    cal_ref = SimulationCalibration()
    ip_col = pd.to_numeric(pitchers["bpp_innings"], errors="coerce").tolist() if "bpp_innings" in pitchers.columns else [np.nan] * len(pitchers)
    sal_col = pd.to_numeric(pitchers["salary"], errors="coerce").tolist() if "salary" in pitchers.columns else [np.nan] * len(pitchers)
    prob_col = pitchers["probable_pitcher"].tolist() if "probable_pitcher" in pitchers.columns else [None] * len(pitchers)
    tag_col = pitchers["starter_tag"].tolist() if "starter_tag" in pitchers.columns else [None] * len(pitchers)
    roles = [
        cal_ref.classify_pitcher_role(
            None if (ip is None or pd.isna(ip)) else float(ip),
            salary=None if (sal is None or pd.isna(sal)) else float(sal),
            probable_pitcher=None if (pr is None or (isinstance(pr, float) and np.isnan(pr))) else pr,
            starter_tag=None if (tg is None or pd.isna(tg)) else str(tg),
        )
        for ip, sal, pr, tg in zip(ip_col, sal_col, prob_col, tag_col)
    ]
    return np.asarray(roles, dtype=object)


def fit_pitcher_model(pitchers: pd.DataFrame) -> Dict[str, float]:
    """Bucket-stratified pitcher spread: true openers (<2.5 IP), short-leash (2.5-4.5 IP), starters (>=4.5 IP)."""
    proj = pitchers["projection"].to_numpy(dtype=float)
    resid = pitchers["resid"].to_numpy(dtype=float)
    overall = float(np.sqrt(np.mean(resid**2)))

    role_arr = _classify_pitcher_roles_series(pitchers)
    opener_mask = role_arr == "opener"
    short_mask = role_arr == "short_leash"
    starter_mask = role_arr == "starter"

    opener_sd = float(np.sqrt(np.mean(resid[opener_mask] ** 2))) if opener_mask.sum() >= 5 else 5.35
    short_sd = float(np.sqrt(np.mean(resid[short_mask] ** 2))) if short_mask.sum() >= 10 else 12.72

    st_proj = proj[starter_mask] if starter_mask.sum() >= 40 else proj
    st_resid = resid[starter_mask] if starter_mask.sum() >= 40 else resid
    st_overall = float(np.sqrt(np.mean(st_resid**2)))

    slope, intercept = 0.0, st_overall
    if len(st_proj) >= 60 and np.std(st_proj) > 1e-6:
        fitted_slope, fitted_intercept = np.polyfit(st_proj, np.abs(st_resid) * np.sqrt(np.pi / 2.0), 1)
        if fitted_slope > 0 and fitted_intercept > 0:
            slope, intercept = float(fitted_slope), float(fitted_intercept)
            implied = np.sqrt(np.mean((intercept + slope * st_proj) ** 2))
            factor = st_overall / implied if implied > 0 else 1.0
            slope, intercept = slope * factor, intercept * factor

    # Also compute unbucketed fallback linear SD in case LOSO-CV rejects bucketed SD
    unb_slope, unb_intercept = 0.0, overall
    if len(proj) >= 60 and np.std(proj) > 1e-6:
        fs, fi = np.polyfit(proj, np.abs(resid) * np.sqrt(np.pi / 2.0), 1)
        if fs > 0 and fi > 0:
            imp_u = float(np.sqrt(np.mean((fi + fs * proj) ** 2)))
            fac_u = overall / imp_u if imp_u > 0 else 1.0
            unb_slope, unb_intercept = float(fs * fac_u), float(fi * fac_u)

    return {
        "pitcher_sd_intercept": round(intercept, 3),
        "pitcher_sd_slope": round(slope, 4),
        "pitcher_unbucketed_sd_intercept": round(unb_intercept, 3),
        "pitcher_unbucketed_sd_slope": round(unb_slope, 4),
        "pitcher_upper_sd": 2.1,
        "pitcher_starter_hard_cap": 62.0,
        "pitcher_opener_sd": round(opener_sd, 3),
        "pitcher_short_leash_sd": round(short_sd, 3),
        "pitcher_short_leash_upper_sd": 1.8,
        "pitcher_short_leash_hard_cap": 50.0,
        "observed_sd": overall,
        "observed_negative_rate": float((pitchers["actual"] < 0).mean()),
    }


def _crps_from_quantiles(q_samples: np.ndarray, actuals: np.ndarray) -> float:
    term1 = np.mean(np.abs(q_samples - actuals[:, None]), axis=1)
    q_len = q_samples.shape[1]
    weights = (2.0 * np.arange(1, q_len + 1) - q_len - 1.0) / float(q_len * q_len)
    term2 = np.sum(q_samples * weights[None, :], axis=1)
    return float(np.mean(term1 - term2))


def loso_cv_marginals(frame: pd.DataFrame) -> Dict[str, float]:
    """Leave-one-slate-out CV evaluating each feature term individually on CRPS vs baseline."""
    qs = np.linspace(0.005, 0.995, 199)
    bats = frame[frame["player_type"] == "batter"].copy()
    arms = frame[frame["player_type"] == "pitcher"].copy()
    dates = sorted(frame["date"].astype(str).unique())

    b_base_q, b_feat_q, b_pzero_q, b_power_q, b_cap_q, b_y = [], [], [], [], [], []
    p_base_q, p_feat_q, p_buck_q, p_cap_q, p_y = [], [], [], [], []

    for d in dates:
        b_tr, b_te = bats[bats["date"].astype(str) != d], bats[bats["date"].astype(str) == d]
        if len(b_tr) >= 200 and len(b_te) > 0:
            h_fit = fit_hitter_model(b_tr)
            base_kw = dict(
                hitter_zero_scale=h_fit["hitter_zero_scale"],
                hitter_positive_cv=h_fit["hitter_positive_cv"],
                hitter_positive_shift=h_fit["hitter_positive_shift"],
                hitter_upper_sd_cap=float("inf"),
                hitter_use_feature_pzero=False,
                hitter_power_cv_slope=0.0,
            )
            cal_base = SimulationCalibration(**base_kw)
            cal_pzero = SimulationCalibration(
                **{
                    **base_kw,
                    "hitter_use_feature_pzero": h_fit["hitter_use_feature_pzero"],
                    "hitter_pzero_intercept": h_fit["hitter_pzero_intercept"],
                    "hitter_pzero_proj_coef": h_fit["hitter_pzero_proj_coef"],
                    "hitter_pzero_hit_coef": h_fit["hitter_pzero_hit_coef"],
                    "hitter_pzero_hr_coef": h_fit["hitter_pzero_hr_coef"],
                }
            )
            cal_power = SimulationCalibration(
                **{
                    **base_kw,
                    "hitter_power_cv_slope": h_fit["hitter_power_cv_slope"],
                    "hitter_power_ratio_mean": h_fit["hitter_power_ratio_mean"],
                }
            )
            cal_cap = SimulationCalibration(
                **{
                    **base_kw,
                    "hitter_upper_sd_cap": h_fit["hitter_upper_sd_cap"],
                }
            )
            cal_feat = SimulationCalibration(
                hitter_zero_scale=h_fit["hitter_zero_scale"],
                hitter_positive_cv=h_fit["hitter_positive_cv"],
                hitter_positive_shift=h_fit["hitter_positive_shift"],
                hitter_upper_sd_cap=h_fit["hitter_upper_sd_cap"],
                hitter_use_feature_pzero=h_fit["hitter_use_feature_pzero"],
                hitter_pzero_intercept=h_fit["hitter_pzero_intercept"],
                hitter_pzero_proj_coef=h_fit["hitter_pzero_proj_coef"],
                hitter_pzero_hit_coef=h_fit["hitter_pzero_hit_coef"],
                hitter_pzero_hr_coef=h_fit["hitter_pzero_hr_coef"],
                hitter_power_cv_slope=h_fit["hitter_power_cv_slope"],
                hitter_power_ratio_mean=h_fit["hitter_power_ratio_mean"],
            )
            te_work = b_te.copy()
            te_work["proj_fd_mean"] = te_work["projection"]
            te_work["fd_player_id"] = [f"b_{i}" for i in range(len(te_work))]
            pids_b = te_work["fd_player_id"].tolist()
            for cal_obj, acc in (
                (cal_base, b_base_q),
                (cal_pzero, b_pzero_q),
                (cal_power, b_power_q),
                (cal_cap, b_cap_q),
                (cal_feat, b_feat_q),
            ):
                d_map = fit_player_distributions(te_work, calibration=cal_obj)
                acc.append(np.vstack([d_map[pid].ppf(qs) for pid in pids_b]))
            b_y.append(b_te["actual"].to_numpy(dtype=float))

        p_tr, p_te = arms[arms["date"].astype(str) != d], arms[arms["date"].astype(str) == d]
        if len(p_tr) >= 60 and len(p_te) > 0:
            p_fit = fit_pitcher_model(p_tr)
            # Legacy unbucketed fit on p_tr
            proj_tr = p_tr["projection"].to_numpy(dtype=float)
            resid_tr = p_tr["resid"].to_numpy(dtype=float)
            ov = float(np.sqrt(np.mean(resid_tr**2)))
            if len(proj_tr) >= 3 and float(np.std(proj_tr)) > 1e-6:
                sl0, ic0 = np.polyfit(proj_tr, np.abs(resid_tr) * np.sqrt(np.pi / 2.0), 1)
                sl0, ic0 = max(0.0, float(sl0)), max(1.0, float(ic0))
            else:
                sl0, ic0 = 0.0, max(1.0, ov)
            fac0 = ov / float(np.sqrt(np.mean((ic0 + sl0 * proj_tr) ** 2)))
            cal_p_base = SimulationCalibration(
                pitcher_sd_intercept=ic0 * fac0,
                pitcher_sd_slope=sl0 * fac0,
                pitcher_upper_sd=2.3,
                pitcher_starter_hard_cap=999.0,
                pitcher_short_leash_hard_cap=999.0,
                pitcher_opener_ip_threshold=0.0,
                pitcher_short_leash_ip_threshold=0.0,
            )
            cal_p_buck = SimulationCalibration(
                pitcher_sd_intercept=p_fit["pitcher_sd_intercept"],
                pitcher_sd_slope=p_fit["pitcher_sd_slope"],
                pitcher_upper_sd=2.3,
                pitcher_starter_hard_cap=999.0,
                pitcher_short_leash_hard_cap=999.0,
                pitcher_opener_sd=p_fit["pitcher_opener_sd"],
                pitcher_short_leash_sd=p_fit["pitcher_short_leash_sd"],
                pitcher_short_leash_upper_sd=2.3,
            )
            cal_p_cap = SimulationCalibration(
                pitcher_sd_intercept=ic0 * fac0,
                pitcher_sd_slope=sl0 * fac0,
                pitcher_upper_sd=p_fit["pitcher_upper_sd"],
                pitcher_starter_hard_cap=p_fit["pitcher_starter_hard_cap"],
                pitcher_short_leash_hard_cap=p_fit["pitcher_short_leash_hard_cap"],
                pitcher_opener_ip_threshold=0.0,
                pitcher_short_leash_ip_threshold=0.0,
            )
            cal_p_feat = SimulationCalibration(
                pitcher_sd_intercept=p_fit["pitcher_sd_intercept"],
                pitcher_sd_slope=p_fit["pitcher_sd_slope"],
                pitcher_upper_sd=p_fit["pitcher_upper_sd"],
                pitcher_starter_hard_cap=p_fit["pitcher_starter_hard_cap"],
                pitcher_opener_sd=p_fit["pitcher_opener_sd"],
                pitcher_short_leash_sd=p_fit["pitcher_short_leash_sd"],
                pitcher_short_leash_upper_sd=p_fit["pitcher_short_leash_upper_sd"],
                pitcher_short_leash_hard_cap=p_fit["pitcher_short_leash_hard_cap"],
            )
            te_p = p_te.copy()
            te_p["proj_fd_mean"] = te_p["projection"]
            te_p["fd_player_id"] = [f"p_{i}" for i in range(len(te_p))]
            pids_p = te_p["fd_player_id"].tolist()
            for cal_obj, acc in (
                (cal_p_base, p_base_q),
                (cal_p_buck, p_buck_q),
                (cal_p_cap, p_cap_q),
                (cal_p_feat, p_feat_q),
            ):
                d_map = fit_player_distributions(te_p, calibration=cal_obj)
                acc.append(np.vstack([d_map[pid].ppf(qs) for pid in pids_p]))
            p_y.append(p_te["actual"].to_numpy(dtype=float))

    out: Dict[str, float] = {}
    if b_y:
        qb = np.vstack(b_base_q)
        qf = np.vstack(b_feat_q)
        qpz = np.vstack(b_pzero_q)
        qpw = np.vstack(b_power_q)
        qcp = np.vstack(b_cap_q)
        y = np.concatenate(b_y)
        crps_base = _crps_from_quantiles(qb, y)
        crps_pzero = _crps_from_quantiles(qpz, y)
        crps_power = _crps_from_quantiles(qpw, y)
        crps_cap = _crps_from_quantiles(qcp, y)
        out["hitter_loso_crps_base"] = crps_base
        out["hitter_loso_crps_pzero"] = crps_pzero
        out["hitter_loso_crps_power_cv"] = crps_power
        out["hitter_loso_crps_upper_cap"] = crps_cap
        out["hitter_loso_crps_feat"] = _crps_from_quantiles(qf, y)
        out["accepted_hitter_feature_pzero"] = 1.0 if crps_pzero < crps_base else 0.0
        out["accepted_hitter_power_cv_slope"] = 1.0 if crps_power < crps_base else 0.0
        out["accepted_hitter_upper_sd_cap"] = 1.0 if crps_cap < crps_base else 0.0
        out["hitter_loso_p99_actual"] = float(np.quantile(y, 0.99))
        out["hitter_loso_p99_base"] = float(np.quantile(qb, 0.99))
        out["hitter_loso_p99_feat"] = float(np.quantile(qf, 0.99))
    if p_y:
        qb = np.vstack(p_base_q)
        qf = np.vstack(p_feat_q)
        qbk = np.vstack(p_buck_q)
        qcp = np.vstack(p_cap_q)
        y = np.concatenate(p_y)
        crps_base = _crps_from_quantiles(qb, y)
        crps_buck = _crps_from_quantiles(qbk, y)
        crps_cap = _crps_from_quantiles(qcp, y)
        out["pitcher_loso_crps_base"] = crps_base
        out["pitcher_loso_crps_buckets"] = crps_buck
        out["pitcher_loso_crps_hard_cap"] = crps_cap
        out["pitcher_loso_crps_feat"] = _crps_from_quantiles(qf, y)
        out["accepted_pitcher_innings_buckets"] = 1.0 if crps_buck < crps_base else 0.0
        out["accepted_pitcher_hard_cap"] = 1.0 if crps_cap < crps_base else 0.0
        out["pitcher_loso_p99_actual"] = float(np.quantile(y, 0.99))
        out["pitcher_loso_p99_base"] = float(np.quantile(qb, 0.99))
        out["pitcher_loso_p99_feat"] = float(np.quantile(qf, 0.99))
    return out


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------

def _pairs_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Every within-game pair of starters with its pair class and both residuals."""
    rows: List[tuple] = []
    rng = np.random.default_rng(0)
    for (date, game_pk), game in frame.groupby(["date", "game_pk"]):
        bats = game[game["player_type"] == "batter"]
        arms = game[game["player_type"] == "pitcher"]
        by_team = {team: grp for team, grp in bats.groupby("team_code")}
        for team, grp in by_team.items():
            values = grp[["slot", "resid"]].to_numpy(dtype=float)
            for i in range(len(values)):
                for j in range(i + 1, len(values)):
                    gap = abs(values[i, 0] - values[j, 0])
                    gap = min(gap, 9 - gap)
                    a, b = (values[i, 1], values[j, 1]) if rng.random() < 0.5 else (values[j, 1], values[i, 1])
                    rows.append((date, "teammates", int(gap), a, b))
        teams = list(by_team)
        if len(teams) == 2:
            left = by_team[teams[0]]["resid"].to_numpy(dtype=float)
            right = by_team[teams[1]]["resid"].to_numpy(dtype=float)
            for a in left:
                for b in right:
                    rows.append((date, "opposing_hitters", -1, a, b))
        for _, arm in arms.iterrows():
            for team, grp in by_team.items():
                if team == arm["opponent_code"]:
                    label = "pitcher_vs_opposing"
                elif team == arm["team_code"]:
                    label = "pitcher_own_hitters"
                else:
                    continue
                for b in grp["resid"].to_numpy(dtype=float):
                    rows.append((date, label, -1, float(arm["resid"]), b))
    return pd.DataFrame(rows, columns=["date", "pair_class", "order_gap", "a", "b"])


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 20 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def empirical_correlations(frame: pd.DataFrame, bootstrap_reps: int = 300, seed: int = 11) -> pd.DataFrame:
    """Measured fantasy-point correlation per pair class, with slate-clustered intervals."""
    pairs = _pairs_frame(frame)
    if pairs.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    dates = pairs["date"].unique()
    rows = []
    groups = [(label, grp) for label, grp in pairs.groupby("pair_class")]
    team = pairs[pairs["pair_class"] == "teammates"]
    for gap, grp in team.groupby("order_gap"):
        if len(grp) >= 200:
            groups.append((f"teammates_gap_{int(gap)}", grp))
    for label, grp in groups:
        estimate = _corr(grp["a"].to_numpy(), grp["b"].to_numpy())
        by_date = {date: sub[["a", "b"]].to_numpy() for date, sub in grp.groupby("date")}
        samples = []
        for _ in range(bootstrap_reps):
            pick = rng.choice(dates, size=len(dates), replace=True)
            stacked = [by_date[d] for d in pick if d in by_date]
            if not stacked:
                continue
            block = np.vstack(stacked)
            samples.append(_corr(block[:, 0], block[:, 1]))
        samples_arr = np.array([s for s in samples if np.isfinite(s)])
        rows.append(
            {
                "pair_class": label,
                "pairs": int(len(grp)),
                "correlation": estimate,
                "ci_low": float(np.percentile(samples_arr, 2.5)) if len(samples_arr) else float("nan"),
                "ci_high": float(np.percentile(samples_arr, 97.5)) if len(samples_arr) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _synthetic_slate(slot_means: Dict[int, float], pitcher_mean: float, games: int = 2) -> pd.DataFrame:
    rows = []
    for game in range(games):
        home, away = f"H{game}", f"A{game}"
        for team, opp in ((home, away), (away, home)):
            for slot in range(1, 10):
                rows.append(
                    {
                        "fd_player_id": f"{team}-b{slot}",
                        "full_name": f"{team} {slot}",
                        "player_type": "batter",
                        "team_code": team,
                        "opponent_code": opp,
                        "stack_key": team,
                        "game_key": "_vs_".join(sorted([team, opp])),
                        "batting_order_position": slot,
                        "stack_priority": "mid",
                        "vegas_game_total": 0.0,
                        "proj_fd_mean": float(slot_means.get(slot, 9.0)),
                        "salary": 3000,
                    }
                )
            rows.append(
                {
                    "fd_player_id": f"{team}-p",
                    "full_name": f"{team} P",
                    "player_type": "pitcher",
                    "team_code": team,
                    "opponent_code": opp,
                    "stack_key": team,
                    "game_key": "_vs_".join(sorted([team, opp])),
                    "batting_order_position": 0,
                    "stack_priority": "mid",
                    "vegas_game_total": 0.0,
                    "proj_fd_mean": float(pitcher_mean),
                    "salary": 8500,
                }
            )
    return pd.DataFrame(rows)


def simulated_correlations(
    calibration: SimulationCalibration,
    slot_means: Optional[Dict[int, float]] = None,
    pitcher_mean: float = 26.0,
    num_simulations: int = 40_000,
    seed: int = 5,
    correlation_config: Optional[CorrelationConfig] = None,
) -> Dict[str, float]:
    """Fantasy-point correlations the simulator produces for each pair class."""
    slot_means = slot_means or {slot: 9.0 for slot in range(1, 10)}
    slate = _synthetic_slate(slot_means, pitcher_mean)
    config = correlation_config or calibration.correlation_config()
    dists = fit_player_distributions(slate, calibration=calibration)
    model = build_correlation_matrix(slate, config)
    sim = simulate_slate(dists, model, num_simulations=num_simulations, seed=seed, use_antithetic=False)
    scores = pd.DataFrame(sim.scores, columns=sim.player_ids)
    corr = scores.corr().to_numpy()
    meta = slate.set_index("fd_player_id").loc[sim.player_ids]
    kind = meta["player_type"].to_numpy()
    team = meta["team_code"].to_numpy()
    opp = meta["opponent_code"].to_numpy()
    buckets: Dict[str, List[float]] = {label: [] for label in PAIR_CLASSES}
    buckets["cross_game_hitters"] = []
    count = len(sim.player_ids)
    for i in range(count):
        for j in range(i + 1, count):
            if kind[i] == "batter" and kind[j] == "batter":
                if team[i] == team[j]:
                    buckets["teammates"].append(corr[i, j])
                elif opp[i] == team[j]:
                    buckets["opposing_hitters"].append(corr[i, j])
                else:
                    buckets["cross_game_hitters"].append(corr[i, j])
            elif kind[i] != kind[j]:
                pitcher, hitter = (i, j) if kind[i] == "pitcher" else (j, i)
                if opp[pitcher] == team[hitter]:
                    buckets["pitcher_vs_opposing"].append(corr[i, j])
                elif team[pitcher] == team[hitter]:
                    buckets["pitcher_own_hitters"].append(corr[i, j])
    return {label: float(np.mean(values)) if values else float("nan") for label, values in buckets.items()}


_PARAMETER_FOR_CLASS = {
    "teammates": "teammate_base",
    "opposing_hitters": "same_game_opponent",
    "pitcher_vs_opposing": "pitcher_vs_opposing",
    "pitcher_own_hitters": "pitcher_own_hitters",
}


def fit_copula(
    calibration: SimulationCalibration,
    targets: Dict[str, float],
    slot_means: Optional[Dict[int, float]] = None,
    pitcher_mean: float = 26.0,
    iterations: int = 6,
    num_simulations: int = 40_000,
) -> SimulationCalibration:
    """Solve for latent correlations whose simulated output matches ``targets``."""
    fitted = SimulationCalibration.from_dict(calibration.to_dict())
    for label, parameter in _PARAMETER_FOR_CLASS.items():
        target = targets.get(label)
        if target is not None and np.isfinite(target):
            setattr(fitted, parameter, float(np.clip(target * 1.2, -0.6, 0.6)))
    for step in range(iterations):
        simulated = simulated_correlations(
            fitted, slot_means, pitcher_mean, num_simulations=num_simulations, seed=100 + step
        )
        for label, parameter in _PARAMETER_FOR_CLASS.items():
            target = targets.get(label)
            got = simulated.get(label)
            if target is None or not np.isfinite(target) or got is None or not np.isfinite(got):
                continue
            current = float(getattr(fitted, parameter))
            # Additive correction: stable near zero, where a ratio would blow up.
            updated = current + (float(target) - float(got))
            setattr(fitted, parameter, float(np.clip(updated, -0.6, 0.6)))
    for parameter in _PARAMETER_FOR_CLASS.values():
        setattr(fitted, parameter, round(float(getattr(fitted, parameter)), 3))
    return fitted


# ---------------------------------------------------------------------------
# Validation: does the simulator reproduce real stacks?
# ---------------------------------------------------------------------------

def _quantile_row(label: str, values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "source": label,
        "n": int(len(values)),
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
    }


def _simulate_games(
    frame: pd.DataFrame,
    calibration: Optional[SimulationCalibration],
    draws: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Simulate every real game; return pooled hitter, pitcher, team-sum and 4-stack scores."""
    work = frame.copy()
    work["proj_fd_mean"] = work["projection"]
    work["salary"] = np.where(work["player_type"] == "pitcher", 8500, 3000)
    work["stack_key"] = work["team_code"]
    work["game_key"] = work["game_pk"].astype(str)
    work["batting_order_position"] = work["slot"]
    work["stack_priority"] = "mid"
    if calibration is None:
        # Legacy model needs floor/ceiling: take the multipliers the 2026 projection code produced.
        legacy = compute_baseline_projections(work.drop(columns=["proj_fd_mean"]), config=ProjectionConfig())
        ratio_floor = (legacy["proj_fd_floor"] / legacy["proj_fd_mean"].replace(0, np.nan)).to_numpy()
        ratio_ceiling = (legacy["proj_fd_ceiling"] / legacy["proj_fd_mean"].replace(0, np.nan)).to_numpy()
        work["proj_fd_floor"] = work["proj_fd_mean"].to_numpy() * np.nan_to_num(ratio_floor, nan=0.8)
        work["proj_fd_ceiling"] = work["proj_fd_mean"].to_numpy() * np.nan_to_num(ratio_ceiling, nan=1.3)
        corr_config = CorrelationConfig()
    else:
        corr_config = calibration.correlation_config()
    pooled: Dict[str, List[np.ndarray]] = {"hitters": [], "pitchers": [], "team_sum": [], "stack4": []}
    for idx, (_, game) in enumerate(work.groupby(["date", "game_pk"])):
        game = game.drop_duplicates("fd_player_id").reset_index(drop=True)
        if (game["player_type"] == "batter").sum() < 8:
            continue
        dists = fit_player_distributions(game, calibration=calibration)
        model = build_correlation_matrix(game, corr_config)
        sim = simulate_slate(dists, model, num_simulations=draws, seed=seed + idx, use_antithetic=False)
        scores = sim.scores
        is_bat = (game["player_type"] == "batter").to_numpy()
        pooled["hitters"].append(scores[:, is_bat].ravel())
        if (~is_bat).any():
            pooled["pitchers"].append(scores[:, ~is_bat].ravel())
        for _, team_rows in game[is_bat].groupby("team_code"):
            if len(team_rows) < 9:
                continue
            cols = team_rows.index.to_numpy()
            pooled["team_sum"].append(scores[:, cols].sum(axis=1))
            top4 = team_rows.sort_values("slot").head(4).index.to_numpy()
            pooled["stack4"].append(scores[:, top4].sum(axis=1))
    return {key: np.concatenate(values) if values else np.array([]) for key, values in pooled.items()}


def validation_tables(
    frame: pd.DataFrame,
    calibration: SimulationCalibration,
    draws: int = 200,
    seed: int = 21,
) -> pd.DataFrame:
    """Real vs legacy-simulated vs calibrated-simulated score distributions."""
    bats = frame[frame["player_type"] == "batter"]
    arms = frame[frame["player_type"] == "pitcher"]
    real: Dict[str, np.ndarray] = {
        "hitters": bats["actual"].to_numpy(dtype=float),
        "pitchers": arms["actual"].to_numpy(dtype=float),
    }
    team_sums, stack_sums = [], []
    for _, team_rows in bats.groupby(["date", "game_pk", "team_code"]):
        if len(team_rows) < 9:
            continue
        team_sums.append(float(team_rows["actual"].sum()))
        stack_sums.append(float(team_rows.sort_values("slot").head(4)["actual"].sum()))
    real["team_sum"] = np.array(team_sums)
    real["stack4"] = np.array(stack_sums)

    legacy = _simulate_games(frame, None, draws, seed)
    fitted = _simulate_games(frame, calibration, draws, seed)
    rows = []
    for quantity in ("hitters", "pitchers", "team_sum", "stack4"):
        for label, source in (("actual", real), ("legacy_sim", legacy), ("calibrated_sim", fitted)):
            values = source.get(quantity, np.array([]))
            if len(values) == 0:
                continue
            row = {"quantity": quantity, **_quantile_row(label, values)}
            if quantity == "hitters":
                row["zero_rate"] = float((values <= 0).mean())
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

@dataclass
class CalibrationReport:
    calibration: SimulationCalibration
    correlations: pd.DataFrame
    simulated: Dict[str, float]
    validation: pd.DataFrame
    notes: Dict[str, float] = field(default_factory=dict)


def calibrate(
    player_games: pd.DataFrame,
    proj_col: str = DEFAULT_PROJECTION_COLUMN,
    validate: bool = True,
    num_simulations: int = 40_000,
    validation_draws: int = 200,
    copula_nu: int = 30,
) -> CalibrationReport:
    """Fit every simulator setting from real outcomes.

    ``copula_nu`` is fixed rather than fitted.  The hand-set value of 5 makes
    every player on the slate share one "wild night" factor, which produced a
    0.04 correlation between hitters in *different games* (measured: about
    0.01) and team-stack 99th percentiles about 10% above reality.  30 keeps
    a little joint-tail behaviour and matches real stack totals better.
    """
    frame = starters(player_games, proj_col)
    bats = frame[frame["player_type"] == "batter"]
    arms = frame[frame["player_type"] == "pitcher"]
    if len(bats) < 500 or len(arms) < 60:
        raise ValueError(
            f"Not enough outcomes to calibrate ({len(bats)} hitter starts, {len(arms)} pitcher starts). "
            "Run scripts/fetch_actuals.py and scripts/backtest_projections.py over more slates first."
        )
    hitter = fit_hitter_model(bats)
    pitcher = fit_pitcher_model(arms)
    correlations = empirical_correlations(frame)
    targets = {
        row["pair_class"]: float(row["correlation"])
        for _, row in correlations.iterrows()
        if row["pair_class"] in PAIR_CLASSES
    }
    slot_means = bats[bats["slot"].between(1, 9)].groupby("slot")["projection"].mean().to_dict()
    pitcher_mean = float(arms["projection"].mean())

    # Gate each feature term individually on LOSO-CV CRPS so non-improving terms are automatically dropped.
    cv_notes = loso_cv_marginals(frame) if frame["date"].nunique() >= 4 else {}

    use_feat_pzero = bool(hitter["hitter_use_feature_pzero"])
    power_cv_slope = float(hitter["hitter_power_cv_slope"])
    hitter_cap = float(hitter["hitter_upper_sd_cap"])
    if cv_notes:
        if cv_notes.get("accepted_hitter_feature_pzero", 1.0) < 0.5:
            use_feat_pzero = False
        if cv_notes.get("accepted_hitter_power_cv_slope", 1.0) < 0.5:
            power_cv_slope = 0.0
        if cv_notes.get("accepted_hitter_upper_sd_cap", 1.0) < 0.5:
            hitter_cap = float("inf")

    use_p_buckets = cv_notes.get("accepted_pitcher_innings_buckets", 1.0) >= 0.5 if cv_notes else True
    use_p_cap = cv_notes.get("accepted_pitcher_hard_cap", 1.0) >= 0.5 if cv_notes else True

    base = SimulationCalibration(
        hitter_zero_scale=hitter["hitter_zero_scale"],
        hitter_positive_cv=hitter["hitter_positive_cv"],
        hitter_positive_shift=hitter["hitter_positive_shift"],
        hitter_upper_sd_cap=hitter_cap,
        hitter_use_feature_pzero=use_feat_pzero,
        hitter_pzero_intercept=hitter["hitter_pzero_intercept"],
        hitter_pzero_proj_coef=hitter["hitter_pzero_proj_coef"],
        hitter_pzero_hit_coef=hitter["hitter_pzero_hit_coef"],
        hitter_pzero_hr_coef=hitter["hitter_pzero_hr_coef"],
        hitter_power_cv_slope=power_cv_slope,
        hitter_power_ratio_mean=hitter["hitter_power_ratio_mean"],
        pitcher_sd_intercept=pitcher["pitcher_sd_intercept"] if use_p_buckets else pitcher["pitcher_unbucketed_sd_intercept"],
        pitcher_sd_slope=pitcher["pitcher_sd_slope"] if use_p_buckets else pitcher["pitcher_unbucketed_sd_slope"],
        pitcher_opener_ip_threshold=2.5 if use_p_buckets else 0.0,
        pitcher_short_leash_ip_threshold=4.5 if use_p_buckets else 0.0,
        pitcher_upper_sd=pitcher["pitcher_upper_sd"] if use_p_cap else 2.3,
        pitcher_starter_hard_cap=pitcher["pitcher_starter_hard_cap"] if use_p_cap else 999.0,
        pitcher_opener_sd=pitcher["pitcher_opener_sd"],
        pitcher_short_leash_sd=pitcher["pitcher_short_leash_sd"],
        pitcher_short_leash_upper_sd=pitcher["pitcher_short_leash_upper_sd"] if use_p_cap else 2.3,
        pitcher_short_leash_hard_cap=pitcher["pitcher_short_leash_hard_cap"] if use_p_cap else 999.0,
        copula_nu=int(copula_nu),
        source=f"LOSO-CV gated to real box scores, projection column {proj_col}",
        slates_used=int(frame["date"].nunique()),
        hitter_starts=int(len(bats)),
        pitcher_starts=int(len(arms)),
        fitted_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    )
    fitted = fit_copula(base, targets, slot_means, pitcher_mean, num_simulations=num_simulations)
    simulated = simulated_correlations(fitted, slot_means, pitcher_mean, num_simulations=num_simulations, seed=999)
    validation = validation_tables(frame, fitted, draws=validation_draws) if validate else pd.DataFrame()
    notes = {
        "observed_hitter_zero_rate": hitter["observed_zero_rate"],
        "observed_hitter_sd": hitter["observed_sd"],
        "observed_pitcher_sd": pitcher["observed_sd"],
        "observed_pitcher_negative_rate": pitcher["observed_negative_rate"],
        **cv_notes,
    }
    return CalibrationReport(fitted, correlations, simulated, validation, notes)


__all__ = [
    "CalibrationReport",
    "PAIR_CLASSES",
    "calibrate",
    "empirical_correlations",
    "fit_copula",
    "fit_hitter_model",
    "fit_pitcher_model",
    "loso_cv_marginals",
    "simulated_correlations",
    "starters",
    "validation_tables",
]
