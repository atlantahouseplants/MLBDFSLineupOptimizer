"""Simulation settings fitted to real box-score outcomes with LOSO-CV gating.

2027 Phase 2 upgrade over the 8-parameter 2026 baseline:
- Hitters: Hurdle-Gamma with CV-validated logistic zero-rate conditioned on
  (projection, hit_prob, hr_prob), power-ratio (hr_prob / hit_prob) dispersion
  adjustment separating sluggers from contact bats, and a 3.2-SD upper tail cap
  that pulls hitter p99 in line with real baseball (39.0 actual vs 42.8 legacy).
- Pitchers: Explicit innings-bucketed regimes:
    * true opener    (bpp_innings < 2.5): hard-excluded from P pool, flagged as
      bullpen game for opposing stacks, compressed opener SD (~5.4).
    * short-leash    (2.5 <= bpp_innings < 4.5): eligible with compressed SD and
      upper cap (~50 FD pts) + QC warning.
    * full starter   (bpp_innings >= 4.5 or unknown): starter-only linear SD
      (uncontaminated by openers) and physical ceiling cap (~62 FD pts) pulling
      pitcher p99 from 63.2 to ~58.1 vs 58.0 actual.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, Optional

from .correlation import CorrelationConfig

DEFAULT_SIM_CALIBRATION_PATH = Path(__file__).resolve().parents[3] / "config" / "simulation_calibration.json"

PitcherRole = Literal["opener", "short_leash", "starter"]


@dataclass
class SimulationCalibration:
    # Hitter hurdle model (base fallback + CV-gated feature terms).
    hitter_zero_scale: float = 6.1
    hitter_zero_min: float = 0.05
    hitter_zero_max: float = 0.60
    hitter_positive_cv: float = 0.761
    hitter_positive_shift: float = 3.0
    hitter_upper_sd_cap: float = 3.2
    # Feature-conditioned hitter p_zero (logistic on proj, hit_prob, hr_prob).
    hitter_use_feature_pzero: bool = True
    hitter_pzero_intercept: float = 1.2215
    hitter_pzero_proj_coef: float = -0.1966
    hitter_pzero_hit_coef: float = -1.3764
    hitter_pzero_hr_coef: float = 1.2670
    # Feature-conditioned hitter positive dispersion via power_ratio = hr_prob / hit_prob.
    hitter_power_cv_slope: float = 0.35
    hitter_power_ratio_mean: float = 0.208
    hitter_cv_min: float = 0.58
    hitter_cv_max: float = 0.98

    # Pitcher innings-bucketed truncated-normal model.
    pitcher_sd_intercept: float = 12.085
    pitcher_sd_slope: float = 0.1068
    pitcher_lower_bound: float = -20.0
    pitcher_upper_sd: float = 2.1
    pitcher_starter_hard_cap: float = 62.0
    pitcher_opener_ip_threshold: float = 2.5
    pitcher_short_leash_ip_threshold: float = 4.5
    pitcher_opener_sd: float = 5.35
    pitcher_opener_lower_bound: float = -12.0
    pitcher_opener_hard_cap: float = 22.0
    pitcher_short_leash_sd: float = 12.72
    pitcher_short_leash_lower_bound: float = -18.0
    pitcher_short_leash_upper_sd: float = 1.8
    pitcher_short_leash_hard_cap: float = 50.0

    # Copula parameters (latent correlations that reproduce measured fantasy-point correlations).
    teammate_base: float = 0.137
    teammate_adjacent_bonus: float = 0.0
    same_game_opponent: float = -0.018
    pitcher_own_hitters: float = 0.06
    pitcher_vs_opposing: float = -0.333
    copula_nu: int = 30

    # Provenance.
    source: str = "defaults"
    slates_used: int = 0
    hitter_starts: int = 0
    pitcher_starts: int = 0
    fitted_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "SimulationCalibration":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})

    # -- hitters ---------------------------------------------------------
    def hitter_zero_probability(
        self,
        projection: float,
        hit_prob: Optional[float] = None,
        hr_prob: Optional[float] = None,
    ) -> float:
        """Chance a starting hitter scores exactly zero FanDuel points."""
        if projection <= 0:
            return 1.0
        shift = max(0.0, float(self.hitter_positive_shift))
        use_feat = (
            bool(self.hitter_use_feature_pzero)
            and hit_prob is not None
            and hr_prob is not None
            and math.isfinite(float(hit_prob))
            and math.isfinite(float(hr_prob))
            and float(hit_prob) > 0.0
        )
        if use_feat:
            hp = min(max(float(hit_prob), 0.05), 0.98)
            hrp = min(max(float(hr_prob), 0.0), 0.60)
            z = (
                float(self.hitter_pzero_intercept)
                + float(self.hitter_pzero_proj_coef) * float(projection)
                + float(self.hitter_pzero_hit_coef) * hp
                + float(self.hitter_pzero_hr_coef) * hrp
            )
            z = min(max(z, -20.0), 20.0)
            base = 1.0 / (1.0 + math.exp(-z))
        else:
            base = math.exp(-float(projection) / max(float(self.hitter_zero_scale), 1e-6))
        base = min(max(base, self.hitter_zero_min), self.hitter_zero_max)
        needed = 1.0 - float(projection) / (shift + 0.5)
        return float(min(0.995, max(base, needed)))

    def hitter_effective_cv(
        self,
        hit_prob: Optional[float] = None,
        hr_prob: Optional[float] = None,
    ) -> float:
        """Positive-score CV, optionally conditioned on power_ratio = hr_prob / hit_prob."""
        cv = float(self.hitter_positive_cv)
        if (
            abs(float(self.hitter_power_cv_slope)) > 1e-9
            and hit_prob is not None
            and hr_prob is not None
            and math.isfinite(float(hit_prob))
            and math.isfinite(float(hr_prob))
            and float(hit_prob) > 0.05
        ):
            power_ratio = min(max(float(hr_prob) / float(hit_prob), 0.0), 0.80)
            cv = cv + float(self.hitter_power_cv_slope) * (power_ratio - float(self.hitter_power_ratio_mean))
            cv = min(max(cv, float(self.hitter_cv_min)), float(self.hitter_cv_max))
        return max(0.05, cv)

    def hitter_parameters(
        self,
        projection: float,
        volatility_scale: float = 1.0,
        hit_prob: Optional[float] = None,
        hr_prob: Optional[float] = None,
    ) -> tuple[float, float, float, float]:
        """(p_zero, gamma shape, gamma scale, shift) for a hitter's hurdle distribution."""
        projection = max(float(projection), 0.0)
        shift = max(0.0, float(self.hitter_positive_shift))
        p_zero = self.hitter_zero_probability(projection, hit_prob=hit_prob, hr_prob=hr_prob)
        if projection <= 0 or p_zero >= 0.995:
            return 0.995, 1.0, 0.5, shift
        mean_positive = projection / (1.0 - p_zero)
        excess_mean = max(mean_positive - shift, 0.25)
        eff_cv = self.hitter_effective_cv(hit_prob=hit_prob, hr_prob=hr_prob)
        sd_positive = max(eff_cv * mean_positive * max(volatility_scale, 0.05), 0.05)
        shape = (excess_mean / sd_positive) ** 2
        scale = sd_positive**2 / excess_mean
        return p_zero, shape, scale, shift

    def hitter_upper_cap(
        self,
        projection: float,
        volatility_scale: float = 1.0,
        hit_prob: Optional[float] = None,
        hr_prob: Optional[float] = None,
    ) -> float:
        """Physical upper tail cap for a hitter's positive hurdle distribution."""
        cap_sd = float(self.hitter_upper_sd_cap)
        if cap_sd <= 0.0 or not math.isfinite(cap_sd):
            return float("inf")
        p_zero, shape, scale, shift = self.hitter_parameters(
            projection, volatility_scale=volatility_scale, hit_prob=hit_prob, hr_prob=hr_prob
        )
        pos_mean = shift + shape * scale
        pos_sd = math.sqrt(max(shape, 1e-6)) * scale
        return float(pos_mean + cap_sd * pos_sd)

    # -- pitchers --------------------------------------------------------
    @staticmethod
    def _is_explicitly_non_probable(
        probable_pitcher: Optional[object] = None,
        starter_tag: Optional[str] = None,
    ) -> bool:
        if starter_tag is not None:
            stag = str(starter_tag).strip().upper()
            if stag == "NON_PROBABLE_SP":
                return True
        if probable_pitcher is not None:
            if isinstance(probable_pitcher, (bool,)):
                return not probable_pitcher
            txt = str(probable_pitcher).strip().upper()
            if txt in ("NO", "N", "FALSE", "0"):
                return True
        return False

    def classify_pitcher_role(
        self,
        bpp_innings: Optional[float],
        *,
        salary: Optional[float] = None,
        probable_pitcher: Optional[object] = None,
        starter_tag: Optional[str] = None,
    ) -> PitcherRole:
        """Classify pitcher into true opener (<2.5 IP), short-leash (2.5-4.5 IP), or starter.

        When ``bpp_innings`` is missing (``None`` / ``NaN`` / ``<= 0``), non-probable
        pitchers or cheap pitchers (``< $7,000``) are treated as ``opener`` /
        ``short_leash`` rather than defaulting to a full 5.0 IP starter.
        """
        ip: Optional[float] = None
        if bpp_innings is not None:
            try:
                val = float(bpp_innings)
                if math.isfinite(val) and val > 0.0:
                    ip = val
            except (TypeError, ValueError):
                ip = None

        if ip is None:
            if self._is_explicitly_non_probable(probable_pitcher=probable_pitcher, starter_tag=starter_tag):
                return "opener"
            if salary is not None:
                try:
                    sal = float(salary)
                    if math.isfinite(sal) and 0.0 < sal < 7_000.0:
                        return "opener" if sal < 6_000.0 else "short_leash"
                except (TypeError, ValueError):
                    pass
            return "starter"

        if ip < float(self.pitcher_opener_ip_threshold):
            return "opener"
        if ip < float(self.pitcher_short_leash_ip_threshold):
            return "short_leash"
        return "starter"

    def pitcher_sd(
        self,
        projection: float,
        volatility_scale: float = 1.0,
        bpp_innings: Optional[float] = None,
        *,
        salary: Optional[float] = None,
        probable_pitcher: Optional[object] = None,
        starter_tag: Optional[str] = None,
    ) -> float:
        role = self.classify_pitcher_role(
            bpp_innings,
            salary=salary,
            probable_pitcher=probable_pitcher,
            starter_tag=starter_tag,
        )
        vol = max(volatility_scale, 0.05)
        if role == "opener":
            return float(max(self.pitcher_opener_sd, 1.5) * vol)
        if role == "short_leash":
            return float(max(self.pitcher_short_leash_sd, 2.0) * vol)
        sd = self.pitcher_sd_intercept + self.pitcher_sd_slope * max(float(projection), 0.0)
        return float(max(sd, 2.0) * vol)

    def pitcher_parameters(
        self,
        projection: float,
        volatility_scale: float = 1.0,
        bpp_innings: Optional[float] = None,
        *,
        salary: Optional[float] = None,
        probable_pitcher: Optional[object] = None,
        starter_tag: Optional[str] = None,
    ) -> tuple[float, float, float, PitcherRole]:
        """Return (sd, lower_bound, upper_bound, pitcher_role) for a pitcher."""
        role = self.classify_pitcher_role(
            bpp_innings,
            salary=salary,
            probable_pitcher=probable_pitcher,
            starter_tag=starter_tag,
        )
        sd = self.pitcher_sd(
            projection,
            volatility_scale=volatility_scale,
            bpp_innings=bpp_innings,
            salary=salary,
            probable_pitcher=probable_pitcher,
            starter_tag=starter_tag,
        )
        proj = float(projection)
        if role == "opener":
            lower = float(self.pitcher_opener_lower_bound)
            upper = min(proj + 2.0 * sd, float(self.pitcher_opener_hard_cap))
        elif role == "short_leash":
            lower = float(self.pitcher_short_leash_lower_bound)
            upper = min(
                proj + float(self.pitcher_short_leash_upper_sd) * sd,
                float(self.pitcher_short_leash_hard_cap),
            )
        else:
            lower = float(self.pitcher_lower_bound)
            upper = min(
                proj + float(self.pitcher_upper_sd) * sd,
                float(self.pitcher_starter_hard_cap),
            )
        # Ensure upper bound stays cleanly above lower bound & projection
        upper = max(upper, proj + 1.0, lower + 2.0)
        return sd, lower, upper, role

    # -- correlation -----------------------------------------------------
    def correlation_config(self) -> CorrelationConfig:
        """Copula settings matching the measured correlations."""
        return CorrelationConfig(
            teammate_base=float(self.teammate_base),
            teammate_adjacent_bonus=float(self.teammate_adjacent_bonus),
            same_game_opponent=float(self.same_game_opponent),
            pitcher_own_hitters=float(self.pitcher_own_hitters),
            pitcher_vs_opposing=float(self.pitcher_vs_opposing),
            cross_game=0.0,
            copula_nu=int(self.copula_nu),
            stack_priority_bonus=0.0,
            vegas_scale_floor=1.0,
            vegas_scale_cap=1.0,
        )


def load_simulation_calibration(path: Path | str | None = None) -> Optional[SimulationCalibration]:
    """Fitted simulation settings, or ``None`` when no calibration file exists."""
    target = Path(path) if path else DEFAULT_SIM_CALIBRATION_PATH
    if not target.exists():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    try:
        return SimulationCalibration.from_dict(payload)
    except (TypeError, ValueError):
        return None


def save_simulation_calibration(calibration: SimulationCalibration, path: Path | str | None = None) -> None:
    target = Path(path) if path else DEFAULT_SIM_CALIBRATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8")


__all__ = [
    "DEFAULT_SIM_CALIBRATION_PATH",
    "PitcherRole",
    "SimulationCalibration",
    "load_simulation_calibration",
    "save_simulation_calibration",
]
