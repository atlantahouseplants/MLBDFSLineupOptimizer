"""Simulation package for probabilistic contest modeling."""
from .calibration import (
    DEFAULT_SIM_CALIBRATION_PATH,
    SimulationCalibration,
    load_simulation_calibration,
    save_simulation_calibration,
)
from .config import SimulationConfig
from .contest_simulator import ContestSimResult, LineupSimResult, simulate_contest
from .contest_type import (
    CONTEST_TYPE_PROFILES,
    ContestTypeProfile,
    apply_contest_type_to_state,
    payout_top_heaviness,
    recommend_contest_type_profile,
)
from .correlation import CorrelationConfig, CorrelationModel, build_correlation_matrix
from .distributions import PlayerDistribution, fit_player_distributions
from .duplication import DuplicationEstimate, estimate_duplication_dict, estimate_lineup_duplication
from .field_simulator import FieldQualityMix, FieldRealismProfile, SimulatedField, simulate_field
from .field_generator_fast import (
    CANONICAL_FIELD_TIERS,
    FastFieldResult,
    MLBFieldTierProfile,
    check_field_too_weak,
    generate_mlb_field_fast,
    load_field_tier_profile,
)
from .gpu_kernel import (
    CANONICAL_MLB_CURVE_SPECS,
    MLBContestSimResult,
    build_mlb_game_specs,
    run_mlb_ensemble_gpu,
    score_mlb_contest_cpu_reference,
    score_mlb_contest_torch,
)
from .joint_selector import (
    DEFAULT_SLEEVE_B_MULT,
    JointPortfolioResult,
    SleeveUtilityConfig,
    select_portfolio_joint_utility,
    select_portfolio_pure_ev,
)
from .field_learning import (
    FieldDuplicationProfile,
    compute_actual_ownership,
    extract_contest_lineup_players,
    learn_field_duplication_profile,
    load_field_duplication_profile,
    match_lineups_to_contest_entries,
    save_field_duplication_profile,
)
from .lineup_selector import PortfolioSelection, select_portfolio
from .ownership_scenarios import DEFAULT_OWNERSHIP_SCENARIOS, OwnershipScenario, apply_ownership_scenario_metrics
from .payouts import (
    DEFAULT_PAYOUT_LADDER_TEXT,
    PayoutBand,
    parse_payout_ladder_dataframe,
    parse_payout_ladder_text,
    payout_ladder_to_dicts,
    payout_ladder_to_text,
)
from .risk_budget import RISK_BUDGET_PROFILES, RiskBudgetProfile, apply_risk_budget_to_state
from .slate_simulator import SlateSimulation, simulate_slate
from .variance_reduction import (
    antithetic_uniforms,
    control_variate_adjustment,
    stratified_uniforms,
)

__all__ = [
    "SimulationConfig",
    "DEFAULT_SIM_CALIBRATION_PATH",
    "SimulationCalibration",
    "load_simulation_calibration",
    "save_simulation_calibration",
    "PlayerDistribution",
    "fit_player_distributions",
    "DuplicationEstimate",
    "estimate_duplication_dict",
    "estimate_lineup_duplication",
    "CorrelationConfig",
    "CONTEST_TYPE_PROFILES",
    "ContestTypeProfile",
    "apply_contest_type_to_state",
    "payout_top_heaviness",
    "recommend_contest_type_profile",
    "CorrelationModel",
    "build_correlation_matrix",
    "SlateSimulation",
    "simulate_slate",
    "SimulatedField",
    "FieldQualityMix",
    "FieldRealismProfile",
    "simulate_field",
    "CANONICAL_FIELD_TIERS",
    "FastFieldResult",
    "MLBFieldTierProfile",
    "check_field_too_weak",
    "generate_mlb_field_fast",
    "load_field_tier_profile",
    "CANONICAL_MLB_CURVE_SPECS",
    "MLBContestSimResult",
    "build_mlb_game_specs",
    "run_mlb_ensemble_gpu",
    "score_mlb_contest_cpu_reference",
    "score_mlb_contest_torch",
    "DEFAULT_SLEEVE_B_MULT",
    "JointPortfolioResult",
    "SleeveUtilityConfig",
    "select_portfolio_joint_utility",
    "select_portfolio_pure_ev",
    "FieldDuplicationProfile",
    "compute_actual_ownership",
    "extract_contest_lineup_players",
    "learn_field_duplication_profile",
    "load_field_duplication_profile",
    "match_lineups_to_contest_entries",
    "save_field_duplication_profile",
    "LineupSimResult",
    "ContestSimResult",
    "simulate_contest",
    "PortfolioSelection",
    "select_portfolio",
    "DEFAULT_OWNERSHIP_SCENARIOS",
    "OwnershipScenario",
    "apply_ownership_scenario_metrics",
    "RISK_BUDGET_PROFILES",
    "RiskBudgetProfile",
    "apply_risk_budget_to_state",
    "DEFAULT_PAYOUT_LADDER_TEXT",
    "PayoutBand",
    "parse_payout_ladder_dataframe",
    "parse_payout_ladder_text",
    "payout_ladder_to_dicts",
    "payout_ladder_to_text",
    "antithetic_uniforms",
    "stratified_uniforms",
    "control_variate_adjustment",
]
