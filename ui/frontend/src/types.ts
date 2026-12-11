export interface SlateMeta {
  date: string;
  n_games: number;
  slate_profile: string;
  source_mode: string;
  n_candidates: number;
  total_entries: number;
  qc_passed: boolean;
  has_sim_matrices: boolean;
}

export interface PlayerExposureRow {
  fd_player_id: string;
  full_name: string;
  team_code: string;
  opponent_code: string;
  position: string;
  salary: number;
  proj_mean: number;
  proj_market: number;
  own_pct: number;
  port_pct: number;
  leverage: number;
  count: number;
  weather_flag: string;
  starter_tag: string;
  bpp_innings: number | null;
  stance_min: number;
  stance_max: number;
}

export interface StackMatrixRow {
  team: string;
  stack_4: number;
  stack_4_pct: number;
  stack_3: number;
  stack_3_pct: number;
  stack_2: number;
  stack_2_pct: number;
  total_stacked_pct: number;
}

export interface LineupRow {
  entry_id: string;
  contest_id: string;
  contest_name: string;
  entry_fee: number;
  sleeve: string;
  slots: string[];
  salary: number;
  proj_mean: number;
  ensemble_ev: number;
  oos_ev: number;
  win_pct: number;
  top1_pct: number;
  pitcher_name: string;
  primary_stack: string;
  lineup_key: string;
}

export interface SlateViewPayload {
  slate_date: string;
  selected_sleeve: string;
  sleeves: string[];
  slate_profile: string;
  n_games: number;
  alignment_ok: boolean;
  alignment_error: string | null;
  has_rebalancer: boolean;
  has_applied_draft?: boolean;
  has_pending_draft?: boolean;
  kpis: {
    entries: number;
    unique_lineups: number;
    buyin_dollars: number;
    ensemble_ev: number;
    oos_ev: number;
    win_pct: number;
    top1_pct: number;
    profit_pct: number;
    cvar10_dollars: number;
    unconfirmed_late_dollars: number;
    yellow_delay_dollars: number;
    pool_size: number;
    field_realism_note: string;
  };
  pitchers: PlayerExposureRow[];
  batters: PlayerExposureRow[];
  stack_matrix: StackMatrixRow[];
  lineups: LineupRow[];
}

export interface RebalanceResponse {
  sleeve: string;
  elapsed_ms: number;
  has_pending_draft: boolean;
  before: {
    ensemble_ev: number;
    oos_ev: number;
    profit_pct: number;
    top1_pct: number;
    cvar10_dollars: number;
    n_selected: number;
  };
  after: {
    ensemble_ev: number;
    oos_ev: number;
    profit_pct: number;
    top1_pct: number;
    cvar10_dollars: number;
    n_selected: number;
    unique_pitchers: number;
    unique_primary_stacks: number;
    max_pitcher_exp: number;
    max_batter_exp: number;
    max_stack_exp: number;
    oos_gate_relaxed: boolean;
    stance_floors_met: boolean;
    stance_caps_respected: boolean;
  };
  diff: {
    ensemble_ev: number;
    oos_ev: number;
    profit_pct: number;
    top1_pct: number;
    cvar10_dollars: number;
  };
  top_movers: Array<{
    fd_player_id: string;
    full_name: string;
    team_code: string;
    player_type: string;
    before_pct: number;
    after_pct: number;
    delta_pct: number;
  }>;
}

export interface StressTestResponse {
  sleeve: string;
  buyin_dollars: number;
  elapsed_ms: number;
  scenarios: Array<{
    scenario: string;
    description: string;
    ev_mult: number;
    roi_pct: number;
    profit_pct: number;
    top1_pct: number;
    cvar10_dollars: number;
  }>;
}

export interface ExportResponse {
  exported: boolean;
  qc_passed: boolean;
  export_path?: string;
  filename?: string;
  mode?: string;
  filled_entries: number;
  total_entries: number;
  hard_violations: string[];
  warnings: string[];
  grading_synced?: boolean;
  grading_csv?: string | null;
  grading_backup_csv?: string | null;
}

export interface LateSwapResponse {
  applied: boolean;
  export_path: string | null;
  filename: string | null;
  now_str: string;
  scratched_injected: string[];
  live_lineups_refreshed?: boolean;
  live_lineups_error?: string | null;
  entries_total: number;
  entries_swapped: number;
  entries_unchanged: number;
  slots_swapped: number;
  pool_repairs: number;
  reopt_upgrades: number;
  locked_slots_preserved: number;
  unresolved_entries: string[];
  qc_passed: boolean;
  qc_violations: string[];
  grading_synced?: boolean;
  grading_csv?: string | null;
  grading_backup_csv?: string | null;
}

export interface CopilotResponse {
  mode: string;
  model: string;
  answer: string;
  bullets: string[];
}

export interface SweatRoomPayload {
  slate_date: string;
  selected_sleeve: string;
  data_source: string;
  live_error: string | null;
  replay_pct: number;
  allowed_game_pks: number[];
  n_slate_games: number;
  n_unlocked_games: number;
  summary: {
    best_live_score: number;
    mean_live_score: number;
    p90_live_score: number;
    buyin_dollars: number;
    n_entries: number;
  };
  games: Array<{
    game_pk: number;
    away_team: string;
    home_team: string;
    away_runs: number;
    home_runs: number;
    status: string;
    state: string;
    inning: number;
    inning_half: string;
    pct_complete: number;
    is_locked: boolean;
    game_date_utc: string;
  }>;
  leaderboard: Array<{
    entry_id: string;
    contest_name: string;
    sleeve: string;
    entry_fee: number;
    pitcher_name: string;
    primary_stack: string;
    live_points: number;
    proj_final_points: number;
    outs_remaining: number;
    pas_remaining: number;
  }>;
  leverage_radar: Array<{
    fd_player_id: string;
    full_name: string;
    team_code: string;
    player_type: string;
    live_points: number;
    remaining_label: string;
    remaining_units: number;
    dollars_at_stake: number;
    port_pct: number;
    own_pct: number;
    leverage_pct: number;
    event_type: string;
    radar_score: number;
  }>;
  triage_alerts: Array<{
    fd_player_id: string;
    full_name: string;
    team_code: string;
    dollars_at_stake: number;
    starter_tag: string;
    weather_flag: string;
    injury: string;
  }>;
}

export interface ScoreboardPayload {
  db_exists: boolean;
  kpis: {
    graded_slates: number;
    total_entries: number;
    mean_pct_ceiling: number | null;
    mean_raw_bpp_rmse: number | null;
    mean_market_rmse: number | null;
    verified_net_pnl: number | null;
    ownership_refit_slates: number;
    ownership_refit_target: number;
    ownership_mean_mae_pct: number | null;
  };
  slates: Array<{
    date: string;
    entries: number;
    best_score: number;
    perfect_ceiling: number;
    pct_ceiling: number;
    mean_score: number;
    raw_bpp_rmse: number | null;
    market_anchored_rmse: number | null;
    verified_net_pnl: number | null;
  }>;
  rmse_trend: Array<{
    date: string;
    raw_bpp_rmse: number | null;
    market_anchored_rmse: number | null;
  }>;
  reviews: Array<{
    date: string;
    filename: string;
    markdown: string;
  }>;
}
