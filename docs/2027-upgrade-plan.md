# 2027 FanDuel MLB DFS Architecture & Engineering Plan

**Target Repo & Branch:** `/home/wallg/mlb-dfs-2027-rd` on `rd/mlb-2027-architecture` (cut from `offseason-review` `17d70c2`)
**Status:** Approved (`2026-12-06`)
**Hardware Target:** Local `NVIDIA GeForce RTX 5070` (12 GB VRAM, `torch 2.15.0+cu132`, automatic CPU fallback)
**Read-Only Reference Repos (NEVER modified):** `/home/wallg/dfs-sim-engine`, `/home/wallg/dfs-sim-gpu-rd`, `/home/wallg/dfs-command-center`, `/home/wallg/MLBDFSLineupOptimizer`, `/home/wallg/.hermes/`

---

## 1. Verified Baseline Facts

- Baseline test suite on `offseason-review` (`17d70c2`): `155 passed` under `/home/wallg/.venvs/dfs-win/bin/python` (Python 3.11.15).
- Local CUDA confirmed: `NVIDIA GeForce RTX 5070`, `torch 2.15.0+cu132`, `CUDA: True`.
- `data/backtest/player_games.csv.gz` holds 24 slates (`2026-07-19` to `2026-08-11`; `5,733` hitter starts, `648` pitcher starts) with 100% coverage of BPP hitter HR/Hit/SB probabilities and pitcher K/IP/QS/Win probabilities (`78%` Vegas coverage).
- `data/backtest/fd_salaries/` holds 27 real 2026 FanDuel MLB players-list CSVs covering 23 of the 24 backtest dates (`2026-07-19` to `2026-08-11`, excluding `2026-07-23`; `07-25`, `08-01`, and `08-10` contain multiple slate/version CSVs disambiguated deterministically to main-slate / latest `-v2`).
- Empirical MLB correlations (`data/backtest/sim_measured_correlations.csv`): teammates `+0.123` (flat across batting-order gap), opposing hitters `-0.010`, pitcher vs opposing hitters `-0.306`, pitcher vs own hitters `+0.055`.
- Current calibrated p99 tails (`data/backtest/sim_validation.csv`) run ~9-10% fat (`42.8` vs `39.0` hitters; `63.2` vs `58.0` pitchers) with projection-only shapes.
- Across 136,491 settled 2026 MLB props, BallparkPal did not beat market prices (Brier `0.1718` vs Kalshi `0.1703`) and BPP team totals ran ~6% hot while Vegas was unbiased.

---

## 2. Locked Architectural Decisions (All 5 Branches)

### Branch 1 — Data Strategy, Market Anchoring & Ownership Capture
- **Sources:** BallparkPal v1 API (baseline means + HR/Hit/SB/K/IP shape priors) + free MLB Stats API (confirmed lineups, game status, exact box scores) + sportsbook lines & player props (Odds API + `fanduelapi.com/props/mlb.md`: Pitcher Ks/Outs, Batter HR/TB/Hits/H+R+RBI) + vendor-agnostic projected-ownership CSV importer (automatic fallback to our structural ownership model when no vendor CSV is provided).
- **No Cargo-Cult Multipliers:** Kill manual projection-multiplier sliders permanently. Treat Raw BPP and Market-Anchored (Vegas team totals + sportsbook player props) as separate simulation regimes with ownership held fixed as the field's opinion.
- **Stances Workflow:** All human leans, fades, floors, and exposure caps live in `stances_YYYY-MM-DD.csv` (`Name,MinPct,MaxPct,Reason`).
- **Non-Blocking Ownership & Field Capture:** 1-command `scripts/ingest_fd_contest_export.py` ingests desktop FanDuel contest CSVs and/or third-party post-lock ownership CSVs on a realistic 2-3x/week cadence without ever blocking daily runs; persists `actual_ownership`, `field_duplication_profile`, `stack_shape_distribution`, and `salary_left_distribution` to `data/slates.db` and auto-refits `ownership_model.py` + `config/field_profile_<tier>.json`.

### Branch 2 — RTX 5070 GPU Sim Engine, Player-Specific Score Shapes & 4-Regime Ensemble
- **Runtime:** Dedicated repo-local `/home/wallg/mlb-dfs-2027-rd/.venv` managed by `uv` (`pyproject.toml` + `uv.lock`, Python 3.12, `torch+cu132`, `highspy`, `fastapi`) with `device="auto"` CUDA/CPU fallback. Leave `/home/wallg/.venvs/dfs-win` and `/home/wallg/dfs-sim-gpu-rd/.venv` untouched.
- **CV-Gated Player-Specific Marginals:** Compact feature-conditioned parametric distributions strictly gated by leave-one-slate-out CV across the 24 slates (drop any term that does not beat the 8-param baseline OOS on CRPS/tail calibration; fix fat p99 tails).
- **Opener & Short-Leash Pitcher Handling:**
  - **True Openers (`bpp_innings < 2.5`):** Hard-exclude from the `P` pool and flag as bullpen games for opposing stacks.
  - **Short-Leash Starters (`2.5 <= bpp_innings < 4.5`):** Eligible with compressed ceiling/QS tail + QC warning.
- **MLB 4-Regime GPU Ensemble + OOS Gate:**
  - `4 x 12,500 = 50,000` draws default (`100,000` toggleable): (1) Raw BPP (`mu=0`), (2) Raw BPP + variance-preserving MLB team-env + inverse opposing-SP shocks (`mu=1`, zero fake opposing-hitter correlation), (3) Market-Anchored (`mu=0`), (4) Market-Anchored + shocks (`mu=1`).
  - Graceful degradation: Regimes 3 & 4 fall back cleanly to Vegas team totals `market_ratio` when sportsbook player props are unavailable (historical backtests / early-morning runs), automatically layering player props once posted.
  - Unseen `10,000`-draw OOS gate run on **Market-Anchored + Shocks** (fresh seed).
- **GPU Kernel & Payout Matrix:** Per-game block-diagonal Iman-Conover on GPU, streaming chunked scoring (`<= 4 GB` VRAM) across `50k-200k` deduplicated lineups with exact vectorized duplicate-split EV across real FanDuel MLB contest curves (`nickel_150`, `quarter_150`, `small_mid_gpp`, `se_20max`) + optional custom payout ladders, retaining the compact `float32` `(S_joint x N_candidates)` payout matrix per tier for joint portfolio selection.

### Branch 3 — Field Realism, Unified Pipeline, Joint Selector & Multi-Contest Books
- **Vectorized Tier-Aware Field Generator:** Kill the 30% uniform-random tier and slow pandas loop. Build a fast vectorized NumPy 50k-100k MLB field generator:
  - Sample **Pitcher first (`>= $6,500` reliever floor)** before building correlated non-opposing stacks (`4-3-1`, `4-4`, `4-2-2`, `3-3-2`, `4-2-1-1`).
  - Enforce projection floor, realistic salary utilization, tier-specific sharp/rec mixes, and exact `field_counts` deduplication.
  - Guardrails: verify realized field ownership vs target `Own%` (flag if MAE > `1.5-2.0%`), flag `FIELD_TOO_WEAK` if mean candidate pool ROI > `+50%`, and auto-calibrate `config/field_profile_<tier>.json` from 2027 contest CSVs.
- **One Canonical Pipeline:** Consolidate all 3 conflicting 2026 paths into `ingest -> build_pool -> gpu_ensemble_sim -> select_portfolio -> qc_validate -> export_template` (`scripts/run_mlb_slate.py`); retire `build_dual_contest.py`'s non-simulated path.
- **Stratified HiGHS Candidate Pool (`2,000-3,000` uniques):** Use `highspy` (CBC fallback) in parallel stratified batches (noisy optimal + pitcher/stack contrarian batches + template diversity) with an **implied-total floor on contrarian stack batches** (`>= 4.0` runs or slate-median relative floor) and zero silent constraint drops.
- **Joint Concave-Utility Portfolio Selector:** Greedy Marginal Expected-Utility `E[log(B + W)]` over the retained `float32` `(S_joint x N_candidates)` payout matrix, executed **per sleeve scaled to real entry fees**, with exact correlated portfolio metrics (`P(win)`, `P(top1%)`, `P(profit > 0)`, EV, CVaR) and unseen OOS EV gate. Benchmarked head-to-head against Pure OOS-EV + Hard Exposure Caps on the 23 real-salary 2026 backtest slates before locking default `B`.
- **Dynamic Multi-Sleeve Books & Slate-Size Scaling:** Derive exact contest buckets and entry counts dynamically from the uploaded FanDuel `entries-upload-template.csv`. Stride-deal MME lineups by `(Pitcher, PrimaryStack)` across contests. Auto-scale profiles by slate size (`full_9_15`: 300 MME + optional Money/SE; `mid_5_8`: ~75-150 uniques; `small_2_4`: ~10-50 uniques with explicit controlled repeat cycling across contests rather than forcing bad stacks).

### Branch 4 — Daily In-Season Ops, Confirmed Lineups, Weather/PPD, Late-Swap & Grading
- **3-State Confirmed-Lineup Gate & Doubleheader Protection:** Always key MLB Stats API confirmed lineups by `(team, gamePk)` / game start time strictly at/after FD slate lock (never by `team` alone). `POSTED` teams hard-exclude all bench bats; `NOT YET POSTED` teams allow projected starters tagged `UNCONFIRMED_LATE`.
- **Latest-Start `UTIL` Invariant:** During export slot assignment, always place the latest-starting eligible hitter into `UTIL` whenever positionally legal.
- **Automated Frozen-Card Late-Swapper (`scripts/mlb_swap_scratches.py`):**
  - Positional `csv.reader` / `csv.writer` template handling (`col[0].isdigit()`, slots in cols `4-12`, duplicate `OF` headers and right-side player reference columns strictly preserved; never `csv.DictReader`).
  - Lock-time immutability (`--now`), default scratch/PPD-only surgical swaps (no churn on healthy bats unless `--reopt-ev-threshold` is explicitly passed), stack-preserving unlocked batter replacements, pre-lock PPD/SP pool repair matched to row sleeve, never overwrites frozen source card, hard `exit 0/1` validator gate.
- **Weather & Rainout/PPD Flags:** `GREEN / YELLOW_DELAY / RED_PPD` via MLB Stats API + optional `weather_flags_YYYY-MM-DD.csv` (zero wind/temp double-counting; protect Starting Pitchers on `YELLOW_DELAY`; hard-exclude `RED_PPD`).
- **Mandatory Next-Morning Headless Grader (`scripts/grade_mlb_slate.py`):**
  - Grades canonical `output/fd_portfolio_for_grading_<date>.csv` written at export time (never newest file by mtime).
  - Accent/suffix-stripped name matching (`Jr./Sr./II/III`, Latin accents) + exact `mlb_id` fallback, `--refresh`, and explicit PPD/SUSPENDED handling.
  - Exact HiGHS perfect legal lineup ceiling, costly fades (`<=5%`) & bust drags (`>=20%`), Raw BPP vs Market-Anchored RMSE, writes to `data/slates.db`, updates `output/season_scoreboard.md`. Never reports dollar P&L/ROI without `--history`.

### Branch 5 — Dedicated MLB Command Center UI (`127.0.0.1:8766`)
- **Dedicated Bloomberg-Grade Terminal (`ui/`):** FastAPI backend + React/Vite/Tailwind frontend served single-origin on `127.0.0.1:8766` (running cleanly alongside NFL Command Center on `:8765`). Archive/deprecate `dashboard/daily_workflow.py`.
- **Strict Execution Boundary:** Heavy compute stays strictly in CLI / Hermes (`fetch_live_data.py`, `run_mlb_slate.py`, `grade_mlb_slate.py`, `ingest_fd_contest_export.py`). UI reads pipeline outputs strictly read-only, runs `<2s` in-process Re-Balancing, Stress Testing, and Surgical Late-Swap previews, and writes validated FanDuel CSVs strictly to `exports/`.
- **Production Guardrails:**
  1. Strict local CORS (`http://127.0.0.1:8766`, `http://localhost:8766` only — optional `--host` flag in `ui/start.sh`).
  2. Deterministic `$0` Python Copilot by default; optional `GEMINI_API_KEY` uses live `gemini-3.1-flash-lite` via `x-goog-api-key` header (never deprecated `gemini-2.5-*` or `?key=`).
  3. Live MLB Stats API Sweat Room strictly filters to active slate `gamePks` and asserts exact pool-to-sim row/key alignment on reload.

---

## 3. Zero-Tolerance FanDuel MLB Classic Invariants

Every exported upload CSV and post-swap CSV must pass with `0` violations:
1. Exact 9 slots `['P','C/1B','2B','3B','SS','OF','OF','OF','UTIL']`, `$35,000` cap, 1 Pitcher + 8 Hitters.
2. Max 4 hitters from one team; `0` hitters facing lineup's own Pitcher.
3. `0` true openers (`bpp_innings < 2.5`) in `P`; `0` confirmed-out/bench bats on posted teams; `0` `RED_PPD` players.
4. `0` intra-contest duplicate lineups.
5. `latest-start UTIL` satisfied whenever positionally legal.
6. Positional FanDuel template integrity preserved (`col[0].isdigit()`, cols `4-12`, duplicate `OF` headers, right-side player reference columns).

---

## 4. Phased Delivery Plan & `DONE WHEN` Gates

Every phase closes with real terminal test/benchmark output, an atomic commit on `rd/mlb-2027-architecture`, and independent read-only `@verifier` `ACCEPT`.

### Phase 1 — Runtime, 23-Slate Real-Salary Backtest Harness & HiGHS Solver Foundation
- **Files:** `docs/2027-upgrade-plan.md`, `.gitignore`, `pyproject.toml` + `uv.lock` + `.venv`, `src/slate_optimizer/analysis/backtest_salaries.py`, `src/slate_optimizer/analysis/portfolio_backtest.py`, `scripts/run_2026_portfolio_backtest.py`, `src/slate_optimizer/optimizer/solver.py`, `tests/analysis/test_backtest_salaries.py`, `tests/test_highs_solver.py`.
- **DONE WHEN:**
  1. Repo-local `.venv` verifies `torch.cuda.is_available() == True` (`RTX 5070`) and `highspy` working.
  2. All 23 real-salary backtest slates join cleanly (`>= 97%` starter match rate) and `run_2026_portfolio_backtest.py` outputs baseline metrics.
  3. Full `pytest` passes (`155` existing + new tests, `0` PuLP deprecation warnings), atomic commit on `rd/mlb-2027-architecture`, `@verifier` `ACCEPT`.

### Phase 2 — CV-Gated Score Shapes, Sportsbook Props, Vectorized Field & RTX 5070 GPU Ensemble Kernel
- **Files:** `src/slate_optimizer/simulation/{calibration.py,distributions.py,field_generator_fast.py,gpu_kernel.py}`, `src/slate_optimizer/analysis/sim_structure.py`, `scripts/calibrate_simulation.py`, `src/slate_optimizer/ingestion/{mlb_props_api.py,ownership_vendor.py}`, `scripts/fetch_mlb_props.py`, parity/CV/field tests.
- **DONE WHEN:**
  1. Leave-one-slate-out CV confirms retained feature terms beat the 8-param baseline OOS and pull hitter/pitcher p99 tails within target bounds; `<2.5 IP` true openers hard-excluded.
  2. CUDA-vs-CPU parity passes to `1e-5`; `50k` 4-regime ensemble + `10k` OOS against `100k` field x `2,500` candidates runs in `<= 25s` and `<= 4 GB` VRAM; field realized-own MAE `<= 2.0%` and pool ROI realistic (`< +50%`).
  3. Full `pytest` passes, atomic commit on `rd/mlb-2027-architecture`, `@verifier` `ACCEPT`.

### Phase 3 — Unified Canonical Pipeline, Joint Utility Selector & Multi-Book Export
- **Files:** `src/slate_optimizer/optimizer/{pool_builder.py,stances.py,slate_profiles.py,export.py}`, `src/slate_optimizer/simulation/joint_selector.py`, `scripts/{run_mlb_slate.py,portfolio_qc_mlb.py}`, deprecation wrapper in `scripts/build_dual_contest.py`, unit & integration tests.
- **DONE WHEN:**
  1. 23-slate real-salary head-to-head benchmark compares Joint Concave-Utility `E[log(B+W)]` vs Pure OOS-EV + Hard Caps vs 2026 Legacy Baseline and locks data-validated `B` per sleeve.
  2. End-to-end `run_mlb_slate.py` + `portfolio_qc_mlb.py` completes with `0` FanDuel MLB invariant violations on Mar 26 and a 2026 Jul/Aug backtest slate.
  3. Full `pytest` passes, atomic commit on `rd/mlb-2027-architecture`, `@verifier` `ACCEPT`.

### Phase 4 — In-Season Ops: Confirmed-Lineup Gate, Surgical Late-Swap & Mandatory Grading Loop
- **Files:** `src/slate_optimizer/ingestion/{mlb_lineups_api.py,slate_builder.py,preflight.py}`, `scripts/{mlb_swap_scratches.py,grade_mlb_slate.py,ingest_fd_contest_export.py}`, unit & integration tests.
- **DONE WHEN:**
  1. Doubleheader-safe `(team, gamePk)` starter gate, weather flags, and `mlb_swap_scratches.py` pass simulated late-scratch, post-lock West Coast scratch, and pre-lock PPD tests with `exit 0` and `0` template corruption.
  2. `grade_mlb_slate.py` grades a real 2026 backtest portfolio end-to-end, populates `data/slates.db`, writes `output/season_scoreboard.md`, and passes accent/suffix + PPD/suspended tests.
  3. Full `pytest` passes, atomic commit on `rd/mlb-2027-architecture`, `@verifier` `ACCEPT`.

### Phase 5 — Dedicated MLB Command Center UI (`127.0.0.1:8766`)
- **Files:** `ui/backend/app/*`, `ui/backend/tests/*`, `ui/frontend/*`, `ui/start.sh`, legacy deprecation banner in `dashboard/daily_workflow.py`.
- **DONE WHEN:**
  1. Single-origin `http://127.0.0.1:8766` serves built React bundle + `/api/*` with strict local CORS, `<2s` Re-Balancer, deterministic `$0` Copilot (optional `gemini-3.1-flash-lite` via `x-goog-api-key`), `gamePk`-filtered Live MLB Sweat Room, Season Scoreboard, and validated `exports/` CSVs (`0` violations).
  2. Backend `pytest`, frontend `typecheck` + `build`, headless Chrome DevTools smoke check, and full repo `pytest` pass cleanly.
  3. Atomic commit on `rd/mlb-2027-architecture`, `@verifier` `ACCEPT`.
