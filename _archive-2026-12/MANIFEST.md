# Archive Manifest — `_archive-2026-12/`

Staged during Sprint 1 MLB 2027 audit remediation (Audit Item #10) on branch `rd/mlb-2027-architecture`.
None of these files are imported or referenced by the canonical 2027 MLB DFS pipeline (`scripts/run_mlb_slate.py`, `scripts/portfolio_qc_mlb.py`, `scripts/mlb_swap_scratches.py`, `scripts/grade_mlb_slate.py`, `ui/`), the active test suite (`tests/`, `ui/backend/tests/`), or Hermes production paths.

Files were moved here with `git mv` (not deleted outright) so full git history and instant rollback remain available.

## Relocated Test Fixture (Not Archived)
- `FanDuel-MLB-2026-03-26-127566-entries-upload-template.csv` -> `tests/fixtures/FanDuel-MLB-2026-03-26-127566-entries-upload-template.csv`
  - Referenced by `tests/optimizer/test_export_and_qc_gate.py` and `tests/optimizer/test_pool_builder_and_profiles.py` (updated).

## Archived Items

### 1. Root Clutter (`_archive-2026-12/root/` — 18 files)
- `Ballpark DFS Optimizer  Ballpark Pal (2).xlsx`
- `BallparkPal_Batters (97).xlsx`
- `BallparkPal_Games - 2026-03-25T174220.372.xlsx`
- `BallparkPal_Pitchers (96).xlsx`
- `BallparkPal_Teams (92).xlsx`
- `FanDuel-MLB-2026 EDT-03 EDT-26 EDT-127566-players-list.csv`
- `cleaned_players_list.csv`
- `preprocessed_players_list.csv`
- `Untitled.ipynb`
- `temp_ps_script`
- `ensure_dashboard_running.ps1`
- `run_dashboard.bat`
- `run_dashboard.sh`
- `start_dashboard_detached.bat`
- `requirements.txt` (superseded by `pyproject.toml` + `uv.lock`)
- `V2_PLAN.md`
- `SIMULATION_GUIDE.md`
- `SIMULATION_PRD.md`

### 2. Legacy UI / Web Directories (`_archive-2026-12/`)
- `static/`
- `templates/`
- `.streamlit/`

### 3. Legacy Docs (`_archive-2026-12/docs/` — 3 files)
- `docs/AUDIT_FINDINGS_20260705.md`
- `docs/DAILY_WORKFLOW_GUIDE.md`
- `docs/OPTIMIZER_AUDIT_AND_BUILD_PROMPT.md`

### 4. Legacy Configs (`_archive-2026-12/config/` — 2 files)
- `config/2game_slate.json`
- `config/optimizer_settings.json`

### 5. Legacy Unreferenced Scripts (`_archive-2026-12/scripts/` — 14 files)
- `scripts/generate_projections.py`
- `scripts/ingest_ballparkpal.py`
- `scripts/run_full_pipeline.py`
- `scripts/adjust_projections.py`
- `scripts/export_fanduel_upload.py`
- `scripts/compute_leverage.py`
- `scripts/prepare_optimizer_dataset.py`
- `scripts/build_slate_dataset.py`
- `scripts/run_optimizer.py`
- `scripts/run_simulation.py`
- `scripts/run_simulated_pipeline.py`
- `scripts/summarize_slate.py`
- `scripts/synthesize_fanduel_csv.py`
- `scripts/score_sim_calibration.py`

## Intentionally Kept Intact (Still Imported by Active Tests)
- `dashboard/daily_workflow.py` (`tests/test_daily_workflow_uploads.py`)
- `scripts/run_daily_pipeline.py` (`tests/test_preflight.py`)
- `scripts/build_dual_contest.py` (`tests/optimizer/test_export_and_qc_gate.py`)
