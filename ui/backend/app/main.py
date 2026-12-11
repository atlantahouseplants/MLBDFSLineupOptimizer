"""FastAPI application for MLB DFS 2027 Command Center (single-origin on http://127.0.0.1:8766)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import UIConfig, get_ui_config
from .copilot import answer_copilot_query
from .data_loader import (
    PoolSimAlignmentError,
    SlateBundle,
    compute_slate_view_payload,
    discover_slates,
    load_slate_bundle,
    slate_files_fingerprint,
)
from .rebalancer import (
    export_validated_fanduel_csv,
    preview_or_apply_late_swap,
    run_interactive_rebalance,
    run_stress_test,
)
from .scoreboard import load_season_scoreboard
from .sweat_room import build_sweat_room_payload


class RebalanceRequest(BaseModel):
    sleeve: str
    b_mult: Optional[float] = None
    max_pitcher_exposure: float = Field(default=0.35, ge=0.05, le=1.0)
    max_batter_exposure: float = Field(default=0.40, ge=0.05, le=1.0)
    max_stack_exposure: float = Field(default=0.30, ge=0.05, le=1.0)
    min_uniques: int = Field(default=2, ge=1, le=6)
    oos_ev_floor: float = Field(default=0.85, ge=0.0, le=2.0)
    stance_min_pct: Dict[str, float] = Field(default_factory=dict)
    stance_max_pct: Dict[str, float] = Field(default_factory=dict)


class StressTestRequest(BaseModel):
    sleeve: str
    shock_player_id: Optional[str] = None


class ExportRequest(BaseModel):
    tag: str = "ui_export"


class LateSwapRequest(BaseModel):
    now_str: Optional[str] = None
    scratch_player_ids: List[str] = Field(default_factory=list)
    reopt_ev_threshold: Optional[float] = None
    apply_export: bool = False
    fetch_live_lineups: bool = False


class CopilotRequest(BaseModel):
    query: str
    sleeve: Optional[str] = None
    use_llm: bool = False


def create_app(cfg: Optional[UIConfig] = None) -> FastAPI:
    app_cfg = cfg or get_ui_config()
    app = FastAPI(
        title="MLB DFS 2027 Command Center",
        version="2027.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    # Strict local CORS ONLY — NEVER wildcard "*"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    # In-memory slate cache with automatic mtime-based invalidation
    bundle_cache: Dict[str, SlateBundle] = {}
    bundle_fingerprints: Dict[str, tuple] = {}
    pending_drafts: Dict[str, pd.DataFrame] = {}  # previewed re-balance awaiting Apply
    applied_overrides: Dict[str, pd.DataFrame] = {}  # applied in-memory draft for UI + Export
    last_stress: Dict[str, Dict[str, object]] = {}

    def _get_bundle(slate_date: str, force_reload: bool = False) -> SlateBundle:
        cur_fp = slate_files_fingerprint(slate_date, app_cfg)
        prev_fp = bundle_fingerprints.get(slate_date)
        mtime_changed = (prev_fp is not None) and (cur_fp != prev_fp)
        if force_reload or mtime_changed or slate_date not in bundle_cache:
            try:
                bundle_cache[slate_date] = load_slate_bundle(slate_date, app_cfg)
                bundle_fingerprints[slate_date] = cur_fp
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            if force_reload or mtime_changed:
                pending_drafts.pop(slate_date, None)
                applied_overrides.pop(slate_date, None)
        return bundle_cache[slate_date]

    def _active_grading_df(bundle: SlateBundle) -> pd.DataFrame:
        return applied_overrides.get(bundle.slate_date, bundle.grading_df)

    @app.get("/api/health")
    def health() -> Dict[str, object]:
        return {
            "status": "ok",
            "service": "mlb-dfs-2027-command-center",
            "port": app_cfg.port,
            "cors_origins": list(app_cfg.cors_origins),
            "read_only_dirs": ["output/", "data/live/", "data/slates.db"],
            "write_dir": "exports/",
        }

    @app.get("/api/slates")
    def list_slates() -> Dict[str, object]:
        return {"slates": discover_slates(app_cfg)}

    @app.get("/api/slate/{slate_date}")
    def get_slate(
        slate_date: str,
        sleeve: Optional[str] = Query(default=None),
    ) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        active_df = _active_grading_df(bundle)
        payload = compute_slate_view_payload(bundle, sleeve_filter=sleeve, active_override_df=active_df)
        payload["has_applied_draft"] = slate_date in applied_overrides
        payload["has_pending_draft"] = slate_date in pending_drafts
        return payload

    @app.post("/api/slate/{slate_date}/reload")
    def reload_slate(
        slate_date: str,
        sleeve: Optional[str] = Query(default=None),
    ) -> Dict[str, object]:
        bundle = _get_bundle(slate_date, force_reload=True)
        payload = compute_slate_view_payload(bundle, sleeve_filter=sleeve)
        payload["reloaded"] = True
        payload["has_applied_draft"] = False
        payload["has_pending_draft"] = False
        return payload

    @app.post("/api/slate/{slate_date}/rebalance")
    def rebalance_slate(slate_date: str, req: RebalanceRequest) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        try:
            payload, draft_gdf = run_interactive_rebalance(
                bundle,
                _active_grading_df(bundle),
                sleeve=req.sleeve,
                b_mult=req.b_mult,
                max_pitcher_exposure=req.max_pitcher_exposure,
                max_batter_exposure=req.max_batter_exposure,
                max_stack_exposure=req.max_stack_exposure,
                min_uniques=req.min_uniques,
                oos_ev_floor=req.oos_ev_floor,
                stance_min_pct=req.stance_min_pct,
                stance_max_pct=req.stance_max_pct,
            )
        except PoolSimAlignmentError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pending_drafts[slate_date] = draft_gdf
        payload["has_pending_draft"] = True
        return payload

    @app.post("/api/slate/{slate_date}/apply-draft")
    def apply_draft(slate_date: str, sleeve: Optional[str] = Query(default=None)) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        if slate_date not in pending_drafts:
            raise HTTPException(status_code=400, detail="No pending re-balance preview to apply.")
        applied_overrides[slate_date] = pending_drafts.pop(slate_date)
        payload = compute_slate_view_payload(bundle, sleeve_filter=sleeve, active_override_df=applied_overrides[slate_date])
        payload["has_applied_draft"] = True
        payload["has_pending_draft"] = False
        return payload

    @app.post("/api/slate/{slate_date}/revert-draft")
    def revert_draft(slate_date: str, sleeve: Optional[str] = Query(default=None)) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        pending_drafts.pop(slate_date, None)
        applied_overrides.pop(slate_date, None)
        payload = compute_slate_view_payload(bundle, sleeve_filter=sleeve, active_override_df=bundle.grading_df)
        payload["has_applied_draft"] = False
        payload["has_pending_draft"] = False
        return payload

    @app.post("/api/slate/{slate_date}/stress-test")
    def stress_test(slate_date: str, req: StressTestRequest) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        try:
            res = run_stress_test(
                bundle,
                _active_grading_df(bundle),
                sleeve=req.sleeve,
                shock_player_id=req.shock_player_id,
            )
        except PoolSimAlignmentError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        last_stress[slate_date] = res
        return res

    @app.post("/api/slate/{slate_date}/export")
    def export_portfolio(slate_date: str, req: ExportRequest) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        res = export_validated_fanduel_csv(bundle, _active_grading_df(bundle), app_cfg, tag=req.tag)
        if not res.get("qc_passed"):
            raise HTTPException(status_code=422, detail=res)
        # Keep cached bundle synced cleanly after atomic grading-manifest update
        if res.get("grading_synced"):
            bundle_cache[slate_date] = load_slate_bundle(slate_date, app_cfg)
            bundle_fingerprints[slate_date] = slate_files_fingerprint(slate_date, app_cfg)
        return res

    @app.post("/api/slate/{slate_date}/late-swap-preview")
    def late_swap_preview(slate_date: str, req: LateSwapRequest) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        try:
            res = preview_or_apply_late_swap(
                bundle,
                _active_grading_df(bundle),
                app_cfg,
                now_str=req.now_str,
                scratch_player_ids=req.scratch_player_ids,
                reopt_ev_threshold=req.reopt_ev_threshold,
                apply_export=req.apply_export,
                fetch_live_lineups=req.fetch_live_lineups,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if res.get("grading_synced"):
            bundle_cache[slate_date] = load_slate_bundle(slate_date, app_cfg)
            bundle_fingerprints[slate_date] = slate_files_fingerprint(slate_date, app_cfg)
            pending_drafts.pop(slate_date, None)
            applied_overrides.pop(slate_date, None)
        return res

    @app.post("/api/slate/{slate_date}/copilot")
    def copilot_query(slate_date: str, req: CopilotRequest) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        slate_payload = compute_slate_view_payload(
            bundle,
            sleeve_filter=req.sleeve,
            active_override_df=_active_grading_df(bundle),
        )
        return answer_copilot_query(
            req.query,
            slate_payload,
            stress_payload=last_stress.get(slate_date),
            use_llm=req.use_llm,
        )

    @app.get("/api/slate/{slate_date}/sweat")
    def get_sweat_room(
        slate_date: str,
        sleeve: Optional[str] = Query(default=None),
        replay_pct: Optional[float] = Query(default=None, ge=0.0, le=100.0),
        live: bool = Query(default=False),
    ) -> Dict[str, object]:
        bundle = _get_bundle(slate_date)
        return build_sweat_room_payload(
            bundle,
            _active_grading_df(bundle),
            sleeve=sleeve,
            replay_pct=replay_pct,
            fetch_live=live,
        )

    @app.get("/api/scoreboard")
    def get_scoreboard() -> Dict[str, object]:
        return load_season_scoreboard(app_cfg)

    # Single-origin static SPA hosting from ui/frontend/dist/ when built
    dist_dir = app_cfg.frontend_dist_dir
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        index_html = dist_dir / "index.html"
        if index_html.exists():
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and dist_dir.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            return FileResponse(str(index_html))
        return {"service": "mlb-dfs-2027-command-center", "frontend_built": False, "docs": "/api/docs"}

    return app


app = create_app()
