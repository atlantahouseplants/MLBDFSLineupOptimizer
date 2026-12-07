"""Vendor-agnostic projected MLB ownership CSV importer with structural-model fallback.

Supports common FanDuel MLB ownership exports (SaberSim, RotoGrinders, Stokastic,
FantasyLabs, RunTheSims, or generic ``Name,Own%`` CSVs), normalizes percent/decimal
scales to ``[0, 1]``, resolves players by ``fd_player_id`` or accent/suffix-normalized
``(canonical_name, team, role)``, and falls back cleanly to ``estimate_structural_ownership``
for any uncovered players or when no vendor CSV is supplied.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from slate_optimizer.ingestion.text_utils import canonicalize_series
from slate_optimizer.projection.ownership_model import estimate_structural_ownership

_ID_CANDIDATES = (
    "fd_player_id",
    "fd id",
    "fdid",
    "fanduel_id",
    "fanduel id",
    "player_id",
    "playerid",
    "id",
)
_NAME_CANDIDATES = (
    "full_name",
    "player_name",
    "player",
    "name",
    "nickname",
)
_TEAM_CANDIDATES = ("team_code", "team", "tm")
_POS_CANDIDATES = ("position", "pos", "roster_position")
_OWN_CANDIDATES = (
    "proj_fd_ownership",
    "fd_own",
    "fd own",
    "fd_own%",
    "fd own%",
    "adj_own",
    "adj own",
    "pown",
    "pown%",
    "proj_own",
    "proj own",
    "proj_own%",
    "proj own%",
    "projected_ownership",
    "projected ownership",
    "proj_ownership",
    "ownership",
    "own%",
    "own",
    "my_own",
)


@dataclass
class VendorOwnershipImportResult:
    """Resolved ownership series + diagnostics for one slate."""

    ownership: pd.Series
    source_name: str
    vendor_matched: int
    total_players: int
    fallback_filled: int
    coverage_ratio: float
    unmatched_vendor_names: List[str] = field(default_factory=list)
    matched_player_ids: set[str] = field(default_factory=set)


def _norm_header(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def _find_col(columns: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    by_norm = {_norm_header(c): c for c in columns}
    for cand in candidates:
        if cand in by_norm:
            return by_norm[cand]
    by_under = {_norm_header(c).replace(" ", "_"): c for c in columns}
    for cand in candidates:
        key = cand.replace(" ", "_")
        if key in by_under:
            return by_under[key]
    return None


def _parse_own_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace("%", "", regex=False).str.strip()
    vals = pd.to_numeric(cleaned, errors="coerce")
    if vals.notna().any() and float(vals.max()) > 1.5:
        vals = vals / 100.0
    return vals.clip(lower=0.0, upper=1.0)


def import_vendor_ownership(
    players_df: pd.DataFrame,
    projections_df: pd.DataFrame,
    vendor_csv: Path | str | None = None,
    *,
    renormalize_budgets: bool = True,
) -> VendorOwnershipImportResult:
    """Import projected ownership from any vendor CSV, with structural-model fallback."""
    structural = estimate_structural_ownership(players_df, projections_df)
    target_ids = projections_df["fd_player_id"].astype(str).drop_duplicates().tolist()

    if vendor_csv is None or not Path(vendor_csv).exists():
        own = structural.reindex(target_ids).fillna(0.002).clip(0.0, 1.0)
        own.name = "proj_fd_ownership"
        return VendorOwnershipImportResult(
            ownership=own,
            source_name="structural_model",
            vendor_matched=0,
            total_players=len(target_ids),
            fallback_filled=len(target_ids),
            coverage_ratio=0.0,
        )

    path = Path(vendor_csv)
    raw = pd.read_csv(path)
    if raw.empty:
        own = structural.reindex(target_ids).fillna(0.002).clip(0.0, 1.0)
        own.name = "proj_fd_ownership"
        return VendorOwnershipImportResult(
            ownership=own,
            source_name="structural_model (empty vendor csv)",
            vendor_matched=0,
            total_players=len(target_ids),
            fallback_filled=len(target_ids),
            coverage_ratio=0.0,
        )

    cols = list(raw.columns)
    id_col = _find_col(cols, _ID_CANDIDATES)
    name_col = _find_col(cols, _NAME_CANDIDATES)
    team_col = _find_col(cols, _TEAM_CANDIDATES)
    pos_col = _find_col(cols, _POS_CANDIDATES)
    own_col = _find_col(cols, _OWN_CANDIDATES)
    if own_col is None:
        raise ValueError(f"Vendor ownership CSV {path.name} missing recognizable ownership column (saw {cols[:10]})")
    if id_col is None and name_col is None:
        raise ValueError(f"Vendor ownership CSV {path.name} missing player ID or player name column")

    v = pd.DataFrame(index=raw.index)
    v["own"] = _parse_own_series(raw[own_col])
    v["vid"] = raw[id_col].astype(str).str.strip() if id_col else ""
    v["vname_raw"] = raw[name_col].astype(str).str.strip() if name_col else ""
    v["vcname"] = canonicalize_series(v["vname_raw"]) if name_col else ""
    v["vteam"] = raw[team_col].fillna("").astype(str).str.upper().str.strip() if team_col else ""
    if pos_col:
        v["vrole"] = raw[pos_col].fillna("").astype(str).str.upper().str.strip().map(
            lambda p: "pitcher" if p in ("P", "SP", "RP") else "batter"
        )
    else:
        v["vrole"] = ""
    v = v[v["own"].notna()].copy()

    # Build lookup maps from vendor rows
    by_id: Dict[str, float] = {}
    by_name_team_role: Dict[Tuple[str, str, str], float] = {}
    by_name_team: Dict[Tuple[str, str], float] = {}
    by_name_role: Dict[Tuple[str, str], float] = {}
    by_name: Dict[str, float] = {}

    for rec in v.to_dict("records"):
        own_val = float(rec["own"])
        vid = str(rec["vid"])
        vc = str(rec["vcname"])
        vt = str(rec["vteam"])
        vr = str(rec["vrole"])
        if vid and vid.lower() not in ("nan", "none"):
            by_id[vid] = own_val
        if vc:
            if vt and vr:
                by_name_team_role[(vc, vt, vr)] = own_val
            if vt:
                by_name_team[(vc, vt)] = own_val
            if vr:
                by_name_role[(vc, vr)] = own_val
            by_name[vc] = own_val

    # Prepare slate player metadata for resolution
    meta = players_df.drop_duplicates("fd_player_id").copy()
    meta["fd_player_id"] = meta["fd_player_id"].astype(str).str.strip()
    meta["_cname"] = canonicalize_series(meta.get("full_name", pd.Series("", index=meta.index)))
    meta["_team"] = (
        meta.get("team_code", meta.get("team", pd.Series("", index=meta.index)))
        .fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
    )
    meta["_role"] = (
        meta.get("player_type", pd.Series("batter", index=meta.index))
        .fillna("batter")
        .astype(str)
        .str.lower()
        .str.strip()
    )
    meta_map = meta.set_index("fd_player_id")[["_cname", "_team", "_role"]].to_dict("index")

    resolved: Dict[str, float] = {}
    matched_cnames: set[str] = set()
    matched_pids: set[str] = set()
    vendor_matched = 0

    for pid in target_ids:
        val = by_id.get(pid)
        info = meta_map.get(pid, {})
        cname = str(info.get("_cname", ""))
        team = str(info.get("_team", ""))
        role = str(info.get("_role", "batter"))
        if val is None and cname:
            for key_map, key_val in (
                (by_name_team_role, (cname, team, role)),
                (by_name_team, (cname, team)),
                (by_name_role, (cname, role)),
                (by_name, cname),
            ):
                if key_val in key_map:
                    val = key_map[key_val]
                    break
        if val is not None:
            resolved[pid] = float(val)
            vendor_matched += 1
            matched_pids.add(pid)
            if cname:
                matched_cnames.add(cname)
        else:
            resolved[pid] = float(structural.get(pid, 0.002))

    own_series = pd.Series(resolved, name="proj_fd_ownership", dtype=float).reindex(target_ids).fillna(0.002)

    # Optionally re-normalize pitcher (100%) and hitter (800%) budgets when vendor partially covered the slate
    if renormalize_budgets and vendor_matched > 0:
        role_series = pd.Series(
            [str(meta_map.get(pid, {}).get("_role", "batter")) for pid in target_ids],
            index=target_ids,
        )
        for role_val, target_sum in (("pitcher", 1.0), ("batter", 8.0)):
            rmask = role_series == role_val
            cur_sum = float(own_series.loc[rmask].sum())
            if cur_sum > 0.05:
                own_series.loc[rmask] = (own_series.loc[rmask] * (target_sum / cur_sum)).clip(0.0, 0.70)

    unmatched_vendor = [
        str(rec["vname_raw"])
        for rec in v.to_dict("records")
        if rec["vcname"] and str(rec["vcname"]) not in matched_cnames and str(rec["vid"]) not in resolved
    ][:25]

    total = len(target_ids)
    return VendorOwnershipImportResult(
        ownership=own_series,
        source_name=path.name,
        vendor_matched=vendor_matched,
        total_players=total,
        fallback_filled=total - vendor_matched,
        coverage_ratio=float(vendor_matched / total) if total > 0 else 0.0,
        unmatched_vendor_names=unmatched_vendor,
        matched_player_ids=matched_pids,
    )


__all__ = [
    "VendorOwnershipImportResult",
    "import_vendor_ownership",
]
