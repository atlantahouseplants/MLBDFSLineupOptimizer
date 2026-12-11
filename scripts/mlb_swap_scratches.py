"""Frozen-card surgical MLB late-swapper with strict lock-time immutability & hard QC gate.

Key operational invariants:
  1. Strictly positional ``csv.reader`` / ``csv.writer`` template handling (``col[0].isdigit()``,
     slots ``cols[4:13]``, duplicate ``OF,OF,OF`` headers & ``cols[13:]`` right-side reference rows
     preserved byte-for-byte). NEVER overwrites the frozen source card.
  2. Strict ``--now`` per-game first-pitch lock-time immutability: any player whose game has
     started (``start <= now``) is NEVER modified or moved to a different slot.
  3. Default surgical scratch/PPD-only swaps: healthy unlocked bats are NEVER churned unless
     ``--reopt-ev-threshold <float>`` is explicitly passed.
  4. Stack-preserving unlocked batter replacements (preferring same-team confirmed starters),
     pre-lock PPD/SP pool repair matched to row sleeve, and latest-start ``UTIL`` preservation
     among unlocked slots.
  5. Hard exit ``0/1`` validator gate via ``portfolio_qc_mlb.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from portfolio_qc_mlb import SLOT_REQ_TOKENS, validate_portfolio_csv
from slate_optimizer.ingestion.mlb_lineups_api import (
    MLBGameLineupState,
    apply_three_state_starter_gate,
    fetch_mlb_slate_lineup_states,
)
from slate_optimizer.ingestion.text_utils import normalize_mlb_team
from slate_optimizer.optimizer.export import (
    _lineup_to_row,
    _parse_positions,
    _start_time_sort_key,
    build_grading_df_from_upload_csv,
    extract_template_player_pool,
    sync_grading_manifest_atomic,
)
from slate_optimizer.optimizer.slate_profiles import classify_contest_sleeve
from slate_optimizer.optimizer.stances import (
    apply_stances_to_dataset,
    apply_weather_flags_to_dataset,
    load_stances_csv,
    load_weather_flags_csv,
)

_OUT_INJURIES = frozenset({"O", "OUT", "IL", "IL10", "IL15", "IL60", "SUSP", "NA", "DTD_OUT"})


@dataclass
class SwapSummary:
    source_csv: str
    output_csv: str
    now_str: str
    entries_total: int = 0
    entries_swapped: int = 0
    entries_unchanged: int = 0
    slots_swapped: int = 0
    pool_repairs: int = 0
    reopt_upgrades: int = 0
    locked_slots_preserved: int = 0
    unresolved_entries: List[str] = field(default_factory=list)
    qc_passed: bool = False
    qc_violations: List[str] = field(default_factory=list)
    grading_synced: bool = False
    grading_csv: Optional[str] = None
    grading_backup_csv: Optional[str] = None


def parse_now_cutoff(
    now_str: Optional[str],
    *,
    reference_et_date: Optional[datetime] = None,
) -> Tuple[Optional[datetime], Optional[float]]:
    """Parse ``--now`` into ``(utc_datetime, et_minutes)``.

    Supports:
      - ISO-8601 UTC/offset string (e.g. ``2026-07-21T04:05:00Z`` or ``2026-07-20T19:30:00-04:00``):
        strictly UTC comparison with NO midnight ET minute wraparound (``et_minutes=None``).
      - ``HH:MM`` in US/Eastern (e.g. ``19:30`` -> ``1170.0`` minutes, plus UTC when
        ``reference_et_date`` is known from ``game_start_utc``).
      - ``None`` -> pre-lock (nothing locked yet).
    """
    if not now_str or not str(now_str).strip():
        return None, None
    txt = str(now_str).strip()
    if ":" in txt and "T" not in txt and "-" not in txt and len(txt) <= 5:
        hh, mm = txt.split(":", 1)
        h_i, m_i = int(hh), int(mm)
        et_min = float(h_i * 60 + m_i)
        if reference_et_date is not None:
            dt_et = datetime(
                reference_et_date.year,
                reference_et_date.month,
                reference_et_date.day,
                h_i,
                m_i,
                tzinfo=ZoneInfo("America/New_York"),
            )
            return dt_et.astimezone(timezone.utc), et_min
        return None, et_min
    cleaned = txt.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("America/New_York"))
    return dt.astimezone(timezone.utc), None


def _parse_rec_start_utc(rec: Dict) -> Optional[datetime]:
    for col in ("game_start_utc", "game_start_time"):
        raw = str(rec.get(col, "") or "").strip()
        if not raw or raw.lower() in ("nan", "none", "nat"):
            continue
        if "T" not in raw and "Z" not in raw and "+" not in raw and "-" not in raw:
            continue
        try:
            g_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if g_dt.tzinfo is None:
                g_dt = g_dt.replace(tzinfo=timezone.utc)
            return g_dt.astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def _infer_slate_et_date(pdf: pd.DataFrame) -> Optional[datetime]:
    for col in ("game_start_utc", "game_start_time"):
        if col not in pdf.columns:
            continue
        parsed = pd.to_datetime(pdf[col], errors="coerce", utc=True).dropna()
        if not parsed.empty:
            earliest_et = parsed.min().tz_convert(ZoneInfo("America/New_York"))
            return earliest_et.to_pydatetime()
    return None


def _is_player_locked(rec: Dict, now_utc: Optional[datetime], now_et_min: Optional[float]) -> bool:
    """Return True iff the player's game has reached first pitch (``start <= now``).

    Strictly compares UTC timestamps (no midnight ET wraparound) and **fails closed**
    (``True`` / locked) whenever ``--now`` is set and the player lacks a parseable
    start timestamp.
    """
    if now_utc is None and now_et_min is None:
        return False
    g_dt = _parse_rec_start_utc(rec)
    if now_utc is not None and g_dt is not None:
        return g_dt <= now_utc
    if now_et_min is not None:
        raw_min = rec.get("game_start_minutes")
        if raw_min is not None and not pd.isna(raw_min):
            try:
                return float(raw_min) <= now_et_min
            except (TypeError, ValueError):
                pass
    # Fail-closed: never unlock a slot when --now is set and start timestamp is missing!
    return True


def _is_true(val: object) -> bool:
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "y")
    return bool(val)


def _is_player_broken(rec: Dict, *, opener_ip_cutoff: float = 2.5) -> bool:
    """Return True if player is scratched, bench on POSTED team, injured, RED_PPD, YELLOW_DELAY SP, or opener."""
    role = str(rec.get("player_type", "batter") or "batter").lower().strip()
    wflag = str(rec.get("weather_flag", "GREEN") or "GREEN").upper().strip()
    if wflag == "RED_PPD" or _is_true(rec.get("weather_excluded", False)):
        return True
    if wflag == "YELLOW_DELAY" and role == "pitcher":
        return True
    inj = str(rec.get("injury_indicator", "") or "").upper().strip()
    if inj in _OUT_INJURIES:
        return True
    if _is_true(rec.get("stance_banned", False)):
        return True
    lstat = str(rec.get("lineup_status", "") or "").upper().strip()
    if lstat == "POSTED" and role != "pitcher" and not _is_true(rec.get("is_confirmed_lineup", True)):
        return True
    stag = str(rec.get("starter_tag", "") or "").upper().strip()
    if role == "pitcher":
        if stag == "NON_PROBABLE_SP":
            return True
        ip_raw = rec.get("bpp_innings")
        if ip_raw is not None and not pd.isna(ip_raw) and float(ip_raw) < opener_ip_cutoff:
            return True
    return False


def _strip_pid(token: str) -> str:
    txt = str(token or "").strip().strip('"')
    return txt.split(":", 1)[0].strip() if ":" in txt else txt


def _eff_pos_tokens(rec: Dict) -> set[str]:
    rpos = str(rec.get("roster_position", "") or "").strip()
    pos = str(rec.get("position", "") or "").strip()
    eff = rpos if rpos and rpos.upper() not in ("", "NAN", "NONE") else pos
    return set(_parse_positions(eff))


def _fits_slot(rec: Dict, slot_idx: int) -> bool:
    role = str(rec.get("player_type", "batter") or "batter").lower().strip()
    _, req = SLOT_REQ_TOKENS[slot_idx]
    if slot_idx == 0:
        return role == "pitcher" and ("P" in _eff_pos_tokens(rec))
    return role != "pitcher" and bool(_eff_pos_tokens(rec) & req)


def _optimize_unlocked_util_slot(
    pids: List[str],
    locked_flags: List[bool],
    pmap: Dict[str, Dict],
) -> List[str]:
    """Enforce latest-start UTIL across UNLOCKED hitter slots only (never moving any locked slot)."""
    out = list(pids)
    if locked_flags[8]:
        return out  # UTIL itself is locked — immutable!

    unlocked_h_slots = [s for s in range(1, 9) if not locked_flags[s]]
    if len(unlocked_h_slots) < 2:
        return out

    # If all 9 slots are unlocked (pre-lock), delegate directly to full _lineup_to_row latest-start UTIL
    if not any(locked_flags):
        lu_df = pd.DataFrame([{**pmap[pid], "fd_player_id": pid} for pid in out])
        try:
            return _lineup_to_row(lu_df, enforce_latest_util=True)
        except ValueError:
            return out

    # Partial lock: find the latest-starting unlocked hitter that can legally swap into UTIL (slot 8)
    # while the remaining unlocked hitters legally fill the remaining unlocked positional slots!
    unlocked_pids = [out[s] for s in unlocked_h_slots]
    non_util_slots = [s for s in unlocked_h_slots if s != 8]
    starts = [_start_time_sort_key(pmap[p]) for p in unlocked_pids]
    if not any(k is not None for k in starts):
        return out

    cand_util_order = sorted(
        unlocked_pids,
        key=lambda p: (
            _start_time_sort_key(pmap[p]) if _start_time_sort_key(pmap[p]) is not None else -float("inf"),
            p,
        ),
        reverse=True,
    )

    def _assign_unlocked(rem_pids: List[str], slot_list: List[int], chosen: List[str]) -> bool:
        if len(chosen) == len(slot_list):
            return True
        s_idx = slot_list[len(chosen)]
        for i, p in enumerate(rem_pids):
            if _fits_slot(pmap[p], s_idx):
                chosen.append(p)
                if _assign_unlocked(rem_pids[:i] + rem_pids[i + 1 :], slot_list, chosen):
                    return True
                chosen.pop()
        return False

    for u_pid in cand_util_order:
        others = [p for p in unlocked_pids if p != u_pid]
        assigned: List[str] = []
        if _assign_unlocked(others, non_util_slots, assigned):
            for s_idx, p in zip(non_util_slots, assigned):
                out[s_idx] = p
            out[8] = u_pid
            return out
    return out


def _lineup_valid_rules(
    pids: Sequence[str],
    pmap: Dict[str, Dict],
    salary_cap: int = 35_000,
) -> bool:
    if len(pids) != 9 or len(set(pids)) != 9:
        return False
    recs = [pmap[p] for p in pids]
    tot_sal = sum(int(float(r.get("salary", 0) or 0)) for r in recs)
    if tot_sal > salary_cap:
        return False
    for s_i, r in enumerate(recs):
        if not _fits_slot(r, s_i):
            return False
    p_opp = normalize_mlb_team(recs[0].get("opponent_code", "") or recs[0].get("opponent", ""))
    h_teams = [normalize_mlb_team(r.get("team_code", "") or r.get("team", "")) for r in recs[1:]]
    if p_opp and p_opp in h_teams:
        return False
    if h_teams and max(Counter(h_teams).values()) > 4:
        return False
    return True


def _primary_stack_team(pids: Sequence[str], pmap: Dict[str, Dict], exclude_slot: Optional[int] = None) -> str:
    h_teams = [
        normalize_mlb_team(pmap[pids[s]].get("team_code", "") or pmap[pids[s]].get("team", ""))
        for s in range(1, 9)
        if s != exclude_slot and pids[s] in pmap
    ]
    if not h_teams:
        return ""
    return sorted(Counter(h_teams).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def swap_scratches_on_card(
    source_csv: Path | str,
    output_csv: Path | str,
    players_df: pd.DataFrame,
    *,
    now_str: Optional[str] = None,
    pool_lineups: Optional[Dict[str, List[List[str]]]] = None,
    reopt_ev_threshold: Optional[float] = None,
    salary_cap: int = 35_000,
    min_pitcher_salary: int = 6_500,
    opener_ip_cutoff: float = 2.5,
    stances_csv: Optional[Path | str] = None,
    weather_flags_csv: Optional[Path | str] = None,
    commit_grading: bool = False,
    grading_csv: Optional[Path | str] = None,
    dry_run: bool = False,
) -> SwapSummary:
    """Perform frozen-card surgical late swaps and run hard QC validation."""
    src = Path(source_csv)
    dst = Path(output_csv)
    if src.resolve() == dst.resolve():
        raise ValueError(f"Refusing to overwrite frozen source card in-place: {src}")

    pdf = players_df.copy()
    pdf["fd_player_id"] = pdf["fd_player_id"].astype(str).str.strip()
    now_utc, now_et_min = parse_now_cutoff(now_str, reference_et_date=_infer_slate_et_date(pdf))
    if stances_csv is not None:
        pdf, _, _ = apply_stances_to_dataset(pdf, load_stances_csv(stances_csv))
    if weather_flags_csv is not None:
        pdf, _ = apply_weather_flags_to_dataset(pdf, load_weather_flags_csv(weather_flags_csv))

    pmap: Dict[str, Dict] = pdf.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")
    _, id_to_token = extract_template_player_pool(src)

    def _fmt(pid: str) -> str:
        return id_to_token.get(pid, pid)

    # Pre-index healthy UNLOCKED candidate pool for fast surgical replacements
    unlocked_healthy_p: List[str] = []
    unlocked_healthy_b: List[str] = []
    for pid, rec in pmap.items():
        if _is_player_locked(rec, now_utc, now_et_min):
            continue
        if _is_player_broken(rec, opener_ip_cutoff=opener_ip_cutoff):
            continue
        sal = int(float(rec.get("salary", 0) or 0))
        proj = float(rec.get("proj_fd_mean", 0.0) or 0.0)
        if sal <= 0 or proj <= 0.1:
            continue
        role = str(rec.get("player_type", "batter") or "batter").lower()
        if role == "pitcher":
            if sal >= min_pitcher_salary:
                unlocked_healthy_p.append(pid)
        else:
            unlocked_healthy_b.append(pid)

    # Sort descending by projection (prefer confirmed starters over UNCONFIRMED_LATE)
    def _cand_rank_key(pid: str) -> Tuple[int, float]:
        r = pmap[pid]
        conf = 1 if bool(r.get("is_confirmed_lineup", False)) else 0
        proj = float(r.get("proj_market_anchored", r.get("proj_fd_mean", 0.0)) or 0.0)
        return (conf, proj)

    unlocked_healthy_p.sort(key=_cand_rank_key, reverse=True)
    unlocked_healthy_b.sort(key=_cand_rank_key, reverse=True)

    # Read frozen template strictly positionally via csv.reader
    with open(src, newline="", encoding="utf-8-sig") as fh:
        raw_rows = list(csv.reader(fh))
    if not raw_rows:
        raise ValueError(f"Empty source card: {src}")

    summary = SwapSummary(source_csv=str(src), output_csv=str(dst), now_str=str(now_str or "pre-lock"))
    out_rows: List[List[str]] = [raw_rows[0]]
    # Track exact per-contest lineup multiplicity across ALL entries (even when --reopt-ev-threshold is set!)
    # so no surgical swap or re-opt upgrade can EVER collide with another entry in the same contest.
    contest_used_counts: Dict[str, Counter[frozenset[str]]] = defaultdict(Counter)

    # Pass 1: record all existing lineups per contest
    parsed_entries: List[Tuple[int, str, str, float, List[str], List[bool], List[int]]] = []
    for r_i, row in enumerate(raw_rows[1:], start=1):
        if not row or not row[0].strip().strip('"').isdigit():
            continue
        eid = row[0].strip().strip('"')
        cid = row[1].strip().strip('"')
        cname = row[2].strip().strip('"')
        fee_txt = row[3].strip().strip('"').replace("$", "").replace(",", "")
        try:
            fee = float(fee_txt)
        except ValueError:
            fee = 0.25
        pids = [_strip_pid(t) for t in row[4:13]]
        locked = [_is_player_locked(pmap[p], now_utc, now_et_min) if p in pmap else True for p in pids]
        broken_unlocked = [
            s for s, p in enumerate(pids)
            if (not locked[s]) and (p in pmap) and _is_player_broken(pmap[p], opener_ip_cutoff=opener_ip_cutoff)
        ]
        parsed_entries.append((r_i, eid, cid, fee, pids, locked, broken_unlocked))
        contest_used_counts[cid][frozenset(pids)] += 1

    # Also pre-sort cheap viable unlocked batters for 2-for-2 salary-saving helper swaps
    unlocked_cheap_b = sorted(
        unlocked_healthy_b,
        key=lambda pid: (
            int(float(pmap[pid].get("salary", 0) or 0)),
            -float(pmap[pid].get("proj_market_anchored", pmap[pid].get("proj_fd_mean", 0.0)) or 0.0),
        ),
    )

    # Map row index -> final 9 player IDs
    final_by_row: Dict[int, List[str]] = {}

    for r_i, eid, cid, fee, orig_pids, locked, broken_unlocked in parsed_entries:
        summary.entries_total += 1
        summary.locked_slots_preserved += sum(1 for lf in locked if lf)

        cur_pids = list(orig_pids)
        orig_sig = frozenset(orig_pids)
        did_swap = False
        used_pool_repair = False

        # Temporarily remove this entry's own original signature while searching replacements
        # so its own old lineup doesn't block a partial repair, while all OTHER entries stay protected!
        contest_used_counts[cid][orig_sig] -= 1
        if contest_used_counts[cid][orig_sig] <= 0:
            del contest_used_counts[cid][orig_sig]

        def _is_taken(trial_pids: Sequence[str]) -> bool:
            return contest_used_counts[cid].get(frozenset(trial_pids), 0) > 0

        # Case 1: Pre-lock PPD/SP pool repair (all 9 unlocked, P broken or >=2 players broken, pool supplied)
        if broken_unlocked and (not any(locked)) and (0 in broken_unlocked or len(broken_unlocked) >= 2) and pool_lineups:
            cname = raw_rows[r_i][2].strip().strip('"')
            sleeve = classify_contest_sleeve(cname, fee, 150)
            backups = pool_lineups.get(sleeve) or next(iter(pool_lineups.values()), [])
            for b_pids in backups:
                if len(b_pids) != 9:
                    continue
                if _is_taken(b_pids):
                    continue
                if any((p not in pmap) or _is_player_broken(pmap[p], opener_ip_cutoff=opener_ip_cutoff) or _is_player_locked(pmap[p], now_utc, now_et_min) for p in b_pids):
                    continue
                if not _lineup_valid_rules(b_pids, pmap, salary_cap=salary_cap):
                    continue
                cur_pids = _optimize_unlocked_util_slot(list(b_pids), [False] * 9, pmap)
                did_swap = True
                used_pool_repair = True
                summary.pool_repairs += 1
                broken_unlocked = []
                break

        # Case 2: Surgical unlocked Pitcher repair (when P slot 0 is broken & unlocked)
        if 0 in broken_unlocked:
            h_teams = {str(pmap[cur_pids[s]].get("team_code", "") or "").upper() for s in range(1, 9) if cur_pids[s] in pmap}
            h_sal = sum(int(float(pmap[cur_pids[s]].get("salary", 0) or 0)) for s in range(1, 9) if cur_pids[s] in pmap)
            fixed_p = False
            for cand_p in unlocked_healthy_p:
                if cand_p in cur_pids:
                    continue
                p_rec = pmap[cand_p]
                if str(p_rec.get("opponent_code", "") or "").upper() in h_teams:
                    continue
                p_sal = int(float(p_rec.get("salary", 0) or 0))
                if p_sal + h_sal <= salary_cap:
                    trial = list(cur_pids)
                    trial[0] = cand_p
                    if not _is_taken(trial):
                        cur_pids = trial
                        did_swap = True
                        fixed_p = True
                        broken_unlocked = [s for s in broken_unlocked if s != 0]
                        break
            # If every healthy pitcher exceeded remaining salary, pair with 1 unlocked batter salary trim
            if not fixed_p:
                unlocked_b_slots = [s for s in range(1, 9) if not locked[s]]
                for cand_p in unlocked_healthy_p:
                    p_rec = pmap[cand_p]
                    if str(p_rec.get("opponent_code", "") or "").upper() in h_teams:
                        continue
                    for s_trim in unlocked_b_slots:
                        other_sal = sum(int(float(pmap[cur_pids[s]].get("salary", 0) or 0)) for s in range(1, 9) if s != s_trim)
                        budget = salary_cap - int(float(p_rec.get("salary", 0) or 0)) - other_sal
                        if budget < 2000:
                            continue
                        for cand_b in unlocked_cheap_b:
                            if cand_b in cur_pids:
                                continue
                            b_rec = pmap[cand_b]
                            if int(float(b_rec.get("salary", 0) or 0)) > budget:
                                break
                            trial = list(cur_pids)
                            trial[0] = cand_p
                            trial[s_trim] = cand_b
                            if _lineup_valid_rules(trial, pmap, salary_cap=salary_cap) and not _is_taken(trial):
                                cur_pids = trial
                                did_swap = True
                                fixed_p = True
                                broken_unlocked = [s for s in broken_unlocked if s not in (0, s_trim)]
                                break
                        if fixed_p:
                            break
                    if fixed_p:
                        break

        # Case 3: Surgical stack-preserving unlocked Batter replacement(s)
        for s_bad in list(broken_unlocked):
            if s_bad == 0 or locked[s_bad]:
                continue
            bad_team = str(pmap[cur_pids[s_bad]].get("team_code", "") or "").upper() if cur_pids[s_bad] in pmap else ""
            prim_team = _primary_stack_team(cur_pids, pmap, exclude_slot=s_bad)
            other_sal = sum(int(float(pmap[cur_pids[s]].get("salary", 0) or 0)) for s in range(9) if s != s_bad and cur_pids[s] in pmap)
            budget = salary_cap - other_sal

            best_1: Optional[Tuple[float, str]] = None
            for cand_b in unlocked_healthy_b:
                if cand_b in cur_pids:
                    continue
                b_rec = pmap[cand_b]
                if int(float(b_rec.get("salary", 0) or 0)) > budget:
                    continue
                if not _fits_slot(b_rec, s_bad):
                    continue
                trial = list(cur_pids)
                trial[s_bad] = cand_b
                if not _lineup_valid_rules(trial, pmap, salary_cap=salary_cap):
                    continue
                if _is_taken(trial):
                    continue
                # Score replacement: strongly prefer same team (preserves stack!), then confirmed + projection
                b_tm = str(b_rec.get("team_code", "") or "").upper()
                stack_bonus = 2.5 if (bad_team and b_tm == bad_team) else (1.5 if (prim_team and b_tm == prim_team) else 0.0)
                conf_bonus = 1.0 if bool(b_rec.get("is_confirmed_lineup", False)) else 0.0
                proj = float(b_rec.get("proj_market_anchored", b_rec.get("proj_fd_mean", 0.0)) or 0.0)
                sc = proj + stack_bonus + conf_bonus
                if best_1 is None or sc > best_1[0]:
                    best_1 = (sc, cand_b)

            if best_1 is not None:
                cur_pids[s_bad] = best_1[1]
                did_swap = True
                broken_unlocked.remove(s_bad)
                continue

            # 2-for-2 unlocked fallback when 1-for-1 cannot fit salary cap or positional slot
            unlocked_helpers = [s for s in range(1, 9) if (not locked[s]) and s != s_bad]
            best_2: Optional[Tuple[float, int, str, str]] = None
            for s_help in unlocked_helpers:
                base_sal = sum(int(float(pmap[cur_pids[s]].get("salary", 0) or 0)) for s in range(9) if s not in (s_bad, s_help))
                # Pick top 20 candidates for s_bad and 20 CHEAPEST viable unlocked helpers for s_help
                c_bad_list = [c for c in unlocked_healthy_b if c not in cur_pids and _fits_slot(pmap[c], s_bad)][:20]
                c_help_list = [c for c in unlocked_cheap_b if c not in cur_pids and _fits_slot(pmap[c], s_help)][:20]
                for cb in c_bad_list:
                    sb = int(float(pmap[cb].get("salary", 0) or 0))
                    for ch in c_help_list:
                        if ch == cb:
                            continue
                        sh = int(float(pmap[ch].get("salary", 0) or 0))
                        if base_sal + sb + sh > salary_cap:
                            break
                        trial = list(cur_pids)
                        trial[s_bad] = cb
                        trial[s_help] = ch
                        if not _lineup_valid_rules(trial, pmap, salary_cap=salary_cap):
                            continue
                        if _is_taken(trial):
                            continue
                        sc = (
                            float(pmap[cb].get("proj_fd_mean", 0.0) or 0.0)
                            + float(pmap[ch].get("proj_fd_mean", 0.0) or 0.0)
                            + (2.5 if str(pmap[cb].get("team_code", "")).upper() == bad_team else 0.0)
                        )
                        if best_2 is None or sc > best_2[0]:
                            best_2 = (sc, s_help, cb, ch)
            if best_2 is not None:
                _, s_help, cb, ch = best_2
                cur_pids[s_bad] = cb
                cur_pids[s_help] = ch
                did_swap = True
                broken_unlocked.remove(s_bad)
                if s_help in broken_unlocked:
                    broken_unlocked.remove(s_help)

        # Case 4: Opt-in --reopt-ev-threshold upgrade on healthy unlocked bats (OFF by default!)
        if (not broken_unlocked) and reopt_ev_threshold is not None and reopt_ev_threshold > 0.0:
            for s_u in range(1, 9):
                if locked[s_u]:
                    continue
                cur_b = cur_pids[s_u]
                cur_proj = float(pmap[cur_b].get("proj_market_anchored", pmap[cur_b].get("proj_fd_mean", 0.0)) or 0.0)
                other_sal = sum(int(float(pmap[cur_pids[s]].get("salary", 0) or 0)) for s in range(9) if s != s_u)
                budget = salary_cap - other_sal
                best_up: Optional[Tuple[float, str]] = None
                for cand_b in unlocked_healthy_b[:40]:
                    if cand_b in cur_pids or not _fits_slot(pmap[cand_b], s_u):
                        continue
                    if int(float(pmap[cand_b].get("salary", 0) or 0)) > budget:
                        continue
                    cand_proj = float(pmap[cand_b].get("proj_market_anchored", pmap[cand_b].get("proj_fd_mean", 0.0)) or 0.0)
                    gain = cand_proj - cur_proj
                    if gain < float(reopt_ev_threshold):
                        continue
                    trial = list(cur_pids)
                    trial[s_u] = cand_b
                    if not _lineup_valid_rules(trial, pmap, salary_cap=salary_cap):
                        continue
                    if _is_taken(trial):
                        continue
                    if best_up is None or gain > best_up[0]:
                        best_up = (gain, cand_b)
                if best_up is not None:
                    cur_pids[s_u] = best_up[1]
                    did_swap = True
                    summary.reopt_upgrades += 1

        # Re-enforce latest-start UTIL across unlocked slots only (if any slot changed)
        if did_swap:
            if not used_pool_repair:
                cur_pids = _optimize_unlocked_util_slot(cur_pids, locked, pmap)
            # Verify absolute lock immutability!
            for s_i in range(9):
                if locked[s_i] and cur_pids[s_i] != orig_pids[s_i]:
                    raise RuntimeError(f"Lock-time immutability violated on entry {eid} slot {s_i}!")
            summary.entries_swapped += 1
            summary.slots_swapped += sum(1 for a, b in zip(orig_pids, cur_pids) if a != b)
        else:
            summary.entries_unchanged += 1

        if broken_unlocked:
            summary.unresolved_entries.append(f"{eid}:slots={broken_unlocked}")

        contest_used_counts[cid][frozenset(cur_pids)] += 1
        final_by_row[r_i] = cur_pids

    # Write output template strictly positionally (preserving row 0 & cols[13:] byte-for-byte!)
    for r_i, row in enumerate(raw_rows[1:], start=1):
        if r_i in final_by_row:
            new_tokens = [_fmt(pid) for pid in final_by_row[r_i]]
            if len(row) < 13:
                row = row + [""] * (13 - len(row))
            out_rows.append(row[:4] + new_tokens + row[13:])
        else:
            out_rows.append(row)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(out_rows)

    # Hard QC Gate via portfolio_qc_mlb.py (lock-aware when --now is set!)
    qc = validate_portfolio_csv(
        dst,
        players_df=pdf,
        template_csv=src,
        stances_csv=stances_csv,
        weather_flags_csv=weather_flags_csv,
        now_str=now_str,
    )
    summary.qc_passed = qc.passed and (len(summary.unresolved_entries) == 0)
    summary.qc_violations = list(qc.hard_violations)
    if summary.unresolved_entries:
        summary.qc_violations.append(f"Unresolved broken unlocked entries: {summary.unresolved_entries[:5]}")

    if commit_grading and (not dry_run) and summary.qc_passed and grading_csv is not None:
        g_path = Path(grading_csv)
        existing_gdf = pd.read_csv(g_path) if g_path.exists() else None
        updated_gdf = build_grading_df_from_upload_csv(dst, pdf, existing_grading_df=existing_gdf)
        synced_path, prev_path = sync_grading_manifest_atomic(g_path, updated_gdf)
        summary.grading_synced = True
        summary.grading_csv = str(synced_path)
        summary.grading_backup_csv = str(prev_path) if prev_path is not None else None

    return summary


def _load_backup_pool_csv(pool_csv: Path) -> Dict[str, List[List[str]]]:
    """Load sleeve-matched backup lineups from a CSV (e.g. grading/pool CSV with sleeve + 9 slot cols)."""
    df = pd.read_csv(pool_csv)
    slot_cols = ("P", "C/1B", "2B", "3B", "SS", "OF1", "OF2", "OF3", "UTIL")
    if not all(c in df.columns for c in slot_cols):
        raise ValueError(f"Backup pool CSV {pool_csv.name} missing required slot columns {slot_cols}")
    out: Dict[str, List[List[str]]] = defaultdict(list)
    for _, row in df.iterrows():
        sleeve = str(row.get("sleeve", "quarter_150") or "quarter_150").strip()
        out[sleeve].append([_strip_pid(row[c]) for c in slot_cols])
    return dict(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen-card surgical MLB late-swapper (hard exit 0/1 QC gate).")
    ap.add_argument("--source", required=True, type=Path, help="Frozen FanDuel upload CSV (NEVER overwritten).")
    ap.add_argument("--output", required=True, type=Path, help="Destination swapped FanDuel upload CSV.")
    ap.add_argument("--players-csv", required=True, type=Path, help="Player pool CSV with projections/start times/lineup status.")
    ap.add_argument("--now", default=None, help="Lock cutoff timestamp (ISO-8601 or HH:MM ET).")
    ap.add_argument("--pool-csv", type=Path, default=None, help="Optional sleeve-matched backup lineup pool CSV for pre-lock PPD/SP repair.")
    ap.add_argument("--slate-lock-utc", default=None, help="Optional ISO-8601 UTC slate lock cutoff for doubleheader-safe live lineup fetch.")
    ap.add_argument("--fetch-live-lineups", action="store_true", help="Refresh 3-state confirmed lineups & weather from MLB Stats API.")
    ap.add_argument("--date", default=None, help="Slate date YYYY-MM-DD (used with --fetch-live-lineups and grading manifest sync).")
    ap.add_argument("--grading-csv", type=Path, default=None, help="Canonical grading manifest CSV (defaults to output/fd_portfolio_for_grading_<date>.csv when --date is set).")
    ap.add_argument("--commit-grading", action=argparse.BooleanOptionalAction, default=True, help="Atomically sync fd_portfolio_for_grading_<date>.csv (with .prev.csv backup) on committed swaps (default: True).")
    ap.add_argument("--dry-run", action="store_true", help="Preview swap without syncing grading manifest.")
    ap.add_argument("--stances", type=Path, default=None, help="Optional stances_YYYY-MM-DD.csv.")
    ap.add_argument("--weather-flags", type=Path, default=None, help="Optional weather_flags_YYYY-MM-DD.csv.")
    ap.add_argument("--reopt-ev-threshold", type=float, default=None, help="Opt-in EV/proj gain threshold to upgrade healthy unlocked bats.")
    ap.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = ap.parse_args(argv)

    players_df = pd.read_csv(args.players_csv)
    if args.fetch_live_lineups:
        from datetime import date as date_cls

        gdate = date_cls.fromisoformat(args.date) if args.date else None
        allowed_pks = (
            players_df["game_pk"].dropna().astype(int).unique().tolist()
            if "game_pk" in players_df.columns and players_df["game_pk"].notna().any()
            else None
        )
        lock_dt = None
        if args.slate_lock_utc:
            lock_dt = datetime.fromisoformat(args.slate_lock_utc.replace("Z", "+00:00"))
        states = fetch_mlb_slate_lineup_states(
            game_date=gdate,
            slate_lock_utc=lock_dt,
            allowed_game_pks=allowed_pks,
        )
        players_df, _ = apply_three_state_starter_gate(players_df, states)

    pool_lineups = _load_backup_pool_csv(args.pool_csv) if args.pool_csv is not None else None
    resolved_grading_csv = args.grading_csv
    if resolved_grading_csv is None and args.date:
        resolved_grading_csv = REPO_ROOT / "output" / f"fd_portfolio_for_grading_{args.date}.csv"

    res = swap_scratches_on_card(
        args.source,
        args.output,
        players_df,
        now_str=args.now,
        pool_lineups=pool_lineups,
        reopt_ev_threshold=args.reopt_ev_threshold,
        stances_csv=args.stances,
        weather_flags_csv=args.weather_flags,
        commit_grading=bool(args.commit_grading and not args.dry_run and resolved_grading_csv is not None),
        grading_csv=resolved_grading_csv,
        dry_run=bool(args.dry_run),
    )

    if args.json:
        print(json.dumps(res.__dict__, indent=2))
    else:
        status = "PASS (exit 0)" if res.qc_passed else "FAIL (exit 1)"
        print(f"=== MLB SURGICAL LATE-SWAP: {status} ===")
        print(f"Frozen Source: {res.source_csv}")
        print(f"Swapped Card : {res.output_csv}")
        print(
            f"Now={res.now_str} | Entries={res.entries_total} | Swapped={res.entries_swapped} "
            f"| Unchanged={res.entries_unchanged} | SlotsSwapped={res.slots_swapped} "
            f"| PoolRepairs={res.pool_repairs} | LockedPreserved={res.locked_slots_preserved}"
        )
        if res.qc_violations:
            for v in res.qc_violations[:15]:
                print(f"  [FAIL] {v}")
    return 0 if res.qc_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
