"""Hard exit 0/1 FanDuel MLB portfolio QC validator gate.

Validates any exported FanDuel MLB upload CSV (parsed strictly positionally via
``csv.reader`` — never ``csv.DictReader``) against all zero-tolerance FanDuel MLB
Classic invariants:
  1. Exact 9 slots [P, C/1B, 2B, 3B, SS, OF, OF, OF, UTIL], $35,000 cap, 1 P + 8 H.
  2. Valid FanDuel positional eligibility for every slot.
  3. Max 4 hitters per team; 0 hitters facing lineup's own Pitcher.
  4. 0 true openers (<2.5 IP) in P; QC warning on short-leash (2.5-4.5 IP) SPs.
  5. 0 confirmed-out/injured/bench bats on POSTED teams; 0 RED_PPD players;
     0 YELLOW_DELAY Starting Pitchers.
  6. 0 intra-contest duplicate lineups (per contest_id).
  7. Latest-start UTIL invariant satisfied whenever positionally legal.
  8. Positional template integrity (duplicate OF headers, right-side player ref
     columns, zero blank gaps before final entry row).
  9. Stance bans (MaxPct == 0) strictly 0% exposure; max exposure caps respected.

Exits 0 ONLY when hard_violations == 0; exits 1 otherwise.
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

from slate_optimizer.ingestion.text_utils import normalize_mlb_team
from slate_optimizer.optimizer.export import (
    FANDUEL_UPLOAD_COLUMNS,
    _lineup_to_row,
    _parse_positions,
    _start_time_sort_key,
    extract_template_player_pool,
)
from slate_optimizer.optimizer.stances import (
    apply_stances_to_dataset,
    apply_weather_flags_to_dataset,
    load_stances_csv,
    load_weather_flags_csv,
)

SLOT_REQ_TOKENS: Tuple[Tuple[str, frozenset[str]], ...] = (
    ("P", frozenset({"P"})),
    ("C/1B", frozenset({"C", "1B"})),
    ("2B", frozenset({"2B"})),
    ("3B", frozenset({"3B"})),
    ("SS", frozenset({"SS"})),
    ("OF", frozenset({"OF"})),
    ("OF", frozenset({"OF"})),
    ("OF", frozenset({"OF"})),
    ("UTIL", frozenset({"C", "1B", "2B", "3B", "SS", "OF"})),
)


@dataclass
class QCReport:
    csv_path: str
    total_entry_rows: int = 0
    contests: Dict[str, int] = field(default_factory=dict)
    hard_violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    summary: Dict[str, object] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return len(self.hard_violations) == 0 and self.total_entry_rows > 0


def _strip_player_id(token: str) -> str:
    txt = str(token or "").strip().strip('"')
    if ":" in txt:
        return txt.split(":", 1)[0].strip()
    return txt


def _parse_qc_now(
    now_str: Optional[str],
    *,
    reference_et_date: Optional[datetime] = None,
) -> Tuple[Optional[datetime], Optional[float]]:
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
    dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("America/New_York"))
    # Strict UTC-only cutoff for ISO-8601 timestamps (never wrap around midnight ET!)
    return dt.astimezone(timezone.utc), None


def _parse_rec_utc(rec: Dict) -> Optional[datetime]:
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


def _is_qc_rec_locked(rec: Dict, now_utc: Optional[datetime], now_et_min: Optional[float]) -> bool:
    if now_utc is None and now_et_min is None:
        return False
    g_dt = _parse_rec_utc(rec)
    if now_utc is not None and g_dt is not None:
        return g_dt <= now_utc
    if now_et_min is not None:
        raw_min = rec.get("game_start_minutes")
        if raw_min is not None and not pd.isna(raw_min):
            try:
                return float(raw_min) <= now_et_min
            except (TypeError, ValueError):
                pass
    # Fail-closed when --now is set and player lacks a parseable start timestamp!
    return True


def validate_portfolio_csv(
    upload_csv: Path | str,
    *,
    players_df: Optional[pd.DataFrame] = None,
    template_csv: Optional[Path | str] = None,
    stances_csv: Optional[Path | str] = None,
    weather_flags_csv: Optional[Path | str] = None,
    allow_unmatched_stances: bool = False,
    now_str: Optional[str] = None,
    salary_cap: int = 35_000,
    opener_ip_cutoff: float = 2.5,
    short_leash_ip_cutoff: float = 4.5,
) -> QCReport:
    """Validate an exported FanDuel MLB upload CSV against all hard invariants."""
    target = Path(upload_csv)
    report = QCReport(csv_path=str(target))
    if not target.exists():
        report.hard_violations.append(f"Upload CSV does not exist: {target}")
        return report

    # Parse CSV strictly positionally via csv.reader
    with open(target, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        report.hard_violations.append("Upload CSV is empty.")
        return report

    header = rows[0]
    is_template_format = bool(header and header[0].strip().lower() == "entry_id")
    slot_offset = 4 if is_template_format else 0

    # 1. Header & positional template integrity
    expected_slots = FANDUEL_UPLOAD_COLUMNS
    actual_slots = [c.strip() for c in header[slot_offset : slot_offset + 9]]
    if actual_slots != expected_slots:
        report.hard_violations.append(
            f"Header slots mismatch at cols {slot_offset}..{slot_offset+8}: expected {expected_slots}, got {actual_slots}"
        )

    if template_csv is not None and Path(template_csv).exists():
        with open(template_csv, newline="", encoding="utf-8-sig") as tfh:
            t_rows = list(csv.reader(tfh))
        if len(t_rows) != len(rows):
            report.hard_violations.append(
                f"Template row count mismatch: template has {len(t_rows)} rows, export has {len(rows)} rows"
            )
        elif t_rows[0] != rows[0]:
            report.hard_violations.append("Row 0 header differs from source FanDuel template.")
        else:
            # Verify right-side columns (cols[13:]) preserved verbatim on every row
            mismatched_right = 0
            for r_i, (tr, er) in enumerate(zip(t_rows[1:], rows[1:]), start=2):
                if tr[13:] != er[13:]:
                    mismatched_right += 1
                    if mismatched_right <= 3:
                        report.hard_violations.append(
                            f"Row {r_i}: right-side reference columns (cols[13:]) were altered from source template."
                        )
            if mismatched_right > 3:
                report.hard_violations.append(
                    f"Total {mismatched_right} rows had altered right-side template columns."
                )

    # Resolve player lookup table (passed players_df or embedded template ref table)
    if players_df is None or players_df.empty:
        ref_df, _ = extract_template_player_pool(target)
        if ref_df.empty and template_csv is not None:
            ref_df, _ = extract_template_player_pool(template_csv)
        pdf = ref_df
    else:
        pdf = players_df.copy()

    if pdf.empty:
        report.hard_violations.append("No player pool metadata available for QC validation.")
        return report

    pdf["fd_player_id"] = pdf["fd_player_id"].astype(str).str.strip()
    unmatched_stances: List[str] = []
    if stances_csv is not None:
        stances = load_stances_csv(stances_csv)
        pdf, matched_stances, unmatched_stances = apply_stances_to_dataset(pdf, stances)
        if unmatched_stances:
            msg = (
                f"Unmatched stances rows ({len(unmatched_stances)}): {unmatched_stances}. "
                "Fix player names/team/pos or pass --allow-unmatched-stances."
            )
            if allow_unmatched_stances:
                report.warnings.append(msg)
            else:
                report.hard_violations.append(msg)
    else:
        matched_stances = {}
    if weather_flags_csv is not None:
        wflags = load_weather_flags_csv(weather_flags_csv)
        pdf, _ = apply_weather_flags_to_dataset(pdf, wflags)

    pmap: Dict[str, Dict] = pdf.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")
    now_utc, now_et_min = _parse_qc_now(now_str, reference_et_date=_infer_slate_et_date(pdf))

    # Walk rows checking blank-row gaps before final entry row
    seen_blank_before_entry = False
    saw_entry = False
    contest_seen_sets: Dict[str, set[frozenset[str]]] = defaultdict(set)
    contest_counts: Counter[str] = Counter()
    player_usage: Counter[str] = Counter()
    short_leash_used: set[str] = set()
    yellow_hitters_used: set[str] = set()
    salaries: List[int] = []

    for r_i, row in enumerate(rows[1:], start=2):
        if is_template_format:
            first_cell = row[0].strip().strip('"') if row else ""
            if not first_cell.isdigit():
                if saw_entry and (not first_cell):
                    seen_blank_before_entry = True
                continue
            if seen_blank_before_entry:
                report.hard_violations.append(f"Row {r_i}: entry row appears after a blank row (FanDuel ignores trailing rows).")
                seen_blank_before_entry = False
            saw_entry = True
            entry_id = first_cell
            contest_id = row[1].strip().strip('"') if len(row) > 1 else "DEFAULT"
        else:
            if not row or not any(c.strip() for c in row):
                continue
            saw_entry = True
            entry_id = f"row_{r_i}"
            contest_id = "UPLOAD"

        report.total_entry_rows += 1
        contest_counts[contest_id] += 1
        slot_tokens = row[slot_offset : slot_offset + 9]
        if len(slot_tokens) != 9 or any(not str(t).strip() for t in slot_tokens):
            report.hard_violations.append(f"Entry {entry_id} (row {r_i}): incomplete 9-player lineup.")
            continue

        pids = [_strip_player_id(t) for t in slot_tokens]
        if len(set(pids)) != 9:
            report.hard_violations.append(f"Entry {entry_id} (row {r_i}): duplicate player inside lineup.")
            continue

        missing_ids = [pid for pid in pids if pid not in pmap]
        if missing_ids:
            report.hard_violations.append(f"Entry {entry_id} (row {r_i}): unknown fd_player_id(s): {missing_ids[:3]}")
            continue

        # Intra-contest duplicate check
        lset = frozenset(pids)
        if lset in contest_seen_sets[contest_id]:
            report.hard_violations.append(f"Entry {entry_id} (row {r_i}): intra-contest duplicate lineup in contest {contest_id}.")
        contest_seen_sets[contest_id].add(lset)

        # Build player dicts for checks
        recs = [pmap[pid] for pid in pids]
        for pid in pids:
            player_usage[pid] += 1

        # Salary cap
        tot_sal = int(sum(int(float(r.get("salary", 0) or 0)) for r in recs))
        salaries.append(tot_sal)
        if tot_sal > salary_cap:
            report.hard_violations.append(f"Entry {entry_id}: salary ${tot_sal} exceeds cap ${salary_cap}.")

        # 1 P + 8 H and positional eligibility per slot
        p_cnt = sum(1 for r in recs if str(r.get("player_type", "")).lower() == "pitcher")
        if p_cnt != 1:
            report.hard_violations.append(f"Entry {entry_id}: has {p_cnt} pitchers (expected 1).")

        for s_i, ((sname, req_toks), rec) in enumerate(zip(SLOT_REQ_TOKENS, recs)):
            role = str(rec.get("player_type", "")).lower()
            rpos = str(rec.get("roster_position", "") or "").strip()
            pos = str(rec.get("position", "") or "").strip()
            eff_pos = rpos if rpos and rpos.upper() not in ("", "NAN", "NONE") else pos
            ptoks = set(_parse_positions(eff_pos))
            if s_i == 0:
                if role != "pitcher" or "P" not in ptoks:
                    report.hard_violations.append(f"Entry {entry_id}: non-pitcher in P slot ({rec.get('full_name')}).")
            else:
                if role == "pitcher" or not (ptoks & req_toks):
                    report.hard_violations.append(
                        f"Entry {entry_id}: player {rec.get('full_name')} ({eff_pos}) ineligible for {sname} slot."
                    )

        # Team stacking limit (<= 4 hitters/team) & 0 hitters facing own pitcher
        p_rec = recs[0]
        p_opp = normalize_mlb_team(p_rec.get("opponent_code", "") or p_rec.get("opponent", ""))
        h_recs = recs[1:]
        h_teams = [normalize_mlb_team(r.get("team_code", "") or r.get("team", "")) for r in h_recs]
        if p_opp and p_opp in h_teams:
            report.hard_violations.append(
                f"Entry {entry_id}: hitter(s) facing own pitcher {p_rec.get('full_name')} (opp={p_opp})."
            )
        t_cnts = Counter(h_teams)
        if t_cnts and max(t_cnts.values()) > 4:
            report.hard_violations.append(f"Entry {entry_id}: >4 hitters from one team ({dict(t_cnts)}).")

        # Pitcher opener exclusion & short-leash warning
        p_ip_raw = p_rec.get("bpp_innings")
        if p_ip_raw is not None and not pd.isna(p_ip_raw):
            p_ip = float(p_ip_raw)
            if p_ip < opener_ip_cutoff:
                report.hard_violations.append(
                    f"Entry {entry_id}: true opener in P ({p_rec.get('full_name')}, IP={p_ip:.2f} < {opener_ip_cutoff})."
                )
            elif p_ip < short_leash_ip_cutoff:
                short_leash_used.add(f"{p_rec.get('full_name')} ({p_ip:.2f} IP)")

        # Weather, injury, confirmed-lineup, and stance-ban checks (skipping lock-immutable slots when --now is set)
        locked_flags = [_is_qc_rec_locked(r, now_utc, now_et_min) for r in recs]
        for s_i, (pid, rec) in enumerate(zip(pids, recs)):
            if locked_flags[s_i]:
                continue
            role = str(rec.get("player_type", "")).lower()
            wflag = str(rec.get("weather_flag", "GREEN") or "GREEN").upper()
            if wflag == "RED_PPD":
                report.hard_violations.append(f"Entry {entry_id}: RED_PPD player included ({rec.get('full_name')}).")
            elif wflag == "YELLOW_DELAY":
                if role == "pitcher":
                    report.hard_violations.append(
                        f"Entry {entry_id}: YELLOW_DELAY Starting Pitcher included ({rec.get('full_name')})."
                    )
                else:
                    yellow_hitters_used.add(str(rec.get("full_name")))

            inj = str(rec.get("injury_indicator", "") or "").upper().strip()
            if inj in {"O", "OUT", "IL", "IL10", "IL15", "IL60", "SUSP", "NA", "DTD_OUT"}:
                report.hard_violations.append(f"Entry {entry_id}: injured/out player ({rec.get('full_name')}, {inj}).")

            lstat = str(rec.get("lineup_status", "") or "").upper().strip()
            if lstat == "POSTED" and role != "pitcher" and not bool(rec.get("is_confirmed_lineup", True)):
                report.hard_violations.append(
                    f"Entry {entry_id}: unconfirmed/bench batter on POSTED team ({rec.get('full_name')})."
                )

            stag = str(rec.get("starter_tag", "") or "").upper().strip()
            if role == "pitcher" and stag == "NON_PROBABLE_SP":
                report.hard_violations.append(
                    f"Entry {entry_id}: NON_PROBABLE_SP pitcher included ({rec.get('full_name')})."
                )

            if bool(rec.get("stance_banned", False)):
                report.hard_violations.append(
                    f"Entry {entry_id}: stance-banned player included ({rec.get('full_name')})."
                )

        # Latest-start UTIL invariant check (respecting locked slots when --now is set!)
        if not locked_flags[8]:
            unlocked_h_slots = [s for s in range(1, 9) if not locked_flags[s]]
            unlocked_h_recs = [recs[s] for s in unlocked_h_slots]
            h_starts = [_start_time_sort_key(r) for r in unlocked_h_recs]
            if any(s is not None for s in h_starts) and len({s for s in h_starts if s is not None}) >= 2:
                util_start = _start_time_sort_key(recs[8])
                if not any(locked_flags):
                    lu_df = pd.DataFrame([{**pmap[pid], "fd_player_id": pid} for pid in pids])
                    try:
                        opt_row = _lineup_to_row(lu_df, enforce_latest_util=True)
                        opt_util_start = _start_time_sort_key(pmap[opt_row[8]])
                        if opt_util_start is not None and (util_start is None or util_start < opt_util_start):
                            report.hard_violations.append(
                                f"Entry {entry_id}: latest-start UTIL violated "
                                f"(UTIL={recs[8].get('full_name')} start={util_start}, "
                                f"legal later hitter={pmap[opt_row[8]].get('full_name')} start={opt_util_start})."
                            )
                    except ValueError:
                        pass
                else:
                    # Partial lock: check if a strictly later unlocked hitter can legally swap into UTIL
                    # while remaining unlocked hitters fill the remaining unlocked positional slots.
                    non_util_unlocked = [s for s in unlocked_h_slots if s != 8]
                    unlocked_pids = [pids[s] for s in unlocked_h_slots]

                    def _fits_u(pid_u: str, s_idx: int) -> bool:
                        rr = pmap[pid_u]
                        rp = str(rr.get("roster_position", "") or "").strip()
                        pp = str(rr.get("position", "") or "").strip()
                        ep = rp if rp and rp.upper() not in ("", "NAN", "NONE") else pp
                        return bool(set(_parse_positions(ep)) & SLOT_REQ_TOKENS[s_idx][1])

                    def _can_fill(rem_p: List[str], sls: List[int]) -> bool:
                        if not sls:
                            return True
                        s0 = sls[0]
                        for i_p, p0 in enumerate(rem_p):
                            if _fits_u(p0, s0) and _can_fill(rem_p[:i_p] + rem_p[i_p + 1 :], sls[1:]):
                                return True
                        return False

                    for u_pid in unlocked_pids:
                        st_u = _start_time_sort_key(pmap[u_pid])
                        if st_u is not None and (util_start is None or st_u > util_start):
                            if _can_fill([p for p in unlocked_pids if p != u_pid], non_util_unlocked):
                                report.hard_violations.append(
                                    f"Entry {entry_id}: latest-start UTIL violated among unlocked slots "
                                    f"(UTIL={recs[8].get('full_name')} start={util_start}, "
                                    f"legal later unlocked hitter={pmap[u_pid].get('full_name')} start={st_u})."
                                )
                                break

    # Check stance bans, max exposure caps, and min exposure floors across the full book
    if report.total_entry_rows > 0 and matched_stances:
        tol = (1.0 / max(1, report.total_entry_rows)) + 1e-6
        for pid, rule in matched_stances.items():
            real_exp = player_usage.get(pid, 0) / float(report.total_entry_rows)
            if rule.is_ban and player_usage.get(pid, 0) > 0:
                report.hard_violations.append(f"Stance BAN violated for {rule.name}: {real_exp:.1%} exposure.")
            elif real_exp > rule.max_pct + tol:
                report.hard_violations.append(
                    f"Stance MaxPct violated for {rule.name}: {real_exp:.1%} > {rule.max_pct:.1%}."
                )
            if (not rule.is_ban) and rule.min_pct > 0.0:
                rec_m = pmap.get(pid, {})
                w_excl = bool(rec_m.get("weather_excluded", False)) or str(rec_m.get("weather_flag", "GREEN")).upper() == "RED_PPD"
                inj_m = str(rec_m.get("injury_indicator", "") or "").upper().strip()
                is_inactive = (
                    w_excl
                    or inj_m in {"O", "OUT", "IL", "IL10", "IL15", "IL60", "SUSP", "NA", "DTD_OUT"}
                    or str(rec_m.get("starter_tag", "") or "").upper().strip() in {"BENCH_EXCLUDED", "NON_PROBABLE_SP"}
                )
                if not is_inactive and real_exp + tol < rule.min_pct:
                    report.hard_violations.append(
                        f"Stance MinPct floor violated for {rule.name}: {real_exp:.1%} < {rule.min_pct:.1%}."
                    )

    if short_leash_used:
        report.warnings.append(f"Short-leash starter(s) (<{short_leash_ip_cutoff} IP) used: {sorted(short_leash_used)}")
    if yellow_hitters_used:
        report.warnings.append(f"YELLOW_DELAY hitters included ({len(yellow_hitters_used)}): {sorted(yellow_hitters_used)[:6]}")

    report.contests = dict(contest_counts)
    report.summary = {
        "total_entry_rows": report.total_entry_rows,
        "contests": dict(contest_counts),
        "avg_salary": round(float(sum(salaries) / len(salaries)), 1) if salaries else 0.0,
        "min_salary": min(salaries) if salaries else 0,
        "max_salary": max(salaries) if salaries else 0,
        "hard_violations": len(report.hard_violations),
        "warnings": len(report.warnings),
    }
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hard exit 0/1 FanDuel MLB portfolio QC validator gate.")
    ap.add_argument("upload_csv", type=Path, help="Exported FanDuel MLB upload CSV to validate.")
    ap.add_argument("--players-csv", type=Path, default=None, help="Optional player pool CSV with full metadata.")
    ap.add_argument("--template-csv", type=Path, default=None, help="Optional source FanDuel template for exact integrity check.")
    ap.add_argument("--stances", type=Path, default=None, help="Optional stances_YYYY-MM-DD.csv.")
    ap.add_argument("--allow-unmatched-stances", action="store_true", help="Warn instead of failing on unmatched stances rows.")
    ap.add_argument("--weather-flags", type=Path, default=None, help="Optional weather_flags_YYYY-MM-DD.csv.")
    ap.add_argument("--now", default=None, help="Optional lock cutoff timestamp (ISO-8601 or HH:MM ET) for post-lock QC.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = ap.parse_args(argv)

    players_df = pd.read_csv(args.players_csv) if args.players_csv is not None else None
    rep = validate_portfolio_csv(
        args.upload_csv,
        players_df=players_df,
        template_csv=args.template_csv,
        stances_csv=args.stances,
        weather_flags_csv=args.weather_flags,
        allow_unmatched_stances=args.allow_unmatched_stances,
        now_str=args.now,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "passed": rep.passed,
                    "summary": rep.summary,
                    "hard_violations": rep.hard_violations,
                    "warnings": rep.warnings,
                },
                indent=2,
            )
        )
    else:
        status = "PASS (exit 0)" if rep.passed else "FAIL (exit 1)"
        print(f"=== MLB PORTFOLIO QC GATE: {status} ===")
        print(f"File: {rep.csv_path}")
        print(f"Entries: {rep.total_entry_rows} | Contests: {rep.contests}")
        print(
            f"Salary: min=${rep.summary.get('min_salary', 0)} avg=${rep.summary.get('avg_salary', 0):.0f} "
            f"max=${rep.summary.get('max_salary', 0)}"
        )
        if rep.warnings:
            print(f"Warnings ({len(rep.warnings)}):")
            for w in rep.warnings:
                print(f"  [WARN] {w}")
        if rep.hard_violations:
            print(f"HARD VIOLATIONS ({len(rep.hard_violations)}):")
            for v in rep.hard_violations[:25]:
                print(f"  [FAIL] {v}")

    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
