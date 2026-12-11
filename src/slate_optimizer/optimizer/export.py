"""FanDuel lineup export helpers bound to optimizer outputs."""
from __future__ import annotations

import csv
import os
import shutil
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from slate_optimizer.ingestion.text_utils import normalize_mlb_team_series
from .solver import LineupResult

FANDUEL_UPLOAD_COLUMNS = ["P", "C/1B", "2B", "3B", "SS", "OF", "OF", "OF", "UTIL"]
FANDUEL_TEMPLATE_META_COLUMNS = ["entry_id", "contest_id", "contest_name", "entry_fee"]


def _parse_positions(value: str) -> List[str]:
    if not isinstance(value, str):
        return []
    tokens = value.upper().replace("-", "/").split("/")
    return [token.strip() for token in tokens if token.strip()]


def _pop_candidate(rows: List[Dict], tokens: Sequence[str]) -> Dict:
    desired = {token.upper() for token in tokens if token}
    if not desired:
        raise ValueError("No tokens supplied for slot selection")
    best_idx = None
    best_len = None
    for idx, row in enumerate(rows):
        positions = set(_parse_positions(row.get("position")))
        if positions and positions.intersection(desired):
            length = len(positions) or 1
            if best_idx is None or length < best_len:
                best_idx = idx
                best_len = length
    if best_idx is None:
        raise ValueError(f"Unable to fill slot with tokens={tuple(desired)}")
    return rows.pop(best_idx)


def _pop_outfielder(rows: List[Dict]) -> Dict:
    return _pop_candidate(rows, ["OF"])


def _pop_util(rows: List[Dict]) -> Dict:
    hitters = [
        (idx, row)
        for idx, row in enumerate(rows)
        if str(row.get("player_type", "")).lower() != "pitcher"
    ]
    if not hitters:
        raise ValueError("Unable to assign UTIL slot (no hitters remaining)")
    idx, _ = hitters[0]
    return rows.pop(idx)


def _start_time_sort_key(row: Dict) -> Optional[float]:
    """Return numeric start-time ordering key (higher = later start), or None if absent.

    Prefers authoritative ISO-8601 UTC timestamps (``game_start_utc``, then
    ``game_start_time``) over ET minute-of-day ``game_start_minutes`` so late
    West Coast / post-midnight UTC transitions sort monotonically.
    """
    for col in ("game_start_utc", "game_start_time"):
        ts = row.get(col)
        if ts is not None and not pd.isna(ts) and str(ts).strip():
            try:
                parsed = pd.to_datetime(ts, utc=True, errors="coerce")
                if pd.notna(parsed):
                    return float(parsed.value)
            except Exception:
                pass
    mins = row.get("game_start_minutes")
    if mins is not None and not pd.isna(mins):
        try:
            return float(mins)
        except (TypeError, ValueError):
            pass
    return None


def _lineup_to_row(
    lineup_df: pd.DataFrame,
    *,
    enforce_latest_util: bool = True,
    id_to_token: Optional[Dict[str, str]] = None,
) -> List[str]:
    required_cols = {"fd_player_id", "position", "player_type"}
    missing = required_cols.difference(lineup_df.columns)
    if missing:
        raise ValueError(f"Lineup dataframe missing required columns: {sorted(missing)}")

    rows = lineup_df.to_dict("records")
    for row in rows:
        raw_id = row.get("fd_player_id", "")
        raw_str = str(raw_id).strip()
        if "-" in raw_str:
            row["fd_player_id"] = raw_str
        else:
            try:
                row["fd_player_id"] = str(int(float(raw_str)))
            except (ValueError, TypeError):
                row["fd_player_id"] = raw_str
        # Prefer roster_position (full FanDuel eligibility) over position
        roster_pos = str(row.get("roster_position", "")).strip()
        raw_pos = str(row.get("position", "")).strip()
        row["position"] = roster_pos if roster_pos and roster_pos.upper() not in ("", "NAN", "NONE") else raw_pos
        row["player_type"] = str(row.get("player_type", ""))

    slots = [
        ("P", ["P"]),
        ("C/1B", ["C", "1B"]),
        ("2B", ["2B"]),
        ("3B", ["3B"]),
        ("SS", ["SS"]),
        ("OF1", ["OF"]),
        ("OF2", ["OF"]),
        ("OF3", ["OF"]),
    ]

    def _fits(row: Dict, tokens: List[str]) -> bool:
        positions = set(_parse_positions(row.get("position")))
        return bool(positions.intersection(t.upper() for t in tokens))

    def _backtrack(remaining: List[Dict], slot_idx: int, assigned: List[Dict]) -> bool:
        if slot_idx == len(slots):
            return True
        _, tokens = slots[slot_idx]
        for i, row in enumerate(remaining):
            if _fits(row, tokens):
                rest = remaining[:i] + remaining[i + 1 :]
                assigned.append(row)
                if _backtrack(rest, slot_idx + 1, assigned):
                    return True
                assigned.pop()
        return False

    def _fmt(pid: str) -> str:
        if id_to_token and pid in id_to_token:
            return id_to_token[pid]
        return pid

    # Latest-start UTIL invariant: whenever hitters have distinct start times, test hitters
    # in descending start-time order so the latest-starting legal hitter always occupies UTIL.
    hitters = [r for r in rows if str(r.get("player_type", "")).lower() != "pitcher"]
    start_keys = [_start_time_sort_key(r) for r in hitters]
    has_distinct_starts = (
        enforce_latest_util
        and any(k is not None for k in start_keys)
        and len({k for k in start_keys if k is not None}) >= 2
    )

    if has_distinct_starts:
        # Sort candidate UTIL hitters descending by start time (latest first); tie-break by id
        util_order = sorted(
            hitters,
            key=lambda r: (
                _start_time_sort_key(r) if _start_time_sort_key(r) is not None else -float("inf"),
                r["fd_player_id"],
            ),
            reverse=True,
        )
        for util_cand in util_order:
            others = [r for r in rows if r["fd_player_id"] != util_cand["fd_player_id"]]
            assigned_u: List[Dict] = []
            if _backtrack(others, 0, assigned_u):
                return [_fmt(r["fd_player_id"]) for r in assigned_u] + [_fmt(util_cand["fd_player_id"])]
        raise ValueError("Unable to assign all players to valid FanDuel slots")

    assigned: List[Dict] = []
    if not _backtrack(rows, 0, assigned):
        raise ValueError("Unable to assign all players to valid FanDuel slots")

    # The UTIL slot gets whoever is left
    assigned_ids = {r["fd_player_id"] for r in assigned}
    util_candidates = [r for r in rows if r["fd_player_id"] not in assigned_ids]
    if not util_candidates:
        raise ValueError("No player remaining for UTIL slot")
    util_player = util_candidates[0]
    if str(util_player.get("player_type", "")).lower() == "pitcher":
        raise ValueError("Pitcher cannot occupy UTIL slot")

    return [_fmt(r["fd_player_id"]) for r in assigned] + [_fmt(util_player["fd_player_id"])]


def validate_fanduel_lineups(lineups: Sequence[LineupResult]) -> List[Tuple[int, str]]:
    errors: List[Tuple[int, str]] = []
    for lineup_number, lineup in enumerate(lineups, start=1):
        try:
            _lineup_to_row(lineup.dataframe)
        except ValueError as exc:
            errors.append((lineup_number, str(exc)))
    return errors


def lineups_to_fanduel_upload(lineups: Sequence[LineupResult], *, strict: bool = False) -> pd.DataFrame:
    if not lineups:
        return pd.DataFrame(columns=FANDUEL_UPLOAD_COLUMNS)
    rows: List[List[str]] = []
    errors: List[Tuple[int, str]] = []
    for lineup_number, lineup in enumerate(lineups, start=1):
        try:
            rows.append(_lineup_to_row(lineup.dataframe))
        except ValueError as exc:
            errors.append((lineup_number, str(exc)))
    if errors:
        first_lineup, first_error = errors[0]
        message = (
            f"Skipped {len(errors)} FanDuel-invalid lineup(s) during export. "
            f"First skipped lineup #{first_lineup}: {first_error}"
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    # Invalid lineups are dropped only after warning or raising in strict mode.
    upload_df = pd.DataFrame(rows, columns=FANDUEL_UPLOAD_COLUMNS)
    return upload_df


def write_fanduel_upload(lineups: Sequence[LineupResult], output_path: Path | str) -> pd.DataFrame:
    upload_df = lineups_to_fanduel_upload(lineups)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    upload_df.to_csv(output, index=False)
    return upload_df


def extract_template_entries(csv_path: Path | str) -> Optional[pd.DataFrame]:
    """Extract entry metadata rows from a FanDuel upload template CSV.

    Returns a DataFrame with entry_id, contest_id, contest_name, entry_fee
    columns, or None if the file is not an upload template.
    """
    csv_path = Path(csv_path)
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if not header or header[0].strip().lower() != "entry_id":
            return None
        entries: List[Dict[str, str]] = []
        for row in reader:
            if len(row) < 4:
                continue
            entry_id = row[0].strip().strip('"')
            if not entry_id:
                continue
            entries.append({
                "entry_id": entry_id,
                "contest_id": row[1].strip().strip('"'),
                "contest_name": row[2].strip().strip('"'),
                "entry_fee": row[3].strip().strip('"'),
            })
    if not entries:
        return None
    return pd.DataFrame(entries)


def assign_lineups_to_contests(
    n_lineups: int,
    template_entries: pd.DataFrame,
) -> Dict[str, List[Optional[int]]]:
    """Deal lineup indexes across the contests in an entries template.

    Phase 1 deals unique lineups round-robin across contests so every contest
    inherits the portfolio's exposure profile. Phase 2 (shortage) reuses
    lineups across contests — legal on FanDuel — but never repeats a lineup
    within the same contest. Entries that still cannot be filled get None.

    Returns {contest_id: [lineup_index or None, ...]} with one slot per entry,
    contests in first-appearance order.
    """
    contest_ids = list(dict.fromkeys(template_entries["contest_id"].astype(str)))
    entry_counts = template_entries["contest_id"].astype(str).value_counts().to_dict()
    assigned: Dict[str, List[Optional[int]]] = {cid: [] for cid in contest_ids}

    next_lineup = 0
    active = [cid for cid in contest_ids if entry_counts.get(cid, 0) > 0]
    while active and next_lineup < n_lineups:
        for cid in list(active):
            if next_lineup >= n_lineups:
                break
            assigned[cid].append(next_lineup)
            next_lineup += 1
            if len(assigned[cid]) >= entry_counts[cid]:
                active.remove(cid)

    # Shortage: reuse lineups from other contests, skipping any already in this one.
    for cid in contest_ids:
        used = set(assigned[cid])
        candidates = (idx for idx in range(n_lineups) if idx not in used)
        while len(assigned[cid]) < entry_counts.get(cid, 0):
            idx = next(candidates, None)
            if idx is None:
                break
            assigned[cid].append(idx)
        while len(assigned[cid]) < entry_counts.get(cid, 0):
            assigned[cid].append(None)
    return assigned


def lineups_to_fanduel_template(
    lineups: Sequence[LineupResult],
    template_entries: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build a FanDuel-ready upload CSV with entry metadata.

    If *template_entries* is provided (from extract_template_entries), the
    output includes entry_id/contest_id/contest_name/entry_fee columns so the
    CSV can be uploaded directly to FanDuel. When the template spans multiple
    contests, lineups are dealt round-robin across contests and a lineup is
    never assigned twice within the same contest; entries that cannot be
    filled without an in-contest duplicate are omitted from the output.
    """
    base_df = lineups_to_fanduel_upload(lineups)
    if base_df.empty:
        return base_df

    if template_entries is None or template_entries.empty:
        return base_df

    template_entries = template_entries.reset_index(drop=True)
    assignment = assign_lineups_to_contests(len(base_df), template_entries)

    # Walk entries in template order, consuming each contest's dealt lineups.
    # Rows are built positionally because the upload columns contain
    # duplicate labels (three OF slots).
    cursors: Dict[str, int] = {cid: 0 for cid in assignment}
    rows: List[List] = []
    for _, entry in template_entries.iterrows():
        cid = str(entry["contest_id"])
        slot = cursors.get(cid, 0)
        cursors[cid] = slot + 1
        contest_slots = assignment.get(cid, [])
        lineup_idx = contest_slots[slot] if slot < len(contest_slots) else None
        if lineup_idx is None:
            continue
        rows.append(list(entry.values) + list(base_df.iloc[lineup_idx].values))

    columns = list(template_entries.columns) + list(base_df.columns)
    return pd.DataFrame(rows, columns=columns)


def lineup_pitcher_and_primary_stack(lineup: LineupResult) -> Tuple[str, str]:
    """Return ``(pitcher_id, primary_stack_team)`` for deterministic stride dealing."""
    ldf = lineup.dataframe
    roles = ldf["player_type"].astype(str).str.lower()
    p_rows = ldf[roles == "pitcher"]
    pid = str(p_rows.iloc[0]["fd_player_id"]).strip() if not p_rows.empty else "NONE"
    b_rows = ldf[roles != "pitcher"]
    if b_rows.empty or "team_code" not in b_rows.columns:
        return pid, "NONE"
    vc = b_rows["team_code"].astype(str).str.upper().value_counts()
    top_tm = sorted(vc.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[0][0]
    return pid, str(top_tm)


def deal_sleeve_lineups_stride(
    lineups: Sequence[LineupResult],
    contest_counts: Dict[str, int],
    *,
    oos_evs: Optional[Sequence[float]] = None,
    allow_repeat_across_contests: bool = False,
) -> Dict[str, List[int]]:
    """Stride-deal lineups by ``(Pitcher, PrimaryStack)`` across contests in a sleeve.

    Guarantees:
      1. Zero intra-contest duplicate lineups (a lineup index never appears twice in the same contest).
      2. Balanced ``(Pitcher, PrimaryStack)`` distribution across sibling contests.
      3. On small/mid slates with ``allow_repeat_across_contests=True``, cycles cleanly across
         distinct contests when ``len(lineups) < sum(contest_counts.values())``.
    """
    n_lu = len(lineups)
    cids = list(contest_counts.keys())
    dealt: Dict[str, List[int]] = {cid: [] for cid in cids}
    if n_lu == 0 or not cids:
        return dealt

    # Order lineups by (Pitcher, PrimaryStack) so stride dealing distributes stacks evenly
    order = list(range(n_lu))
    order.sort(
        key=lambda i: (
            lineup_pitcher_and_primary_stack(lineups[i]),
            -(float(oos_evs[i]) if oos_evs is not None and i < len(oos_evs) else float(lineups[i].total_projection)),
            i,
        )
    )

    # Phase 1: Unique round-robin stride across contests
    active = [cid for cid in cids if contest_counts.get(cid, 0) > 0]
    cursor = 0
    while active and cursor < len(order):
        for cid in list(active):
            if cursor >= len(order):
                break
            dealt[cid].append(order[cursor])
            cursor += 1
            if len(dealt[cid]) >= contest_counts[cid]:
                active.remove(cid)

    # Phase 2: Controlled cross-contest repeat cycling (never intra-contest!)
    if allow_repeat_across_contests:
        for c_pos, cid in enumerate(cids):
            need = contest_counts.get(cid, 0)
            used = set(dealt[cid])
            # Offset starting index per contest so contests don't get identical prefix subsets
            offset = (c_pos * max(1, len(order) // max(1, len(cids)))) % len(order)
            rotated = order[offset:] + order[:offset]
            for idx in rotated:
                if len(dealt[cid]) >= need:
                    break
                if idx not in used:
                    dealt[cid].append(idx)
                    used.add(idx)

    return dealt


def extract_template_player_pool(template_path: Path | str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Extract the embedded right-side FanDuel player reference table via positional ``csv.reader``.

    Returns ``(players_df, id_to_upload_token)`` where ``id_to_upload_token`` maps
    ``fd_player_id -> "Id:Full Name"`` exactly as listed in the template.
    """
    target = Path(template_path)
    ref_header: Optional[List[str]] = None
    ref_start_col: Optional[int] = None
    records: List[Dict[str, str]] = []
    id_to_token: Dict[str, str] = {}

    with open(target, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if ref_header is None:
                for ci, cell in enumerate(row):
                    if cell.strip().lower() == "player id + player name":
                        ref_start_col = ci
                        ref_header = [c.strip() for c in row[ci:]]
                        break
                continue
            assert ref_start_col is not None
            if len(row) <= ref_start_col + 1:
                continue
            token = row[ref_start_col].strip()
            pid = row[ref_start_col + 1].strip()
            if not pid:
                continue
            rec: Dict[str, str] = {}
            for offset, col_name in enumerate(ref_header):
                if col_name:
                    val = row[ref_start_col + offset].strip() if ref_start_col + offset < len(row) else ""
                    rec[col_name] = val
            records.append(rec)
            if token:
                id_to_token[pid] = token

    if not records:
        return pd.DataFrame(), id_to_token

    raw_df = pd.DataFrame(records)
    pos_s = raw_df.get("Position", pd.Series("", index=raw_df.index)).fillna("").astype(str).str.upper().str.strip()
    rpos_s = raw_df.get("Roster Position", pos_s).fillna(pos_s).astype(str).str.upper().str.strip()
    is_p = (pos_s == "P") | (rpos_s == "P")
    team_norm = normalize_mlb_team_series(raw_df.get("Team", pd.Series("", index=raw_df.index)))
    opp_norm = normalize_mlb_team_series(raw_df.get("Opponent", pd.Series("", index=raw_df.index)))
    full_names = raw_df.get("Nickname", pd.Series("", index=raw_df.index)).astype(str).str.strip()
    first_names = raw_df.get("First Name", full_names.str.split().str[0].fillna("")).astype(str).str.strip()
    last_names = raw_df.get("Last Name", full_names.str.split().str[-1].fillna("")).astype(str).str.strip()
    game_col = raw_df.get("Game", pd.Series("", index=raw_df.index)).astype(str).str.strip()
    out = pd.DataFrame(
        {
            "fd_player_id": raw_df.get("Id", "").astype(str).str.strip(),
            "full_name": full_names,
            "first_name": first_names,
            "last_name": last_names,
            "player_type": ["pitcher" if p else "batter" for p in is_p],
            "position": pos_s,
            "roster_position": rpos_s,
            "salary": pd.to_numeric(raw_df.get("Salary", 0), errors="coerce").fillna(0).astype(int),
            "fd_fppg": pd.to_numeric(raw_df.get("FPPG", 0.0), errors="coerce").fillna(0.0),
            "fppg": pd.to_numeric(raw_df.get("FPPG", 0.0), errors="coerce").fillna(0.0),
            "fd_game": game_col,
            "game": game_col,
            "team": team_norm,
            "opponent": opp_norm,
            "team_code": team_norm,
            "opponent_code": opp_norm,
            "injury_indicator": raw_df.get("Injury Indicator", "").astype(str).str.upper().str.strip(),
            "probable_pitcher": raw_df.get("Probable Pitcher", "").astype(str).str.strip(),
            "batting_order_position": pd.to_numeric(raw_df.get("Batting Order", pd.NA), errors="coerce"),
        }
    )
    return out, id_to_token


def write_fanduel_template_positional(
    template_path: Path | str,
    output_path: Path | str,
    contest_lineup_rows: Dict[str, List[List[str]]],
) -> Tuple[int, int]:
    """Write a FanDuel entries upload CSV strictly positionally via ``csv.reader`` / ``csv.writer``.

    Preserves:
      - Row 0 header verbatim (including duplicate ``OF,OF,OF`` headers and trailing columns)
      - All right-side instructions and embedded player reference columns (``cols[13:]``)
      - All trailing player-reference rows after the last entry row
      - Replaces ONLY ``cols[4:13]`` on real entry rows (``col[0].strip().isdigit()``).

    Returns ``(filled_entries, total_entry_rows)``.
    """
    src = Path(template_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cursors: Dict[str, int] = {cid: 0 for cid in contest_lineup_rows}
    filled = 0
    total_entry_rows = 0
    out_rows: List[List[str]] = []

    with open(src, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty template CSV: {src}")
        out_rows.append(header)

        for row in reader:
            if row and row[0].strip().strip('"').isdigit():
                total_entry_rows += 1
                cid = row[1].strip().strip('"') if len(row) > 1 else ""
                slots_list = contest_lineup_rows.get(cid, [])
                cur = cursors.get(cid, 0)
                if cur < len(slots_list):
                    slot_vals = slots_list[cur]
                    if len(slot_vals) != 9:
                        raise ValueError(f"Expected 9 FanDuel slots, got {len(slot_vals)} for contest {cid}")
                    if len(row) < 13:
                        row = row + [""] * (13 - len(row))
                    row = row[:4] + list(slot_vals) + row[13:]
                    cursors[cid] = cur + 1
                    filled += 1
            out_rows.append(row)

    with open(dst, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerows(out_rows)

    return filled, total_entry_rows


GRADING_PORTFOLIO_COLUMNS: Tuple[str, ...] = (
    "entry_id",
    "contest_id",
    "contest_name",
    "entry_fee",
    "sleeve",
    "P",
    "C/1B",
    "2B",
    "3B",
    "SS",
    "OF1",
    "OF2",
    "OF3",
    "UTIL",
    "salary",
    "proj_mean",
    "oos_ev",
    "pitcher_id",
    "pitcher_name",
    "primary_stack",
)


def write_grading_portfolio_csv(
    records: Sequence[Dict[str, object]],
    output_path: Path | str,
) -> Path:
    """Write canonical ``output/fd_portfolio_for_grading_<date>.csv`` at export time."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(records), columns=list(GRADING_PORTFOLIO_COLUMNS))
    df.to_csv(dst, index=False)
    return dst


def sync_grading_manifest_atomic(
    grading_path: Path | str,
    updated_df: pd.DataFrame,
) -> Tuple[Path, Optional[Path]]:
    """Archive ``.prev.csv`` backup and atomically replace ``fd_portfolio_for_grading_<date>.csv``."""
    dst = Path(grading_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    prev_path: Optional[Path] = None

    if dst.exists():
        candidate_prev = dst.with_name(f"{dst.stem}.prev.csv")
        fd_prev, tmp_prev = tempfile.mkstemp(prefix=".prev_", suffix=".csv", dir=str(dst.parent))
        os.close(fd_prev)
        try:
            shutil.copy2(dst, tmp_prev)
            os.replace(tmp_prev, candidate_prev)
            prev_path = candidate_prev
        except Exception:
            try:
                os.unlink(tmp_prev)
            except OSError:
                pass
            raise

    out_df = updated_df.copy()
    for col in GRADING_PORTFOLIO_COLUMNS:
        if col not in out_df.columns:
            out_df[col] = ""
    out_df = out_df[list(GRADING_PORTFOLIO_COLUMNS)]

    fd_tmp, tmp_dst = tempfile.mkstemp(prefix=".grading_", suffix=".csv", dir=str(dst.parent))
    os.close(fd_tmp)
    try:
        out_df.to_csv(tmp_dst, index=False)
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            os.unlink(tmp_dst)
        except OSError:
            pass
        raise

    return dst, prev_path


def build_grading_df_from_upload_csv(
    upload_csv: Path | str,
    players_df: pd.DataFrame,
    *,
    existing_grading_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Rebuild canonical grading manifest rows 1:1 from a validated FanDuel upload CSV."""
    from slate_optimizer.optimizer.slate_profiles import classify_contest_sleeve

    src = Path(upload_csv)
    pmap: Dict[str, Dict] = {}
    if players_df is not None and not players_df.empty and "fd_player_id" in players_df.columns:
        pdf = players_df.copy()
        pdf["fd_player_id"] = pdf["fd_player_id"].astype(str).str.strip()
        pmap = pdf.drop_duplicates("fd_player_id").set_index("fd_player_id").to_dict("index")

    existing_by_eid: Dict[str, Dict] = {}
    if existing_grading_df is not None and not existing_grading_df.empty and "entry_id" in existing_grading_df.columns:
        edf = existing_grading_df.copy()
        edf["entry_id"] = edf["entry_id"].astype(str).str.strip()
        existing_by_eid = edf.drop_duplicates("entry_id").set_index("entry_id").to_dict("index")

    def _strip_id(tok: str) -> str:
        t = str(tok or "").strip().strip('"')
        return t.split(":", 1)[0].strip() if ":" in t else t

    records: List[Dict[str, object]] = []
    with open(src, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return pd.DataFrame(columns=list(GRADING_PORTFOLIO_COLUMNS))
        is_template = bool(header[0].strip().lower() == "entry_id")
        slot_offset = 4 if is_template else 0

        for idx, row in enumerate(reader, start=1):
            if is_template:
                first_cell = row[0].strip().strip('"') if row else ""
                if not first_cell.isdigit():
                    continue
                eid = first_cell
                cid = row[1].strip().strip('"') if len(row) > 1 else ""
                cname = row[2].strip().strip('"') if len(row) > 2 else ""
                fee_raw = (row[3].strip().strip('"') if len(row) > 3 else "0").replace("$", "").replace(",", "")
                try:
                    fee = float(fee_raw)
                except ValueError:
                    fee = 0.25
            else:
                if not row or not any(c.strip() for c in row):
                    continue
                eid = str(idx)
                cid = "UPLOAD"
                cname = "MLB GPP"
                fee = 0.25

            slots = [str(t).strip() for t in row[slot_offset : slot_offset + 9]]
            if len(slots) != 9:
                continue
            pids = [_strip_id(s) for s in slots]
            prev = existing_by_eid.get(eid, {})
            sleeve = str(prev.get("sleeve") or classify_contest_sleeve(cname, fee, 150))
            oos_val = prev.get("oos_ev", 1.0)
            try:
                oos_f = float(oos_val)
            except (TypeError, ValueError):
                oos_f = 1.0

            recs = [pmap.get(pid, {}) for pid in pids]
            tot_sal = int(sum(int(float(r.get("salary", 0) or 0)) for r in recs))
            tot_proj = round(float(sum(float(r.get("proj_fd_mean", 0.0) or 0.0) for r in recs)), 2)
            p_name = str(recs[0].get("full_name", "") or prev.get("pitcher_name", ""))
            h_teams = [
                str(r.get("team_code", "") or r.get("team", "") or "").upper().strip()
                for r in recs[1:]
                if str(r.get("team_code", "") or r.get("team", "") or "").strip()
            ]
            if h_teams:
                top_tm, top_cnt = sorted(Counter(h_teams).items(), key=lambda kv: (-kv[1], kv[0]))[0]
                prim_stack = f"{top_tm}x{top_cnt}"
            else:
                prim_stack = str(prev.get("primary_stack", ""))

            records.append(
                {
                    "entry_id": eid,
                    "contest_id": cid or str(prev.get("contest_id", "")),
                    "contest_name": cname or str(prev.get("contest_name", "")),
                    "entry_fee": fee,
                    "sleeve": sleeve,
                    "P": slots[0],
                    "C/1B": slots[1],
                    "2B": slots[2],
                    "3B": slots[3],
                    "SS": slots[4],
                    "OF1": slots[5],
                    "OF2": slots[6],
                    "OF3": slots[7],
                    "UTIL": slots[8],
                    "salary": tot_sal,
                    "proj_mean": tot_proj,
                    "oos_ev": round(oos_f, 4),
                    "pitcher_id": pids[0],
                    "pitcher_name": p_name,
                    "primary_stack": prim_stack,
                }
            )
    return pd.DataFrame(records, columns=list(GRADING_PORTFOLIO_COLUMNS))


__all__ = [
    "FANDUEL_UPLOAD_COLUMNS",
    "GRADING_PORTFOLIO_COLUMNS",
    "assign_lineups_to_contests",
    "build_grading_df_from_upload_csv",
    "deal_sleeve_lineups_stride",
    "extract_template_entries",
    "extract_template_player_pool",
    "lineup_pitcher_and_primary_stack",
    "lineups_to_fanduel_upload",
    "sync_grading_manifest_atomic",
    "lineups_to_fanduel_template",
    "validate_fanduel_lineups",
    "write_fanduel_template_positional",
    "write_fanduel_upload",
    "write_grading_portfolio_csv",
]
