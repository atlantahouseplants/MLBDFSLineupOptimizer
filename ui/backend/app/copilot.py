"""Deterministic $0 Python Copilot with optional live gemini-3.1-flash-lite synthesis."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import httpx

# Live Gemini API model (per gemini-api-dev skill: NEVER deprecated gemini-2.5-* or ?key=)
GEMINI_MODEL_ID = "gemini-3.1-flash-lite"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL_ID}:generateContent"


def _build_deterministic_brief(
    query: str,
    slate_payload: Dict[str, object],
    stress_payload: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Answer operator questions deterministically at $0 using exact loaded portfolio facts."""
    q = (query or "").strip().lower()
    kpis = slate_payload.get("kpis") or {}
    pitchers: List[Dict] = list(slate_payload.get("pitchers") or [])
    batters: List[Dict] = list(slate_payload.get("batters") or [])
    stacks: List[Dict] = list(slate_payload.get("stack_matrix") or [])

    slate_date = slate_payload.get("slate_date", "")
    sleeve = slate_payload.get("selected_sleeve", "")

    top_p = [p for p in pitchers if float(p.get("port_pct", 0)) > 0][:5]
    top_b = [b for b in batters if float(b.get("port_pct", 0)) > 0][:6]
    overweight_b = sorted(batters, key=lambda r: -float(r.get("leverage", 0)))[:5]
    fades_p = sorted([p for p in pitchers if float(p.get("own_pct", 0)) >= 8.0], key=lambda r: float(r.get("leverage", 0)))[:4]
    unconf_players = [
        p for p in (pitchers + batters)
        if float(p.get("port_pct", 0)) > 0 and str(p.get("starter_tag", "")).upper() == "UNCONFIRMED_LATE"
    ]
    yellow_players = [
        p for p in (pitchers + batters)
        if float(p.get("port_pct", 0)) > 0 and str(p.get("weather_flag", "")).upper() == "YELLOW_DELAY"
    ]

    bullets: List[str] = []

    if any(k in q for k in ("risk", "weather", "unconfirmed", "late", "delay", "scratch")):
        unconf_d = float(kpis.get("unconfirmed_late_dollars", 0))
        yellow_d = float(kpis.get("yellow_delay_dollars", 0))
        bullets.append(
            f"Slate {slate_date} ({sleeve}): ${unconf_d:.2f} exposed to UNCONFIRMED_LATE bats and ${yellow_d:.2f} in YELLOW_DELAY games out of ${float(kpis.get('buyin_dollars', 0)):.2f} buy-in."
        )
        if unconf_players:
            names = ", ".join(f"{p['full_name']} ({p['team_code']}, {p['port_pct']:.1f}%)" for p in unconf_players[:5])
            bullets.append(f"Top UNCONFIRMED_LATE exposure: {names}.")
        else:
            bullets.append("0 active portfolio players tagged UNCONFIRMED_LATE.")
        if yellow_players:
            ynames = ", ".join(f"{p['full_name']} ({p['team_code']}, {p['port_pct']:.1f}%)" for p in yellow_players[:5])
            bullets.append(f"YELLOW_DELAY players in portfolio: {ynames}.")
        else:
            bullets.append("0 active portfolio players in YELLOW_DELAY games.")

    elif any(k in q for k in ("pitcher", "sp", "ace", "mound")):
        if top_p:
            p_str = "; ".join(
                f"{p['full_name']} ({p['team_code']} ${p['salary']}, {p['port_pct']:.1f}% vs {p['own_pct']:.1f}% own, lev {p['leverage']:+.1f}%)"
                for p in top_p
            )
            bullets.append(f"Top Pitchers ({sleeve}): {p_str}.")
        if fades_p:
            f_str = "; ".join(f"{p['full_name']} ({p['port_pct']:.1f}% vs {p['own_pct']:.1f}% own)" for p in fades_p[:3])
            bullets.append(f"Biggest Chalk SP Fades: {f_str}.")

    elif any(k in q for k in ("stack", "team", "correlat")):
        if stacks:
            s_str = "; ".join(
                f"{s['team']} (4-man {s['stack_4_pct']:.1f}%, 3-man {s['stack_3_pct']:.1f}%, total {s['total_stacked_pct']:.1f}%)"
                for s in stacks[:6]
            )
            bullets.append(f"Primary Stack Distribution ({sleeve}): {s_str}.")
        else:
            bullets.append("No 3-man or 4-man stacks detected in active view.")

    elif any(k in q for k in ("stress", "bust", "downside", "cvar", "tail")):
        bullets.append(
            f"Sleeve {sleeve} Risk Profile: Ensemble EV {float(kpis.get('ensemble_ev', 0)):.3f}x, OOS EV {float(kpis.get('oos_ev', 0)):.3f}x, P(Profit) {float(kpis.get('profit_pct', 0)):.1f}%, CVaR10 ${float(kpis.get('cvar10_dollars', 0)):.2f}."
        )
        if stress_payload and stress_payload.get("scenarios"):
            for sc in list(stress_payload["scenarios"])[:4]:
                bullets.append(
                    f"{sc['scenario']}: EV {sc['ev_mult']:.3f}x (ROI {sc['roi_pct']:+.1f}%), P(Profit) {sc['profit_pct']:.1f}%, CVaR10 ${sc['cvar10_dollars']:.2f}."
                )
        else:
            bullets.append("Run the Stress Tester to evaluate Top-Pitcher Bust and Top-Stack Bust drawdowns directly on the float32 matrix.")

    else:
        # Executive portfolio audit summary
        bullets.append(
            f"Portfolio Audit ({slate_date} / {sleeve}): {int(kpis.get('entries', 0))} entries (${float(kpis.get('buyin_dollars', 0)):.2f}), Ensemble EV {float(kpis.get('ensemble_ev', 0)):.3f}x, OOS EV {float(kpis.get('oos_ev', 0)):.3f}x, P(Profit) {float(kpis.get('profit_pct', 0)):.1f}%, P(Top 1%) {float(kpis.get('top1_pct', 0)):.1f}%."
        )
        if top_p:
            bullets.append(
                "Core Pitchers: " + ", ".join(f"{p['full_name']} {p['port_pct']:.1f}% ({p['leverage']:+.1f}% lev)" for p in top_p[:3]) + "."
            )
        if stacks:
            bullets.append(
                "Core Stacks: " + ", ".join(f"{s['team']} {s['total_stacked_pct']:.1f}% (4x: {s['stack_4']})" for s in stacks[:4]) + "."
            )
        if overweight_b:
            bullets.append(
                "Highest Leverage Bats: " + ", ".join(f"{b['full_name']} ({b['team_code']}, {b['leverage']:+.1f}% lev)" for b in overweight_b[:4]) + "."
            )
        bullets.append(
            f"Risk Checks: UNCONFIRMED_LATE ${float(kpis.get('unconfirmed_late_dollars', 0)):.2f} | YELLOW_DELAY ${float(kpis.get('yellow_delay_dollars', 0)):.2f} | Alignment: {'OK' if slate_payload.get('alignment_ok') else 'MISMATCH'}."
        )

    return {
        "mode": "deterministic_python",
        "model": "deterministic-v1 ($0)",
        "answer": "\n".join(f"- {b}" for b in bullets),
        "bullets": bullets,
    }


def answer_copilot_query(
    query: str,
    slate_payload: Dict[str, object],
    *,
    stress_payload: Optional[Dict[str, object]] = None,
    use_llm: bool = False,
) -> Dict[str, object]:
    """Run deterministic $0 Copilot by default; optionally synthesize via live gemini-3.1-flash-lite."""
    base = _build_deterministic_brief(query, slate_payload, stress_payload=stress_payload)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not use_llm or not api_key:
        return base

    prompt = (
        "You are an elite MLB DFS quantitative portfolio risk analyst. "
        "Using ONLY the verified telemetry below (never invent numbers), answer the operator's question concisely in 3-5 bullet points.\n\n"
        f"Verified Telemetry:\n{base['answer']}\n\n"
        f"Operator Question: {query}\n"
    )
    try:
        resp = httpx.post(
            GEMINI_ENDPOINT,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400},
            },
            timeout=12.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        if text:
            return {
                "mode": "gemini_llm",
                "model": GEMINI_MODEL_ID,
                "answer": text,
                "bullets": [ln.lstrip("-•* ").strip() for ln in text.splitlines() if ln.strip()],
            }
    except Exception:
        # Clean deterministic fallback if offline or API unavailable
        pass

    return base
