"""QF5 pack intake — parse the N-S Master Pack into typed records.

The pack's CSVs are multi-table documents (stacked sections with
different headers), so naive DictReader reading silently corrupts
rows. This intake splits sections on header rows, coerces numerics
explicitly, and records every parse decision. Values that fail to
parse become None (MISSING) — never 0.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

GATE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _num(v):
    if v is None:
        return None
    s = str(v).strip().replace(",", "").replace("$", "").replace("%", "")
    if s in ("", "-", "."):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def read_csv_sections(path: str | Path) -> list[dict]:
    """Split a stacked-section CSV into [{headers, rows(list[dict])}].
    A new section starts when a row's first cell matches a known
    header vocabulary and differs from the current section's."""
    text = Path(path).read_text(encoding="utf-8-sig")
    raw_rows = list(csv.reader(text.splitlines()))
    sections: list[dict] = []
    cur: dict | None = None
    for r in raw_rows:
        if not r or all(not c.strip() for c in r):
            continue
        first = r[0].strip()
        if cur is None or first in HEADER_VOCAB and first != cur["headers"][0]:
            cur = {"headers": [c.strip() for c in r], "rows": []}
            sections.append(cur)
            continue
        row = {h: (r[i] if i < len(r) else "") for i, h in enumerate(cur["headers"])}
        cur["rows"].append(row)
    return sections


HEADER_VOCAB = frozenset({
    "Gate ID", "Pair ID", "Ticker", "Flag ID", "Strategy ID",
    "Risk Parameter", "Target Date", "Status Category", "Cluster ID",
    "Line Item / Chamber", "Stress Metric / Contagion Channel",
    "Source Ref ID", "PACKET 6: LIVE TRADE EXECUTION JOURNAL & PERFORMANCE LOG/Trade ID",
    "TOTAL PORTFOLIO OPTIONS ALLOCATION",
})


def _section_by_first_header(sections: list[dict], first: str) -> dict | None:
    for s in sections:
        if s["headers"] and s["headers"][0] == first:
            return s
    return None


def parse_telemetry(csv_path: str | Path) -> dict:
    """Returns {pairs: [...], tickers: {sym: {...}}} from the stacked
    03_LIVE_TELEMETRY_PAIRS.csv (pairs block + ticker block)."""
    sections = read_csv_sections(csv_path)
    pairs_sec = _section_by_first_header(sections, "Pair ID")
    tick_sec = _section_by_first_header(sections, "Ticker")
    pairs = []
    if pairs_sec:
        for r in pairs_sec["rows"]:
            pairs.append({
                "pair_id": r.get("Pair ID", "").strip(),
                "short_leg": r.get("Short Leg", "").strip(),
                "long_leg": r.get("Long Leg", "").strip(),
                "thesis": r.get("Thesis & Economic Transmission Mechanism", ""),
                "short_price": _num(r.get("Short Price")),
                "long_price": _num(r.get("Long Price")),
                "short_vol_pct": _num(r.get("Short Vol")),
                "long_vol_pct": _num(r.get("Long Vol")),
                "vol_adj_share_ratio": _num(r.get("Vol-Adjusted Share Ratio")),
                "hedge_allocation": _num(r.get("Hedge Allocation ($ Long / $10k Short)")),
                "stance": r.get("Pair Stance & Posture", ""),
            })
    tickers: dict[str, dict] = {}
    if tick_sec:
        for r in tick_sec["rows"]:
            sym = r.get("Ticker", "").strip()
            if not sym:
                continue
            tickers[sym] = {
                "name": r.get("Asset Name / Economic Role", ""),
                "spot_raw": r.get("Spot Price (Live/Hybrid)", ""),
                "spot": _num(r.get("Spot Price (Live/Hybrid)")),
                "daily_change_pct": _num(r.get("Daily Change (%)")),
                "baseline": _num(r.get("Baseline (Fri Dec 11 MOC)")),
                "low52": _num(r.get("52-Week Low")),
                "high52": _num(r.get("52-Week High")),
                "vol30_est_pct": _num(r.get("30D Vol (est)")),
                "beta_est": _num(r.get("Beta (est)")),
                "signal": r.get("Telemetry Signal / Regime", ""),
            }
    return {"pairs": pairs, "tickers": tickers,
            "sections": len(sections)}


def parse_gates(csv_path: str | Path) -> list[dict]:
    sections = read_csv_sections(csv_path)
    sec = _section_by_first_header(sections, "Gate ID")
    gates = []
    if not sec:
        return gates
    for r in sec["rows"]:
        gates.append({
            "gate_id": r.get("Gate ID", "").strip(),
            "cluster": r.get("Cluster ID", "").strip(),
            "target_flags": [f.strip() for f in
                             r.get("Target Flags", "").split(",") if f.strip()],
            "catalyst": r.get("Catalyst / Telemetry Metric", ""),
            "target_date_raw": r.get("Target Date / Window", "").strip(),
            "trigger": r.get("Trigger Threshold", ""),
            "baseline_telemetry": r.get("Fri Dec 11 Baseline Telemetry & Breaking Intel", ""),
            "state_dec11": r.get("Live Gate State", "").strip(),
            "directive": r.get("Automated Action Directive", ""),
            "linked_expression": r.get("Linked Expression ID", "").strip(),
            "falsifier": r.get("Compounding Variable & Falsifier Check", ""),
        })
    return gates


def parse_priority_flags(csv_path: str | Path) -> list[dict]:
    sections = read_csv_sections(csv_path)
    sec = _section_by_first_header(sections, "Flag ID")
    flags = []
    if not sec:
        return flags
    for r in sec["rows"]:
        flags.append({
            "flag_id": r.get("Flag ID", "").strip(),
            "filing_section": r.get("SEC Filing Section & Source", ""),
            "anchor": r.get("Forensic Chamber & Core Anchor", ""),
            "consensus": r.get("Consensus / LCD Narrative", ""),
            "upgraded_signal": r.get("Upgraded N-S Forensic Signal", ""),
            "cluster": r.get("Cluster ID", "").strip(),
            "priority_score": _num(r.get("Priority Score")),
            "tier_posture": r.get("Priority Tier & Posture", ""),
        })
    return flags


def parse_options(csv_path: str | Path) -> list[dict]:
    sections = read_csv_sections(csv_path)
    sec = _section_by_first_header(sections, "Strategy ID")
    out = []
    if not sec:
        return out
    for r in sec["rows"]:
        sid = r.get("Strategy ID", "").strip()
        if not sid or sid.startswith("TOTAL"):
            continue
        out.append({
            "strategy_id": sid,
            "structure": r.get("Structure & Catalyst Rationale", ""),
            "expiration": r.get("Expiration Date", "").strip(),
            "dte_at_dec11": _num(r.get("DTE (Days)")),
            "long_strike": _num(r.get("Long Strike ($)")),
            "short_strike": _num(r.get("Short Strike ($)")),
            "net_debit": _num(r.get("Net Debit ($)")),
            "spread_width": _num(r.get("Spread Width ($)")),
            "breakeven": _num(r.get("Breakeven Price ($)")),
            "pct_move_to_breakeven": _num(r.get("% Move to Breakeven")),
            "max_loss": _num(r.get("Max Loss / Contract ($)")),
            "max_gain": _num(r.get("Max Gain / Contract ($)")),
            "risk_reward": _num(r.get("Risk/Reward (x:1)")),
            "risk_budget": _num(r.get("Risk Budget ($)")),
        })
    return out


def parse_credit_model(csv_path: str | Path) -> dict:
    sections = read_csv_sections(csv_path)
    items_sec = _section_by_first_header(sections, "Line Item / Chamber")
    items = []
    if items_sec:
        for r in items_sec["rows"]:
            items.append({
                "item": r.get("Line Item / Chamber", ""),
                "categorization": r.get("Accounting Categorization", ""),
                "q3fy27_B": _num(r.get("Q3 FY27 Reported ($B)")),
                "prior_B": _num(r.get("Prior Period / Ref ($B)")),
                "delta": r.get("QoQ / 9M Delta", ""),
                "citation": r.get("SEC Filing Note / Citation", ""),
                "vulnerability": r.get("Forensic Audit Vulnerability & Risk Implication", ""),
            })
    stress_sec = _section_by_first_header(sections, "Stress Metric / Contagion Channel")
    stress = []
    if stress_sec:
        for r in stress_sec["rows"]:
            stress.append({
                "metric": r.get("Stress Metric / Contagion Channel", ""),
                "baseline_B": _num(r.get("Baseline (Reported Q3 FY27)")),
                "s1_moderate_B": _num(r.get("Scenario 1: Moderate (10% Stress)")),
                "s2_severe_B": _num(r.get("Scenario 2: Severe (20% Stress)")),
                "s3_extreme_B": _num(r.get("Scenario 3: Extreme (35% Collapse)")),
                "mechanics": r.get("Stress Transmission Mechanics & Gating Directives", ""),
            })
    return {"items": items, "stress": stress}


def parse_journal(csv_path: str | Path) -> dict:
    sections = read_csv_sections(csv_path)
    src_sec = _section_by_first_header(sections, "Source Ref ID")
    sources = []
    if src_sec:
        for r in src_sec["rows"]:
            sources.append({
                "ref": r.get("Source Ref ID", "").strip(),
                "document": r.get("Document / Accession No.", ""),
                "section": r.get("Filing Section & Page", ""),
                "verified_metric": r.get("Verified Disclosed Metric / Content", ""),
                "not_disclosed": r.get("[NOT DISCLOSED] Forensic Omission", ""),
                "gate_linkage": r.get("Gating Trigger Linkage", ""),
                "venue": r.get("Regulatory Venue / Jurisdiction", ""),
            })
    trades = []
    for s in sections:
        if s["headers"] and s["headers"][0].endswith("/Trade ID"):
            for r in s["rows"]:
                vals = list(r.values())
                trades.append({"raw": vals})
    return {"sources": sources, "trades_raw": trades}
