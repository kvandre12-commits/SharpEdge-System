#!/usr/bin/env python3
"""Summarize settled SharpEdge signal episodes without changing any model rule."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "spy_truth.db"


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def build_scorecard(db_path: str | Path, *, since: str | None = None, symbol: str = "SPY") -> dict[str, Any]:
    con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    where = "WHERE e.symbol=?"
    params: list[Any] = [symbol]
    if since:
        where += " AND e.session_date>=?"
        params.append(since)
    rows = con.execute(
        f"""
        SELECT e.state, e.direction, e.session_date, o.*
        FROM signal_episodes e
        LEFT JOIN episode_outcomes o ON o.episode_id=e.episode_id
        {where}
        ORDER BY e.observed_at
        """,
        params,
    ).fetchall()
    con.close()

    directional = [row for row in rows if row["direction"] != "neutral"]
    scored_15m = [row for row in directional if row["directional_return_15m_pct"] is not None]
    scored_eod = [row for row in directional if row["directional_return_eod_pct"] is not None]
    first_hits = [row["first_hit"] for row in rows if row["first_hit"]]

    states: list[dict[str, Any]] = []
    for state in sorted({str(row["state"]) for row in rows}):
        group = [row for row in rows if row["state"] == state]

        def average(field: str) -> float | None:
            values = [float(row[field]) for row in group if row[field] is not None]
            return _round(sum(values) / len(values)) if values else None

        states.append({
            "state": state,
            "episodes": len(group),
            "settled": sum(row["status"] == "settled" for row in group),
            "avg_directional_15m_pct": average("directional_return_15m_pct"),
            "avg_directional_60m_pct": average("directional_return_60m_pct"),
            "avg_directional_eod_pct": average("directional_return_eod_pct"),
            "avg_mfe_pct": average("mfe_pct"),
            "avg_mae_pct": average("mae_pct"),
        })

    def positive_rate(group: list[sqlite3.Row], field: str) -> float | None:
        if not group:
            return None
        return _round(sum(float(row[field]) > 0 for row in group) / len(group) * 100)

    return {
        "schema": "sharpedge.episode_scorecard.v1",
        "symbol": symbol,
        "since": since,
        "episodes": len(rows),
        "settled": sum(row["status"] == "settled" for row in rows),
        "tracking": sum(row["status"] == "tracking" for row in rows),
        "directional_scored_15m": len(scored_15m),
        "directional_positive_15m_rate_pct": positive_rate(scored_15m, "directional_return_15m_pct"),
        "directional_scored_eod": len(scored_eod),
        "directional_positive_eod_rate_pct": positive_rate(scored_eod, "directional_return_eod_pct"),
        "target_first": first_hits.count("target"),
        "invalidation_first": first_hits.count("invalidation"),
        "ambiguous_same_bar": first_hits.count("ambiguous_same_bar"),
        "by_state": states,
        "sample_warning": "Descriptive only; do not change rules from small or non-independent samples.",
    }


def render_text(card: dict[str, Any]) -> str:
    rate_15m = card["directional_positive_15m_rate_pct"]
    rate_eod = card["directional_positive_eod_rate_pct"]
    rate_15m_text = "n/a" if rate_15m is None else f"{rate_15m}%"
    rate_eod_text = "n/a" if rate_eod is None else f"{rate_eod}%"
    lines = [
        f"SharpEdge episode scorecard — {card['symbol']}",
        f"Episodes: {card['episodes']} | settled: {card['settled']} | tracking: {card['tracking']}",
        f"15m directional positive: {rate_15m_text} (n={card['directional_scored_15m']})",
        f"EOD directional positive: {rate_eod_text} (n={card['directional_scored_eod']})",
        f"First hit — target: {card['target_first']} | invalidation: {card['invalidation_first']} | ambiguous: {card['ambiguous_same_bar']}",
    ]
    for group in card["by_state"]:
        lines.append(
            f"- {group['state']}: n={group['episodes']}, settled={group['settled']}, "
            f"avg dir 15m={group['avg_directional_15m_pct']}%, "
            f"60m={group['avg_directional_60m_pct']}%, EOD={group['avg_directional_eod_pct']}%"
        )
    lines.append(card["sample_warning"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--since", help="inclusive YYYY-MM-DD lower bound")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        card = build_scorecard(args.db, since=args.since, symbol=args.symbol.upper())
    except (sqlite3.Error, OSError) as exc:
        parser.error(f"scorecard unavailable: {exc}")
    print(json.dumps(card, indent=2) if args.json else render_text(card))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
