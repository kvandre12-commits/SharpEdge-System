#!/usr/bin/env python3
"""Pre-arm guard: verify today's trade-card levels are the REAL prior-session OHLC.

Why this exists
---------------
The activation spine reads four frozen levels (pdl/pdc/pdh/downside_intermediate)
from ``data/market_discord/<date>.json``. The dispatcher's date-guard only checks
that the card's ``date`` field equals today — it does NOT verify the numbers
inside are the correct prior-session OHLC. On 2026-12-16 a correctly-dated card
carried stale Dec-14 levels and armed the monitor on the wrong objective.

This guard closes that gap, read-only:
  * reads today's card levels,
  * finds the true prior-session SPY OHLC in data/spy_truth.db,
  * compares pdh=H, pdl=L, pdc=C,
  * posts a FRESH / STALE / UNVERIFIED verdict to Discord (existing webhook),
  * writes a receipt + append-only log.

Isolation: does NOT modify or import the activation spine. Reuses the existing
``scripts.send_trade_card_to_discord.send`` (imported, never modified). Writes
only under outputs/ and runtime_logs/. Never writes the card or the spine.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CARD_DIR = ROOT / "data" / "market_discord"
TRUTH_DB = ROOT / "data" / "spy_truth.db"
RECEIPT_DIR = ROOT / "outputs" / "levels_freshness"
LOG_PATH = ROOT / "runtime_logs" / "levels_freshness.jsonl"
TOLERANCE = 0.01  # dollars; card levels are derived from the same OHLC source
CHECKED = (("pdh", "high"), ("pdl", "low"), ("pdc", "close"))


def parse_now(value: str | None) -> dt.date:
    if value is None:
        return dt.datetime.now(ET).date()
    return dt.date.fromisoformat(value)


def prior_session_ohlc(db_path: Path, today: dt.date) -> dict[str, Any] | None:
    """True SPY OHLC for the most recent session strictly before ``today``."""
    if not db_path.is_file():
        return None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT date, open, high, low, close FROM bars_daily "
            "WHERE symbol='SPY' AND date < ? ORDER BY date DESC LIMIT 1",
            (today.isoformat(),),
        ).fetchone()
    finally:
        con.close()
    if not row:
        return None
    return {"date": row[0], "open": row[1], "high": row[2], "low": row[3], "close": row[4]}


def compare_levels(card: dict[str, Any], ohlc: dict[str, Any], tol: float = TOLERANCE) -> dict[str, Any]:
    """Pure comparison. Returns verdict + per-level detail. No I/O."""
    checks = []
    all_ok = True
    for card_key, ohlc_key in CHECKED:
        cv = card.get(card_key)
        ov = ohlc.get(ohlc_key)
        ok = isinstance(cv, (int, float)) and isinstance(ov, (int, float)) and abs(float(cv) - float(ov)) <= tol
        all_ok = all_ok and ok
        checks.append({
            "level": card_key, "ohlc": ohlc_key,
            "card_value": cv, "true_value": ov,
            "delta": (round(float(cv) - float(ov), 4) if isinstance(cv, (int, float)) and isinstance(ov, (int, float)) else None),
            "match": bool(ok),
        })
    return {"verdict": "FRESH" if all_ok else "STALE", "prior_session": ohlc["date"], "checks": checks}


def render(date: dt.date, result: dict[str, Any]) -> str:
    v = result["verdict"]
    icon = {"FRESH": "\u2705", "STALE": "\u26a0\ufe0f", "UNVERIFIED": "\u2753"}.get(v, "")
    lines = [f"**SharpEdge levels freshness \u2014 {date.isoformat()}**", ""]
    if v == "UNVERIFIED":
        lines.append(f"{icon} **UNVERIFIED** \u2014 {result.get('reason', 'no verified prior-session OHLC available')}")
        lines.append("Cannot confirm the monitor would arm on correct levels. Human check advised.")
        lines.append("_Read-only guard; activation spine untouched._")
        return "\n".join(lines)
    prior = result["prior_session"]
    headline = (
        f"{icon} **FRESH** \u2014 today's card matches the prior session ({prior})"
        if v == "FRESH"
        else f"{icon} **STALE** \u2014 card levels do NOT match the prior session ({prior})"
    )
    lines.append(headline)
    for c in result["checks"]:
        mark = "\u2713" if c["match"] else "\u2717"
        cv = f"{c['card_value']:.2f}" if isinstance(c["card_value"], (int, float)) else c["card_value"]
        tv = f"{c['true_value']:.2f}" if isinstance(c["true_value"], (int, float)) else c["true_value"]
        lines.append(f"{c['level'].upper()} {cv} {mark} {c['ohlc']} {tv}")
    if v == "STALE":
        lines.append("")
        lines.append("This would arm the monitor on the WRONG objective. Operator decision required before trusting today's card.")
    lines.append("")
    lines.append("_Source: data/spy_truth.db bars_daily (SPY). Read-only guard; activation spine untouched._")
    return "\n".join(lines)


def build_result(date: dt.date, *, card_dir: Path = CARD_DIR, db_path: Path = TRUTH_DB) -> dict[str, Any]:
    card_path = card_dir / f"{date.isoformat()}.json"
    if not card_path.is_file():
        return {"verdict": "UNVERIFIED", "reason": f"no card for {date.isoformat()}", "prior_session": None, "checks": []}
    card = json.loads(card_path.read_text(encoding="utf-8"))
    ohlc = prior_session_ohlc(db_path, date)
    if ohlc is None:
        return {"verdict": "UNVERIFIED", "reason": "no verified prior-session SPY OHLC in spy_truth.db",
                "prior_session": None, "checks": []}
    result = compare_levels(card, ohlc)
    result["card_file"] = card_path.name
    result["downside_intermediate"] = card.get("downside_intermediate")
    return result


def append_log(payload: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", help="ISO date (default today ET)")
    ap.add_argument("--card-dir", default=str(CARD_DIR), help="date-keyed card directory")
    ap.add_argument("--db", default=str(TRUTH_DB), help="read-only SPY truth database")
    ap.add_argument("--no-discord", action="store_true", help="compute + print, do not post")
    ap.add_argument("--force", action="store_true", help="post even if an identical verdict receipt already exists")
    args = ap.parse_args()

    date = parse_now(args.date)
    result = build_result(date, card_dir=Path(args.card_dir), db_path=Path(args.db))
    message = render(date, result)
    print(message)
    print("---")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))

    RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = RECEIPT_DIR / f"{date.isoformat()}.json"
    prior_same = False
    if receipt_path.is_file():
        try:
            prior = json.loads(receipt_path.read_text(encoding="utf-8"))
            prior_same = prior.get("result", {}).get("verdict") == result["verdict"] and bool(prior.get("discord"))
        except (OSError, ValueError):
            prior_same = False

    base = {"schema": "sharpedge.levels_freshness.v1", "date": date.isoformat(),
            "checked_at": dt.datetime.now(ET).isoformat(), "result": result}

    if args.no_discord:
        append_log({**base, "posted": False, "reason": "no_discord_flag"})
        return 0 if result["verdict"] in ("FRESH", "UNVERIFIED") else 2

    if prior_same and not args.force:
        append_log({**base, "posted": False, "reason": "deduped_same_verdict"})
        print("(already posted an identical verdict today; use --force to repost)")
        return 0 if result["verdict"] == "FRESH" else 2

    from scripts.send_trade_card_to_discord import send  # reused, never modified
    receipt = send(message)
    record = {**base, "posted": True, "discord": receipt}
    receipt_path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    append_log({**base, "posted": True})
    return 0 if result["verdict"] == "FRESH" else 2


if __name__ == "__main__":
    raise SystemExit(main())
