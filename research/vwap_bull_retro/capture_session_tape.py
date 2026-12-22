#!/usr/bin/env python3
"""ISOLATED, read-only session tape capture for the VWAP-bull research lab.

Captures one trading session's full-resolution intraday tape (SPY, QQQ, SMH,
NVDA; 1-minute; premarket included) and archives it with timestamps, data
provenance, missing-data flags, and a SHA-256 receipt. Runs for EVERY session
it is invoked on — it makes no bull/bear judgement, so the accruing sample is
free of selection bias.

Isolation guarantees (verified by tests/test_isolation.py):
  * Does NOT import the activation spine or the production Discord webhook or any
    of its dependencies — the fetch is self-contained stdlib urllib.
  * Writes ONLY under research/vwap_bull_retro/tapes/. Never touches
    scripts/, outputs/, data/market_discord/, or any production state.
  * Sends nothing. No broker calls. No notifications.

The tape JSON is drop-in compatible with evaluate_ab.py and the existing
scripts/replay_trade_card_components.py fixture format.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = dt.timezone.utc
SYMBOLS = ("SPY", "QQQ", "SMH", "NVDA")
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
CAPTURER_VERSION = "vwap_bull_retro.capture.v1"
LAB_DIR = Path(__file__).resolve().parent
TAPES_DIR = LAB_DIR / "tapes"
# Provenance binding only — we READ this hash, we never write the spine.
SPINE_PATH = LAB_DIR.parents[1] / "scripts" / "monitor_trade_card_activation.py"
EXPECTED_SPINE_SHA256 = "352b87631905a8b9eb6a80669ea3638b1ce89c58e5857d6e2db85ee63479be7d"


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_symbol(symbol: str, timeout: int = 20) -> dict[str, Any]:
    """Self-contained 1-minute fetch. Returns rows + provenance or an error."""
    url = YAHOO_URL.format(symbol=symbol) + "?interval=1m&range=1d&includePrePost=true"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 SharpEdge-Research/1.0"})
    fetched_utc = dt.datetime.now(UTC)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:  # network is best-effort
        return {"symbol": symbol, "rows": [], "previous_close": 0.0,
                "error": f"{type(exc).__name__}: {exc}", "fetched_utc": fetched_utc.isoformat()}
    chart = payload.get("chart") or {}
    if chart.get("error") or not chart.get("result"):
        return {"symbol": symbol, "rows": [], "previous_close": 0.0,
                "error": f"yahoo_no_result: {chart.get('error')}", "fetched_utc": fetched_utc.isoformat()}
    result = chart["result"][0]
    quote = result["indicators"]["quote"][0]
    rows: list[dict[str, Any]] = []
    dropped = 0
    for stamp, high, low, close, volume in zip(
        result.get("timestamp") or [], quote.get("high") or [], quote.get("low") or [],
        quote.get("close") or [], quote.get("volume") or [],
    ):
        if close is None:
            dropped += 1
            continue
        rows.append({
            "time": dt.datetime.fromtimestamp(stamp, UTC).astimezone(ET).isoformat(),
            "high": float(high if high is not None else close),
            "low": float(low if low is not None else close),
            "close": float(close),
            "volume": float(volume or 0),
        })
    return {
        "symbol": symbol,
        "previous_close": float(result.get("meta", {}).get("chartPreviousClose") or 0),
        "rows": rows,
        "dropped_null_closes": dropped,
        "fetched_utc": fetched_utc.isoformat(),
        "error": None,
    }


def _missing_flags(symbol_payload: dict[str, Any], session: dt.date) -> dict[str, Any]:
    rows = symbol_payload.get("rows") or []
    if symbol_payload.get("error"):
        return {"ok": False, "reason": symbol_payload["error"], "rows": 0}
    times = [dt.datetime.fromisoformat(r["time"]) for r in rows]
    same_day = [t for t in times if t.date() == session]
    premarket = [t for t in same_day if t.time() < dt.time(9, 30)]
    regular = [t for t in same_day if dt.time(9, 30) <= t.time() <= dt.time(16, 0)]
    late = [t for t in regular if t.time() >= dt.time(15, 55)]
    return {
        "ok": bool(regular) and bool(late),
        "rows": len(rows),
        "rows_session_day": len(same_day),
        "has_premarket": bool(premarket),
        "regular_rows": len(regular),
        "reaches_close": bool(late),
        "dropped_null_closes": symbol_payload.get("dropped_null_closes", 0),
        "first": same_day[0].isoformat() if same_day else None,
        "last": same_day[-1].isoformat() if same_day else None,
    }


def capture(session: dt.date, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    now_utc = dt.datetime.now(UTC)
    symbols_out: dict[str, Any] = {}
    flags: dict[str, Any] = {}
    for symbol in SYMBOLS:
        payload = fetch_symbol(symbol)
        symbols_out[symbol] = {
            "symbol": symbol,
            "previous_close": payload["previous_close"],
            "rows": payload["rows"],
        }
        flags[symbol] = _missing_flags(payload, session)

    session_complete = all(flags[s]["ok"] for s in SYMBOLS)
    tape = {
        "schema": "sharpedge.market_tape_fixture.v1",
        "session": session.isoformat(),
        "source": "Yahoo chart v8 1m includePrePost=true, captured read-only for offline replay",
        "symbols": symbols_out,
        "provenance": {
            "capturer_version": CAPTURER_VERSION,
            "url_template": YAHOO_URL,
            "interval": "1m",
            "range": "1d",
            "include_prepost": True,
            "captured_utc": now_utc.isoformat(),
            "captured_et": now_utc.astimezone(ET).isoformat(),
            "spine_sha256_at_capture": _sha256_file(SPINE_PATH) if SPINE_PATH.exists() else None,
            "spine_frozen_ok": (_sha256_file(SPINE_PATH) == EXPECTED_SPINE_SHA256) if SPINE_PATH.exists() else None,
        },
        "missing_data_flags": {
            "session_complete": session_complete,
            "per_symbol": flags,
        },
    }

    tape_path = out_dir / f"{session.isoformat()}.tape.json"
    raw = (json.dumps(tape, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tape_path.write_bytes(raw)
    tape_sha = _sha256_bytes(raw)

    receipt = {
        "schema": "sharpedge.tape_receipt.v1",
        "session": session.isoformat(),
        "tape_file": tape_path.name,
        "tape_sha256": tape_sha,
        "tape_bytes": len(raw),
        "captured_utc": now_utc.isoformat(),
        "capturer_version": CAPTURER_VERSION,
        "session_complete": session_complete,
        "row_counts": {s: flags[s]["rows"] for s in SYMBOLS},
        "missing_data_flags": flags,
        "spine_sha256_at_capture": tape["provenance"]["spine_sha256_at_capture"],
        "spine_frozen_ok": tape["provenance"]["spine_frozen_ok"],
    }
    receipt_path = out_dir / f"{session.isoformat()}.receipt.json"
    receipt_raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    receipt_path.write_bytes(receipt_raw)

    # Append-only tamper-evidence manifest.
    manifest = out_dir / "MANIFEST.sha256"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write(f"{tape_sha}  {tape_path.name}\n")
        stream.write(f"{_sha256_bytes(receipt_raw)}  {receipt_path.name}\n")

    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", help="ISO session date (default: today ET)")
    ap.add_argument("--out-dir", default=str(TAPES_DIR))
    args = ap.parse_args()
    session = dt.date.fromisoformat(args.date) if args.date else dt.datetime.now(ET).date()
    receipt = capture(session, Path(args.out_dir))
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["session_complete"] else 0  # incomplete is recorded, not fatal


if __name__ == "__main__":
    raise SystemExit(main())
