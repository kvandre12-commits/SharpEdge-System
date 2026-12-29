#!/usr/bin/env python3
"""Re-grade SharpEdge episode activations from raw 1-minute bars (read-only).

The live episode ledger settles opportunistically: ``settle_session`` only runs
when the trade-card monitor (or FOMC observer) invokes ``record_and_settle``
with fresh rows that day. Episodes whose session rows were never re-presented
stay ``tracking`` with null EOD returns forever — e.g. 2 of the 3
``bear_activated`` episodes in Dec 2026. Those are NOT missing market data;
they are missing settlement calls.

This tool is the honest fix: a READ-ONLY re-grader that

1. pulls the session's regular-hours 1-minute bars from Yahoo (the same feed
   family the monitor uses; ``includePrePost=false`` keeps it regular-hours),
2. recomputes 15m / 60m / EOD directional returns, MFE/MAE, and target vs
   invalidation race using *exactly* the ledger's formulas
   (``episode_ledger.settle_session`` semantics, re-implemented pure),
3. reconciles every recomputed field against the stored ``episode_outcomes``
   row and reports agreement / missing-settlement / disagreement per episode,
4. aggregates a "what is a GO worth" scorecard split by activation class:
   ``activated`` (true go) vs ``unplanned`` (target completed with no prior
   activation — hindsight, never a trade) vs ``completed_no_chase`` and FOMC.

Hard boundaries:
- Opens the ledger DB read-only (``mode=ro``). Writes NOTHING to the DB.
- Never connects to a broker, never changes any signal rule or gate.
- Rows after 16:00 ET on the queried day are excluded from forward grading;
  a session still in progress grades horizons only as far as bars exist and
  marks EOD unavailable instead of inventing a close.
- Feed-boundary note (found 2026-12-11): the live settler consumes
  ``includePrePost=true`` rows filtered to ``time <= 16:00``, which INCLUDES
  the 16:00 bar — Yahoo stamps that bar with the first extended-hours print.
  This regrader uses ``includePrePost=false`` (true regular session, last bar
  15:59). On 2026-12-09 FOMC evening settles, stored EOD/MAE/invalidation
  differ from the regrade by exactly that one 16:00 bar (e.g. episode #24:
  stored EOD -0.315% / invalidation hit vs regular-session -0.122% / no hit).
  Those rows reconcile as ``disagreement`` below; they are a feed-boundary
  artifact of the live settler, preserved here as a finding, not smoothed.
- The ledger's reference price and target/invalidation are taken as recorded
  at observation time. If the stored target/invalidation is NULL (older
  ``completed_no_chase`` / FOMC rows), the race fields grade as unavailable —
  only MFE/MAE and close-to-close returns are computable. The tool reports
  that honestly in ``race_unavailable_reason`` rather than reconstructing
  levels the system never stored.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import statistics
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "spy_truth.db"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

# Tolerance for float agreement between recomputed and stored ledger values.
TOL = 1e-6

# Activation classes. "activated" is the only true GO. Everything else that
# carries a direction is explicitly NOT a trade signal, and the scorecard
# keeps the classes separate so hindsight never inflates the GO statistic.
def activation_class(state: str) -> str:
    if state.endswith("_activated"):
        return "activated"
    if state.endswith("_unplanned"):
        return "unplanned"
    if "completed_no_chase" in state:
        return "completed_no_chase"
    if state.endswith("_acceptance") or state.endswith("initial_break"):
        return "acceptance"
    if state == "waiting":
        return "waiting"
    return "other"


# --------------------------------------------------------------------------- #
# Bar fetch + pure grading (mirrors episode_ledger.settle_session formulas)
# --------------------------------------------------------------------------- #
def fetch_session_bars(
    session_date: dt.date, *, symbol: str = "SPY", timeout: int = 25
) -> list[dict[str, Any]]:
    """Regular-hours 1m bars for one session, ET-stamped, sorted ascending."""
    start = int(dt.datetime.combine(session_date, dt.time(4, 0), tzinfo=ET).timestamp())
    end = int(dt.datetime.combine(session_date, dt.time(21, 0), tzinfo=ET).timestamp())
    url = (
        YAHOO_URL.format(symbol=symbol)
        + f"?interval=1m&period1={start}&period2={end}&includePrePost=false"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        payload = json.load(response)
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        raise ValueError(f"Yahoo returned no chart result for {symbol} {session_date}")
    quote = result[0]["indicators"]["quote"][0]
    stamps = result[0].get("timestamp") or []
    bars: list[dict[str, Any]] = []
    for ts, high, low, close, volume in zip(
        stamps, quote["high"], quote["low"], quote["close"], quote["volume"]
    ):
        if close is None:
            continue
        when = dt.datetime.fromtimestamp(ts, dt.UTC).astimezone(ET)
        if when.date() != session_date or not (
            dt.time(9, 30) <= when.time() <= dt.time(16, 0)
        ):
            continue
        bars.append(
            {
                "time": when,
                "open": float(close if quote["open"][0] is None else close),
                "high": float(close if high is None else high),
                "low": float(close if low is None else low),
                "close": float(close),
                "volume": float(volume or 0),
            }
        )
    bars.sort(key=lambda b: b["time"])
    return bars


def _parse(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _pct(close: float | None, reference: float) -> float | None:
    return None if close is None else (close / reference - 1.0) * 100.0


def _directional(value: float | None, direction: str) -> float | None:
    if value is None or direction == "neutral":
        return None
    return value if direction == "bull" else -value


def grade_episode(episode: dict[str, Any], bars: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute one episode's forward grading from session bars.

    Mirrors ``episode_ledger.settle_session``: future bars are those at/after
    ``observed_at``; 15m/60m use the close at-or-before the horizon (requiring
    bars to actually reach the horizon, same as the ledger); EOD uses the
    last regular bar once the session has run to >=15:59.
    """
    observed = _parse(str(episode["observed_at"]))
    reference = float(episode["reference_price"])
    direction = str(episode["direction"])
    future = [b for b in bars if b["time"] >= observed]

    def close_at(horizon: dt.datetime) -> float | None:
        if not future or future[-1]["time"] < horizon:
            return None
        eligible = [b for b in future if b["time"] <= horizon]
        return float(eligible[-1]["close"]) if eligible else None

    raw_15 = _pct(close_at(observed + dt.timedelta(minutes=15)), reference)
    raw_60 = _pct(close_at(observed + dt.timedelta(minutes=60)), reference)
    session_complete = bool(bars) and bars[-1]["time"].time() >= dt.time(15, 59)
    raw_eod = _pct(float(future[-1]["close"]), reference) if future and session_complete else None

    highest = max(float(b["high"]) for b in future) if future else None
    lowest = min(float(b["low"]) for b in future) if future else None
    if direction == "bull" and highest is not None:
        mfe, mae = (highest / reference - 1) * 100, (lowest / reference - 1) * 100
    elif direction == "bear" and lowest is not None:
        mfe = (reference - lowest) / reference * 100
        mae = (reference - highest) / reference * 100
    else:
        mfe = mae = None

    target = episode.get("target_price")
    invalidation = episode.get("invalidation_price")
    target_at = invalidation_at = None
    race_reason = None
    if direction == "neutral":
        race_reason = "neutral direction; no race defined"
    elif not future:
        race_reason = "no bars at/after observed_at"
    else:
        if target is None and invalidation is None:
            race_reason = "target and invalidation both NULL in ledger row"
        elif target is None:
            race_reason = "target_price NULL in ledger row (invalidation only)"
        elif invalidation is None:
            race_reason = "invalidation_price NULL in ledger row (target only)"
        for bar in future:
            if target_at is None and target is not None:
                hit = bar["high"] >= target if direction == "bull" else bar["low"] <= target
                if hit:
                    target_at = bar["time"]
            if invalidation_at is None and invalidation is not None:
                hit = bar["low"] <= invalidation if direction == "bull" else bar["high"] >= invalidation
                if hit:
                    invalidation_at = bar["time"]

    first_hit = None
    if target_at or invalidation_at:
        if target_at and invalidation_at and target_at == invalidation_at:
            first_hit = "ambiguous_same_bar"
        elif invalidation_at and (not target_at or invalidation_at < target_at):
            first_hit = "invalidation"
        else:
            first_hit = "target"

    return {
        "episode_id": episode["episode_id"],
        "session_date": episode["session_date"],
        "setup_type": episode["setup_type"],
        "state": episode["state"],
        "direction": direction,
        "activation_class": activation_class(str(episode["state"])),
        "observed_at": str(episode["observed_at"]),
        "reference_price": reference,
        "target_price": target,
        "invalidation_price": invalidation,
        "bars_after": len(future),
        "session_complete": session_complete,
        "return_15m_pct": raw_15,
        "return_60m_pct": raw_60,
        "return_eod_pct": raw_eod,
        "directional_return_15m_pct": _directional(raw_15, direction),
        "directional_return_60m_pct": _directional(raw_60, direction),
        "directional_return_eod_pct": _directional(raw_eod, direction),
        "mfe_pct": mfe,
        "mae_pct": mae,
        "target_hit": int(target_at is not None),
        "invalidation_hit": int(invalidation_at is not None),
        "first_hit": first_hit,
        "race_unavailable_reason": race_reason,
    }


# --------------------------------------------------------------------------- #
# Reconciliation against stored ledger outcomes
# --------------------------------------------------------------------------- #
_COMPARE_FIELDS = (
    "directional_return_15m_pct",
    "directional_return_60m_pct",
    "directional_return_eod_pct",
    "mfe_pct",
    "mae_pct",
)
_BOOL_FIELDS = ("target_hit", "invalidation_hit")


def reconcile(regraded: dict[str, Any], stored: dict[str, Any] | None) -> dict[str, Any]:
    """Classify one episode: agree / missing_settlement / disagreement / no stored row."""
    if stored is None:
        return {"status": "no_stored_outcome", "diffs": {}}
    diffs: dict[str, Any] = {}
    for field in _COMPARE_FIELDS:
        mine, theirs = regraded.get(field), stored.get(field)
        if mine is None and theirs is None:
            continue
        if (mine is None) != (theirs is None) or (
            mine is not None and theirs is not None and abs(float(mine) - float(theirs)) > TOL
        ):
            diffs[field] = {"regraded": mine, "stored": theirs}
    for field in _BOOL_FIELDS:
        if int(regraded.get(field) or 0) != int(stored.get(field) or 0):
            diffs[field] = {"regraded": regraded.get(field), "stored": stored.get(field)}
    if regraded.get("first_hit") != stored.get("first_hit"):
        diffs["first_hit"] = {
            "regraded": regraded.get("first_hit"),
            "stored": stored.get("first_hit"),
        }
    if diffs:
        # A stored row that is still marked tracking with null horizons is a
        # settlement that simply never ran for the full session, not a wrong
        # number. Name it precisely so the audit never calls it disagreement.
        stored_status = str(stored.get("status") or "")
        if stored_status != "settled":
            return {"status": "missing_settlement", "diffs": diffs}
        return {"status": "disagreement", "diffs": diffs}
    return {"status": "agree", "diffs": {}}


# --------------------------------------------------------------------------- #
# Aggregation — what is a GO worth, per activation class
# --------------------------------------------------------------------------- #
def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "positive": 0}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "positive": sum(1 for v in values if v > 0),
    }


def _class_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def col(field: str) -> list[float]:
        return [float(r[field]) for r in rows if r.get(field) is not None]

    first_hits = Counter(r["first_hit"] for r in rows if r.get("first_hit"))
    return {
        "episodes": len(rows),
        "directional_15m": _stats(col("directional_return_15m_pct")),
        "directional_60m": _stats(col("directional_return_60m_pct")),
        "directional_eod": _stats(col("directional_return_eod_pct")),
        "mfe": _stats(col("mfe_pct")),
        "mae": _stats(col("mae_pct")),
        "first_hit_target": first_hits.get("target", 0),
        "first_hit_invalidation": first_hits.get("invalidation", 0),
        "first_hit_ambiguous": first_hits.get("ambiguous_same_bar", 0),
        "first_hit_none": sum(1 for r in rows if not r.get("first_hit")),
    }


def build_report(
    db_path: str | Path,
    *,
    since: str | None = None,
    symbol: str = "SPY",
    fetcher=fetch_session_bars,
) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    where = "WHERE e.symbol=? AND e.direction!='neutral'"
    params: list[Any] = [symbol]
    if since:
        where += " AND e.session_date>=?"
        params.append(since)
    episodes = [
        dict(r)
        for r in con.execute(
            f"SELECT * FROM signal_episodes e {where} ORDER BY e.session_date, e.observed_at",
            params,
        )
    ]
    stored = {
        int(r["episode_id"]): dict(r)
        for r in con.execute("SELECT * FROM episode_outcomes")
    }
    con.close()

    bars_by_date: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        day = ep["session_date"]
        if day not in bars_by_date:
            bars_by_date[day] = fetcher(dt.date.fromisoformat(day), symbol=symbol)

    graded: list[dict[str, Any]] = []
    for ep in episodes:
        g = grade_episode(ep, bars_by_date[ep["session_date"]])
        rec = reconcile(g, stored.get(int(ep["episode_id"])))
        g["reconciliation"] = rec["status"]
        g["reconciliation_diffs"] = rec["diffs"]
        graded.append(g)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in graded:
        by_class[g["activation_class"]].append(g)

    recon_counts = Counter(g["reconciliation"] for g in graded)
    return {
        "schema": "sharpedge.episode_regrade.v1",
        "generated_at": dt.datetime.now(ET).isoformat(),
        "symbol": symbol,
        "since": since,
        "method": (
            "Read-only recompute from Yahoo regular-hours 1m bars using "
            "episode_ledger.settle_session formulas; reconciled field-by-field "
            "against stored episode_outcomes. DB opened mode=ro; no writes."
        ),
        "episodes_graded": len(graded),
        "sessions": {d: len(b) for d, b in sorted(bars_by_date.items())},
        "reconciliation": dict(recon_counts),
        "by_activation_class": {
            cls: _class_block(rows) for cls, rows in sorted(by_class.items())
        },
        "episodes": graded,
        "sample_warning": (
            "Descriptive only. Classes are tiny and non-independent (same "
            "sessions, overlapping windows). Do not size, loosen, or override "
            "any gate from this report alone."
        ),
    }


def render_text(report: dict[str, Any]) -> str:
    lines = [
        f"SharpEdge episode RE-GRADE — {report['symbol']}"
        + (f" since {report['since']}" if report.get("since") else ""),
        f"Generated: {report['generated_at']} | episodes: {report['episodes_graded']}",
        f"Reconciliation vs ledger: {report['reconciliation']}",
        f"Bars per session: {report['sessions']}",
        "",
        "What is a GO worth (directional returns, activated = true GO only):",
    ]
    for cls, block in report["by_activation_class"].items():
        d15, d60, deod = block["directional_15m"], block["directional_60m"], block["directional_eod"]
        lines.append(
            f"- {cls}: n={block['episodes']} | "
            f"15m mean={d15['mean']}% pos={d15['positive']}/{d15['n']} | "
            f"60m mean={d60['mean']}% pos={d60['positive']}/{d60['n']} | "
            f"EOD mean={deod['mean']}% pos={deod['positive']}/{deod['n']} | "
            f"MFE avg={block['mfe']['mean']}% max={block['mfe']['max']}% | "
            f"first-hit target={block['first_hit_target']} inv={block['first_hit_invalidation']} "
            f"ambig={block['first_hit_ambiguous']} none={block['first_hit_none']}"
        )
    lines.append("")
    lines.append("Per-episode detail:")
    for g in report["episodes"]:
        lines.append(
            f"- #{g['episode_id']} {g['session_date']} {g['state']} [{g['activation_class']}] "
            f"ref={g['reference_price']:.2f} dir15={g['directional_return_15m_pct']} "
            f"dir60={g['directional_return_60m_pct']} dirEOD={g['directional_return_eod_pct']} "
            f"MFE={g['mfe_pct']} MAE={g['mae_pct']} first={g['first_hit']} "
            f"recon={g['reconciliation']}"
            + (f" ({g['race_unavailable_reason']})" if g.get("race_unavailable_reason") else "")
        )
    lines.append(report["sample_warning"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--since", help="inclusive YYYY-MM-DD lower bound")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--json", action="store_true", help="emit full JSON report")
    parser.add_argument("--output", help="also write the JSON report to this path")
    args = parser.parse_args()
    try:
        report = build_report(
            args.db, since=args.since, symbol=args.symbol.upper()
        )
    except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
        parser.error(f"regrade unavailable: {exc}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, default=str) if args.json else render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
