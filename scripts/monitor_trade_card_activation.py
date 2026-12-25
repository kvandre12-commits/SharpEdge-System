#!/usr/bin/env python3
"""Notify the Android operator when today's conditional trade card activates.

Read-only market-data monitor. It never connects to a broker or submits orders.
The evaluator is intentionally conservative: two completed five-minute closes,
cross-market confirmation, and post-open timing are mandatory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from episode_ledger import record_and_settle
from outcome_first_targets import outcome_first_targets
from send_trade_card_to_discord import send as send_discord

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
SYMBOLS = ("SPY", "QQQ", "NVDA", "SMH")


def fetch_symbol(symbol: str, timeout: int = 15) -> dict[str, Any]:
    url = YAHOO_URL.format(symbol=symbol) + "?interval=1m&range=1d&includePrePost=true"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    rows = []
    for values in zip(
        result["timestamp"],
        quote["high"],
        quote["low"],
        quote["close"],
        quote["volume"],
    ):
        stamp, high, low, close, volume = values
        if close is None:
            continue
        rows.append(
            {
                "time": dt.datetime.fromtimestamp(stamp, dt.UTC).astimezone(ET),
                "high": float(high if high is not None else close),
                "low": float(low if low is not None else close),
                "close": float(close),
                "volume": float(volume or 0),
            }
        )
    return {
        "symbol": symbol,
        "previous_close": float(result["meta"].get("chartPreviousClose") or 0),
        "rows": rows,
    }


def five_minute_bars(rows: list[dict[str, Any]], now: dt.datetime) -> list[dict[str, Any]]:
    buckets: dict[dt.datetime, list[dict[str, Any]]] = {}
    for row in rows:
        stamp = row["time"].replace(minute=(row["time"].minute // 5) * 5, second=0, microsecond=0)
        buckets.setdefault(stamp, []).append(row)
    bars = []
    for stamp, group in sorted(buckets.items()):
        if stamp + dt.timedelta(minutes=5) > now:
            continue
        bars.append(
            {
                "time": stamp,
                "high": max(row["high"] for row in group),
                "low": min(row["low"] for row in group),
                "close": group[-1]["close"],
                "volume": sum(row["volume"] for row in group),
            }
        )
    return bars


def vwap(rows: list[dict[str, Any]]) -> float | None:
    volume = sum(row["volume"] for row in rows)
    if volume <= 0:
        return None
    return sum(row["close"] * row["volume"] for row in rows) / volume


def session_packet(source: dict[str, Any], now: dt.datetime) -> dict[str, Any]:
    rows = [row for row in source["rows"] if row["time"].date() == now.date()]
    premarket = [row for row in rows if dt.time(4, 0) <= row["time"].time() < dt.time(9, 30)]
    regular_rows = [row for row in rows if dt.time(9, 30) <= row["time"].time() <= dt.time(16, 0)]
    regular_5m = five_minute_bars(regular_rows, now)
    return {
        "symbol": source["symbol"],
        "previous_close": source["previous_close"],
        "last": rows[-1]["close"] if rows else None,
        "premarket_high": max((row["high"] for row in premarket), default=None),
        "premarket_low": min((row["low"] for row in premarket), default=None),
        "vwap": vwap([*premarket, *regular_rows]),
        "regular_5m": regular_5m,
        "session_low": min((row["low"] for row in rows), default=None),
    }


def above_vwap(packet: dict[str, Any]) -> bool:
    bars = packet["regular_5m"]
    value = packet["vwap"]
    return bool(value is not None and len(bars) >= 2 and all(bar["close"] > value for bar in bars[-2:]))


def below_vwap(packet: dict[str, Any]) -> bool:
    bars = packet["regular_5m"]
    value = packet["vwap"]
    return bool(value is not None and len(bars) >= 2 and all(bar["close"] < value for bar in bars[-2:]))


def evaluate(
    packets: dict[str, dict[str, Any]],
    now: dt.datetime,
    *,
    pdl: float,
    pdc: float,
    pdh: float,
    downside_intermediate: float,
) -> dict[str, Any]:
    spy = packets["SPY"]
    pm_high = spy["premarket_high"]
    pm_low = spy["premarket_low"]
    gate = max(value for value in (pm_high, pdl) if value is not None)
    base = {
        "checked_at": now.isoformat(),
        "spot": spy["last"],
        "premarket_high": pm_high,
        "premarket_low": pm_low,
        "vwap": spy["vwap"],
        "bull_gate": gate,
        "gap_target": pdc,
        "upper_target": pdh,
        "downside_intermediate": downside_intermediate,
    }
    if now.time() < dt.time(9, 40):
        return {**base, "state": "waiting", "reason": "waiting for two completed post-open five-minute bars"}
    bars = spy["regular_5m"]
    if len(bars) < 2 or spy["vwap"] is None:
        return {**base, "state": "waiting", "reason": "post-open bars or VWAP unavailable"}

    cross_bull = above_vwap(packets["QQQ"]) and above_vwap(packets["SMH"])
    nvda_bars = packets["NVDA"]["regular_5m"]
    nvda_stable = len(nvda_bars) >= 4 and nvda_bars[-1]["low"] > min(bar["low"] for bar in nvda_bars[-4:-1])
    spy_accepts_gate = all(bar["close"] > gate for bar in bars[-2:])
    if spy_accepts_gate and cross_bull and nvda_stable:
        if gate >= pdc or (spy["last"] or 0) >= pdc:
            return {
                **base,
                "state": "bull_completed_no_chase",
                "reason": "bull confirmation arrived after the gap objective was already reached",
                "evidence": ["two SPY closes above gate", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
            }
        # Outcome-first (2026-12-22): graded primary = 1R from the card's own
        # invalidation; gap/PDH stay as stretch context, never the grade.
        return {
            **base,
            "state": "bull_activated",
            "reason": "repair branch confirmed",
            "invalidation": gate,
            "targets": outcome_first_targets("bull", spy["last"], gate, [pdc, pdh]),
            "evidence": ["two SPY closes above gate", "QQQ/SMH above VWAP", "NVDA stopped making fresh lows"],
        }

    recent = bars[-6:]
    failed_vwap_reclaim = any(bar["high"] >= spy["vwap"] for bar in recent[:-2]) and below_vwap(spy)
    cross_bear = below_vwap(packets["QQQ"]) and below_vwap(packets["SMH"])
    if failed_vwap_reclaim and cross_bear:
        # Outcome-first (2026-12-22): graded primary = 1R from VWAP invalidation;
        # downside_intermediate/premarket low stay as stretch context only.
        targets = outcome_first_targets("bear", spy["last"], spy["vwap"], [downside_intermediate, pm_low])
        evidence = ["two SPY closes below VWAP", "failed VWAP reclaim", "QQQ/SMH below VWAP"]
        if (spy["last"] or 0) <= downside_intermediate:
            return {
                **base,
                "state": "bear_completed_no_chase",
                "reason": "bear confirmation observed after the first downside objective was already reached",
                "invalidation": spy["vwap"],
                "targets": targets,
                "evidence": evidence,
            }
        return {
            **base,
            "state": "bear_activated",
            "reason": "continuation branch confirmed after failed VWAP reclaim",
            "invalidation": spy["vwap"],
            "targets": targets,
            "evidence": evidence,
        }

    return {
        **base,
        "state": "waiting",
        "reason": "neither branch has full price and cross-market confirmation",
        "evidence": {
            "spy_accepts_gate": spy_accepts_gate,
            "cross_bull": cross_bull,
            "nvda_stable": nvda_stable,
            "failed_vwap_reclaim": failed_vwap_reclaim,
            "cross_bear": cross_bear,
        },
    }


def _invalidation_breach(spot: Any, direction: str, level: Any) -> bool:
    """Strict cross of the ORIGINAL pre-committed invalidation level (R2).

    Equal-to-level is not a loss (the thesis level still holds). Garbage or
    missing inputs never fire. This reports the activation's own committed
    level; it introduces no new strategy logic.
    """
    if isinstance(spot, bool) or isinstance(level, bool):
        return False
    if not isinstance(spot, (int, float)) or not isinstance(level, (int, float)):
        return False
    if direction == "bull":
        return float(spot) < float(level)
    if direction == "bear":
        return float(spot) > float(level)
    return False


def _stored_activation(state: dict[str, Any], direction: str) -> dict[str, Any] | None:
    """The pre-committed activation card for one direction, if ever notified."""
    activations = state.get("activations")
    if isinstance(activations, dict):
        card = activations.get(direction)
        if isinstance(card, dict) and card:
            return card
    last = state.get("last_notification")
    if isinstance(last, dict) and str(last.get("state") or "") == f"{direction}_activated":
        return last
    return None


def _invalidation_tap(card: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    """Build the one-time thesis-death card for an already-activated branch.

    Fires only when the matching activation was previously notified and its
    STORED invalidation level is crossed by current spot. The level is the
    activation's own pre-commitment, never recomputed. Returns None
    (silent) for never-activated branches or an already-tapped invalidation.
    """
    notified = set(state.get("notified_states") or [])
    for direction in ("bull", "bear"):
        tap_state = f"{direction}_invalidated"
        if tap_state in notified or f"{direction}_activated" not in notified:
            continue
        activation = _stored_activation(state, direction)
        if activation is None:
            continue
        level = activation.get("invalidation")
        if not _invalidation_breach(card.get("spot"), direction, level):
            continue
        tap = dict(card)
        tap.update(
            {
                "state": tap_state,
                "reason": "pre-committed invalidation crossed; thesis is dead",
                "invalidation": level,
                "targets": activation.get("targets") or [],
                "activation_checked_at": activation.get("checked_at"),
                "evidence": [
                    f"activation notified; stored invalidation {float(level):.2f} crossed",
                    "original pre-committed level reported; no new strategy logic",
                ],
            }
        )
        return tap
    return None


def _completion_tap(
    card: dict[str, Any], state: dict[str, Any], bars: list[dict[str, Any]] | None = None
) -> dict[str, Any] | None:
    """Build the one-time target-completion card from STORED activation tests.

    Regression fix (2026-12-14 spec, tests/test_completion_latch.py): the
    evaluator re-derives confirmation fresh each cycle, so by the time spot
    reached a stored target the window had expired and no completion card
    ever printed. This latch reads only the stored activation: fires when
    the matching *_activated was notified, *_completed_no_chase not yet
    notified, and spot (or a post-activation completed bar's extreme) has
    reached/crossed the stored target. Garbage in -> None out. It reports
    the activation's own pre-committed levels; it introduces no new
    strategy logic and never recomputes targets.
    """
    if not isinstance(card, dict) or not isinstance(state, dict):
        return None
    notified = set(state.get("notified_states") or [])
    spot = card.get("spot")
    if isinstance(spot, bool) or not isinstance(spot, (int, float)):
        return None
    for direction in ("bull", "bear"):
        done_state = f"{direction}_completed_no_chase"
        if done_state in notified or f"{direction}_activated" not in notified:
            continue
        activation = _stored_activation(state, direction)
        if activation is None:
            continue
        raw_targets = activation.get("targets")
        if not isinstance(raw_targets, list) or not raw_targets:
            continue
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in raw_targets):
            return None  # garbage targets: fail silent, never guess
        targets = [float(t) for t in raw_targets]
        activated_at = activation.get("checked_at")
        if not isinstance(activated_at, str):
            return None
        try:
            _activated_dt = dt.datetime.fromisoformat(activated_at.replace("Z", "+00:00"))
        except ValueError:
            return None
        primary = targets[0]
        spot_hit = float(spot) >= primary if direction == "bull" else float(spot) <= primary
        extreme = None
        wick_hit = False
        if isinstance(bars, list):
            for b in bars:
                if not isinstance(b, dict):
                    continue
                btime = b.get("time")
                if not isinstance(btime, dt.datetime):
                    continue
                try:
                    after = btime.astimezone(_activated_dt.tzinfo) > _activated_dt if _activated_dt.tzinfo else btime.replace(tzinfo=None) > _activated_dt
                except Exception:
                    continue
                if not after:
                    continue
                lo, hi = b.get("low"), b.get("high")
                if direction == "bear":
                    if isinstance(lo, (int, float)) and not isinstance(lo, bool):
                        extreme = float(lo) if extreme is None else min(extreme, float(lo))
                        wick_hit = wick_hit or float(lo) <= primary
                else:
                    if isinstance(hi, (int, float)) and not isinstance(hi, bool):
                        extreme = float(hi) if extreme is None else max(extreme, float(hi))
                        wick_hit = wick_hit or float(hi) >= primary
        if not (spot_hit or wick_hit):
            continue
        tap = dict(card)
        tap.update(
            {
                "state": done_state,
                "reason": "stored activation target reached; completion latch (no new strategy logic)",
                "invalidation": activation.get("invalidation"),
                "targets": targets,
                "activation_checked_at": activated_at,
                "post_activation_extreme": extreme,
                "evidence": [
                    f"activation notified; stored target {primary:.2f} reached",
                    "pre-committed levels reported; evaluator thresholds untouched",
                ],
            }
        )
        return tap
    return None


def notification_text(card: dict[str, Any]) -> tuple[str, str]:
    state = card["state"]
    spot = card.get("spot")
    if state == "bull_invalidated":
        return "SharpEdge BULL thesis INVALIDATED", f"SPY {spot:.2f} | gate {card['invalidation']:.2f} lost | operator decision required"
    if state == "bear_invalidated":
        return "SharpEdge BEAR thesis INVALIDATED", f"SPY {spot:.2f} | VWAP {card['invalidation']:.2f} reclaimed | operator decision required"
    if state == "bull_activated":
        targets = " → ".join(f"{value:.2f}" for value in card["targets"])
        return "SharpEdge BULL card activated", f"SPY {spot:.2f} | hold > {card['invalidation']:.2f} | targets {targets} | operator decision required"
    if state == "bear_activated":
        targets = " → ".join(f"{value:.2f}" for value in card["targets"])
        return "SharpEdge BEAR card activated", f"SPY {spot:.2f} | fail < {card['invalidation']:.2f} | targets {targets} | operator decision required"
    if state == "bear_completed_no_chase":
        _bt = " → ".join(f"{v:.2f}" for v in (card.get("targets") or []))
        return "SharpEdge downside TARGET HIT \u2014 still live", f"SPY {spot:.2f} | target {_bt} reached; no chase \u2014 not declared done, still live until invalidation or operator call"
    if state == "bull_completed_no_chase":
        _bt = " → ".join(f"{v:.2f}" for v in (card.get("targets") or []))
        return "SharpEdge upside TARGET HIT \u2014 still live", f"SPY {spot:.2f} | target {_bt} reached; no chase \u2014 not declared done, still live until invalidation or operator call"
    if state == "bear_completed_no_chase_unplanned":
        return "SharpEdge downside move \u2014 no plan was published", f"SPY {spot:.2f} | price reached the first downside objective, but SharpEdge never issued an activation. Retrospective note, NOT a completed trade. Human decides."
    if state == "bull_completed_no_chase_unplanned":
        return "SharpEdge upside move \u2014 no plan was published", f"SPY {spot:.2f} | price reached the objective, but SharpEdge never issued an activation. Retrospective note, NOT a completed trade. Human decides."
    return "SharpEdge status", f"SPY {spot if isinstance(spot, (int, float)) else '--'} | {state}"


def discord_text(card: dict[str, Any]) -> str:
    title, content = notification_text(card)
    evidence = card.get("evidence") or []
    if isinstance(evidence, list):
        evidence_text = "\n".join(f"- {item}" for item in evidence)
    else:
        evidence_text = "- conditional evidence packet available in local receipt"
    return (
        f" **{title}**\n"
        f"{content}\n\n"
        f"**Evidence**\n{evidence_text}\n\n"
        f"Checked: `{card.get('checked_at')}`\n"
        "**Read-only alert — no broker action was placed.**"
    )


def termux_notify(card: dict[str, Any], notification_id: int, *, prefix: str = "") -> None:
    title, content = notification_text(card)
    subprocess.run(
        [
            "termux-notification",
            "--id",
            str(notification_id),
            "--title",
            f"{prefix}{title}",
            "--content",
            content,
            "--priority",
            "high",
            "--sound",
            "--vibrate",
            "250,150,250",
        ],
        check=True,
    )


def _safe_discord_receipt(receipt: Any) -> dict[str, Any]:
    if isinstance(receipt, list):
        receipt = receipt[-1] if receipt else {}
    if not isinstance(receipt, dict):
        return {}
    return {
        key: receipt.get(key)
        for key in ("id", "channel_id", "timestamp", "webhook_id")
        if receipt.get(key) is not None
    }


def deliver(card: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.discord:
        try:
            receipt = send_discord(discord_text(card))
            return {"channel": "discord", "receipt": _safe_discord_receipt(receipt)}
        except Exception:
            termux_notify(card, args.notification_id, prefix="Discord fallback — ")
            return {"channel": "termux_fallback", "receipt": {}}
    termux_notify(card, args.notification_id)
    return {"channel": "termux", "receipt": {}}


def load_state(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"notified_states": []}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def run(args: argparse.Namespace) -> None:
    state_path = Path(args.state)
    output_path = Path(args.output)
    while True:
        now = dt.datetime.now(ET)
        if now.date() != dt.date.fromisoformat(args.date) or now.time() > dt.time(16, 5):
            break
        try:
            sources = {symbol: fetch_symbol(symbol) for symbol in SYMBOLS}
            packets = {symbol: session_packet(source, now) for symbol, source in sources.items()}
            card = evaluate(
                packets,
                now,
                pdl=args.pdl,
                pdc=args.pdc,
                pdh=args.pdh,
                downside_intermediate=args.downside_intermediate,
            )
            state = load_state(state_path)
            notified = set(state.get("notified_states") or [])
            # receipts-before-claims: a *_completed_no_chase card is only honest if the
            # matching *_activated actually fired first. With no prior activation on
            # record, "target completed" is hindsight, not a trade -- relabel it truthfully.
            if card["state"] in ("bear_completed_no_chase", "bull_completed_no_chase"):
                activation = card["state"].replace("completed_no_chase", "activated")
                if activation not in notified:
                    card = {
                        **card,
                        "state": card["state"] + "_unplanned",
                        "reason": "completion detected with no prior activation on record -- retrospective note, not a completed trade",
                    }
            write_json(output_path, card)
            episode_db = getattr(args, "episode_db", None)
            if episode_db and isinstance(card.get("spot"), (int, float)) and not isinstance(card.get("spot"), bool):
                try:
                    record_and_settle(episode_db, card, sources["SPY"]["rows"], now)
                except Exception as ledger_exc:
                    error_path = ROOT / "runtime_logs" / "episode_ledger_errors.jsonl"
                    error_path.parent.mkdir(parents=True, exist_ok=True)
                    with error_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"checked_at": now.isoformat(), "error": str(ledger_exc)}) + "\n")
            alert_states = {
                "bull_activated",
                "bear_activated",
                "bull_completed_no_chase",
                "bear_completed_no_chase",
                "bull_completed_no_chase_unplanned",
                "bear_completed_no_chase_unplanned",
                "bull_invalidated",
                "bear_invalidated",
            }
            # R2: thesis-death tap against the STORED activation level.
            # RLATCH: completion tap against STORED activation targets
            # (2026-12-14 regression: fresh-confirmation expiry swallowed
            # "done" prints). Notification-only: evaluator card unchanged;
            # invalidation tap takes precedence (death > completion).
            tap = _invalidation_tap(card, state)
            if tap is None:
                _spy_bars = (sources.get("SPY") or {}).get("rows") or []
                tap = _completion_tap(card, state, _spy_bars if isinstance(_spy_bars, list) else None)
            alert_card = tap if tap is not None else card
            if alert_card["state"] in alert_states and alert_card["state"] not in notified:
                delivery = deliver(alert_card, args)
                notified.add(alert_card["state"])
                activations = dict(state.get("activations") or {})
                if alert_card["state"].endswith("_activated"):
                    direction = alert_card["state"].split("_", 1)[0]
                    activations[direction] = alert_card
                write_json(
                    state_path,
                    {
                        "notified_states": sorted(notified),
                        "activations": activations,
                        "last_notification": alert_card,
                        "last_delivery": delivery,
                    },
                )
        except Exception as exc:
            write_json(output_path, {"state": "error", "checked_at": now.isoformat(), "reason": str(exc)})
        if args.once:
            break
        time.sleep(args.interval)


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--date", default="2026-12-04")
    out.add_argument("--pdl", type=float, default=736.75)
    out.add_argument("--pdc", type=float, default=738.86)
    out.add_argument("--pdh", type=float, default=741.32)
    out.add_argument("--downside-intermediate", type=float, default=732.50)
    out.add_argument("--interval", type=int, default=60)
    out.add_argument("--notification-id", type=int, default=12042026)
    out.add_argument("--discord", action="store_true")
    out.add_argument("--state", default="outputs/2026-12-04_trade_card_monitor_state.json")
    out.add_argument("--output", default="outputs/2026-12-04_trade_card_live.json")
    out.add_argument("--episode-db", default=str(ROOT / "data" / "spy_truth.db"))
    out.add_argument("--once", action="store_true")
    out.add_argument("--wake-lock", action="store_true")
    return out


def main() -> None:
    args = parser().parse_args()
    if args.wake_lock:
        subprocess.run(["termux-wake-lock"], check=False)
    try:
        run(args)
    finally:
        if args.wake_lock:
            subprocess.run(["termux-wake-unlock"], check=False)


if __name__ == "__main__":
    main()
