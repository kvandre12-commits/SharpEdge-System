"""Pure WATCH observation logic — independent of the activation spine."""

from __future__ import annotations

import datetime as dt
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "sharpedge.watch_observer.v1"
ET = ZoneInfo("America/New_York")
SIGNAL_MAX_AGE_MINUTES = 15
CONVICTION_FLOOR = 60
AUTHORITY = "none"


def _field(obj: Any, *path: str) -> Any:
    cur = obj
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _skip(reason: str) -> dict[str, Any]:
    return {"schema": SCHEMA, "state": "watch_skip", "reason": reason}


def signature(observation: dict[str, Any]) -> str:
    """One stable identity per emerging setup per session (dedup key).

    Deliberately excludes the exact conviction score so a single setup is not
    re-notified every time its score ticks by a point. The ledger still records
    the score of each firing.
    """
    return ":".join(
        [
            observation.get("session_date", ""),
            observation.get("state", ""),
            str(observation.get("setup_tag", "")),
            observation.get("direction", ""),
        ]
    )


def observe(
    signal: dict[str, Any] | None,
    now: dt.datetime,
    *,
    max_age_minutes: int = SIGNAL_MAX_AGE_MINUTES,
    conviction_floor: int = CONVICTION_FLOOR,
) -> dict[str, Any]:
    """Return an independent WATCH observation from one cockpit signal snapshot.

    Criteria are WATCH's own: a fresh, directional, actionable EMERGING setup at
    or above the conviction floor. The monolith ``trade_gate`` is NOT part of the
    criteria — it is captured as context only. Neither system gates the other.
    """
    if signal is None:
        return _skip("cockpit signal unavailable")
    try:
        stamp = dt.datetime.fromisoformat(str(signal.get("ts") or ""))
    except ValueError:
        return _skip("cockpit signal timestamp unparseable")
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=ET)
    age = (now.astimezone(ET) - stamp.astimezone(ET)).total_seconds() / 60.0
    if age < 0:
        return _skip(f"signal is future-dated ({age:.1f} min)")
    if age > max_age_minutes:
        return _skip(f"signal stale ({age:.1f} min > {max_age_minutes})")

    conv = _field(signal, "trade_permission", "setup_conviction")
    if not isinstance(conv, dict):
        return _skip("no setup_conviction in cockpit signal")
    tag = conv.get("setup_tag")
    score = conv.get("setup_conviction_score")
    gate = conv.get("setup_gate")
    bias = conv.get("bias")
    fresh = _field(conv, "fresh_setup_evidence", "status")

    if not (isinstance(tag, str) and tag.strip()):
        return _skip("no setup tag in cockpit signal")
    if not _num(score) or score < conviction_floor:
        return _skip(f"conviction below WATCH floor {conviction_floor}")
    if gate != "EMERGING":
        return _skip("setup gate is not EMERGING")
    if bias not in ("CALLS", "PUTS"):
        return _skip("setup bias is not directional")
    if str(fresh or "") not in ("fresh_actionable_setup", "ACTIONABLE"):
        return _skip("setup is not fresh/actionable")

    direction = "bull" if bias == "CALLS" else "bear"
    spot = signal.get("spot")
    vwap_value = signal.get("vwap")
    vs_vwap = signal.get("vs_vwap")
    observation = {
        "schema": SCHEMA,
        "authority": AUTHORITY,
        "research_only": True,
        "state": f"watch_emerging_{direction}",
        "reason": "independent emerging observation — WATCH, not a GO",
        "session_date": stamp.astimezone(ET).date().isoformat(),
        "direction": direction,
        "setup_tag": tag,
        "setup_conviction_score": score,
        "setup_bias": bias,
        "setup_detail": conv.get("reason"),
        "signal_ts": stamp.isoformat(),
        "observed_at": now.astimezone(ET).isoformat(),
        "signal_age_minutes": round(age, 2),
        "signal_spot": spot if _num(spot) else None,
        "signal_vwap": vwap_value if _num(vwap_value) else None,
        "signal_vs_vwap_pct": vs_vwap if _num(vs_vwap) else None,
        "monolith_context": {
            "trade_gate": _field(signal, "trade_permission", "trade_gate"),
            "trade_bias": _field(signal, "trade_permission", "bias"),
            "note": "context only — neither system gates the other",
        },
    }
    observation["signature"] = signature(observation)
    return observation
