"""Append-only, category-isolated accounting ledgers."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "sharpedge.accounting.v1"
ET = ZoneInfo("America/New_York")

CATEGORIES = (
    "activated_target_hits",
    "activated_failures",
    "unactivated_opportunities",
    "watch_observations",
    "opex_research",
)


class AccountingError(ValueError):
    """Raised on an invalid category or malformed entry."""


def _ledger_path(root: Path, category: str) -> Path:
    if category not in CATEGORIES:
        raise AccountingError(f"unknown accounting category: {category!r}")
    return Path(root) / "accounting" / f"{category}.jsonl"


def append_entry(
    root: Path,
    category: str,
    *,
    event_id: str,
    session_date: str,
    source_ref: str,
    summary: str,
    payload: dict[str, Any] | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one immutable accounting record to a single category ledger.

    ``source_ref`` points at the original, preserved receipt. This function
    never writes into any other category and never alters source receipts.
    """
    path = _ledger_path(root, category)
    stamp = (now or dt.datetime.now(ET)).astimezone(ET).isoformat()
    entry = {
        "schema": SCHEMA,
        "category": category,
        "event_id": event_id,
        "session_date": session_date,
        "source_ref": source_ref,
        "summary": summary,
        "recorded_at": stamp,
        "payload": payload or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def read_ledger(root: Path, category: str) -> list[dict[str, Any]]:
    path = _ledger_path(root, category)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def event_ids(root: Path, category: str) -> set[str]:
    return {entry.get("event_id") for entry in read_ledger(root, category)}


def summary(root: Path) -> dict[str, int]:
    return {category: len(read_ledger(root, category)) for category in CATEGORIES}
