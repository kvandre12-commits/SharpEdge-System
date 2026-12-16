"""Research ledger and dedup state for the WATCH observer (atomic, isolated)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_state(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"notified_signatures": []}
    return payload if isinstance(payload, dict) else {"notified_signatures": []}


def save_state(path: Path, state: dict[str, Any]) -> None:
    _atomic_write(Path(path), json.dumps(state, indent=2, sort_keys=True) + "\n")


def already_notified(state: dict[str, Any], signature: str) -> bool:
    return signature in set(state.get("notified_signatures") or [])


def record_notified(
    state: dict[str, Any],
    signature: str,
    observation: dict[str, Any],
    delivery: dict[str, Any],
) -> dict[str, Any]:
    signatures = sorted(set(state.get("notified_signatures") or []) | {signature})
    return {
        **state,
        "notified_signatures": signatures,
        "last_notification": observation,
        "last_delivery": delivery,
    }


def append_ledger(path: Path, entry: dict[str, Any]) -> None:
    """Append one immutable JSONL research record."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
