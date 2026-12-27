"""QF5 per-field freshness & provenance ledger.

Every field in the re-underwritten package carries a ledger row:
value, kind (measure, never RV-for-IV), source, method, observed_at,
valid_until, freshness state as of the analysis date, and the sha256
of the evidence bytes it derives from. Missing != null != zero is
preserved end-to-end (GOVERNED lake classify_value semantics).

Freshness is evaluated against the session clock, not the wall clock:
a Sunday "as_of" still resolves to the Friday session close whose
publication date <= as_of.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .depgraph import NodeState

# Field kinds — kept strictly separated. RV is NEVER recorded as IV.
MEASURE = "measure"
IMPLIED_VOL = "implied_volatility"
REALIZED_VOL = "realized_volatility"
ASSUMPTION = "assumption"
GATE_ASSERTION = "gate_assertion"
FILING_FACT = "filing_fact"
EVENT_FACT = "event_fact"
CALENDAR_FACT = "calendar_fact"
NOT_DISCLOSED = "not_disclosed"


@dataclass
class LedgerRow:
    field_id: str
    subject: str                 # ticker / gate / document
    field: str                   # e.g. "close", "iv30", "range52_low"
    kind: str
    value: object = None         # None == MISSING (never silently 0/False)
    is_null: bool = False        # present-but-null, distinct from missing
    unit: str = ""
    source: str = ""
    method: str = ""
    observed_at: str = ""        # ISO date the datum describes
    published_at: str = ""       # ISO date it became public (PIT bound)
    valid_until: str = ""        # freshness horizon (ISO date)
    evidence_sha256: str = ""
    freshness: str = NodeState.VALID.value
    note: str = ""
    meta: dict = field(default_factory=dict)

    def classify(self) -> str:
        """Missing / null / zero / value — never conflated."""
        if self.value is None:
            return "null" if self.is_null else "missing"
        if isinstance(self, bool):
            return "value"
        try:
            if float(self.value) == 0.0:  # type: ignore[arg-type]
                return "zero"
        except (TypeError, ValueError):
            pass
        return "value"

    def evaluate_freshness(self, as_of: str) -> str:
        if self.value is None and not self.is_null:
            self.freshness = NodeState.MISSING.value
        elif self.valid_until and self.valid_until < as_of:
            self.freshness = NodeState.STALE.value
        else:
            self.freshness = NodeState.VALID.value
        return self.freshness

    def to_dict(self) -> dict:
        return {
            "field_id": self.field_id, "subject": self.subject,
            "field": self.field, "kind": self.kind, "value": self.value,
            "classification": self.classify(), "unit": self.unit,
            "source": self.source, "method": self.method,
            "observed_at": self.observed_at, "published_at": self.published_at,
            "valid_until": self.valid_until,
            "evidence_sha256": self.evidence_sha256,
            "freshness": self.freshness, "note": self.note, "meta": self.meta,
        }


class ProvenanceLedger:
    def __init__(self) -> None:
        self._rows: dict[str, LedgerRow] = {}

    def add(self, row: LedgerRow) -> LedgerRow:
        if row.field_id in self._rows:
            raise ValueError(f"duplicate field_id: {row.field_id}")
        self._rows[row.field_id] = row
        return row

    def get(self, field_id: str) -> LedgerRow:
        return self._rows[field_id]

    def rows(self) -> list[LedgerRow]:
        return [self._rows[k] for k in sorted(self._rows)]

    def by_kind(self, kind: str) -> list[LedgerRow]:
        return [r for r in self.rows() if r.kind == kind]

    def evaluate_all(self, as_of: str) -> dict:
        counts: dict[str, int] = {}
        for r in self._rows.values():
            r.evaluate_freshness(as_of)
            counts[r.freshness] = counts.get(r.freshness, 0) + 1
        return {"as_of": as_of, "fields": len(self._rows), "by_freshness": counts}

    def to_dict(self, as_of: str = "") -> dict:
        if as_of:
            self.evaluate_all(as_of)
        return {
            "schema": "qf5-provenance-ledger/1.0",
            "as_of": as_of,
            "summary": self.evaluate_all(as_of) if as_of else
                       {"fields": len(self._rows)},
            "rows": [r.to_dict() for r in self.rows()],
        }

    def canonical_hash(self) -> str:
        payload = json.dumps([r.to_dict() for r in self.rows()],
                             sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode()).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def next_session_validity(observed_session: str, *, trading_days: int = 5,
                          holidays: set[str] | None = None) -> str:
    """Freshness horizon: observed session + N trading days (weekday
    approximation; caller supplies exact holidays when known)."""
    holidays = holidays or set()
    d = date.fromisoformat(observed_session)
    added = 0
    while added < trading_days:
        d += timedelta(days=1)
        if d.weekday() < 5 and d.isoformat() not in holidays:
            added += 1
    return d.isoformat()
