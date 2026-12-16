"""Freeze guard: the canonical activation spine must match its recorded hash.

If this test fails, the established strategy's monitor was changed. That is only
acceptable as a deliberate, reviewed decision accompanied by regenerating
baselines/activation_spine_baseline.json. It must never drift silently (e.g. via
an additive feature leaking back into the spine).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "baselines" / "activation_spine_baseline.json"


def test_activation_spine_matches_frozen_hash():
    record = json.loads(BASELINE.read_text(encoding="utf-8"))
    spine = ROOT / record["path"]
    data = spine.read_bytes()
    assert len(data) == record["bytes"], "spine byte length drifted from baseline"
    assert hashlib.sha256(data).hexdigest() == record["sha256"], (
        "activation spine changed without regenerating the baseline hash — "
        "treat as a deliberate strategy change, not an accident"
    )
