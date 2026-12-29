#!/usr/bin/env python3
"""Generation settlement seam for SharpEdge observer artifacts (OBS-04/08).

Every canonical/observer artifact write goes through settle_artifact():
classify_write (writer boundary) -> WriterAuthority token (HMAC over
path+content, single-use) -> atomic_write_text -> settlement receipt
appended to outputs/settlement_receipts.jsonl. Resolvers verify the
generation manifest (verify_generation_manifest in agent_language_views)
and strict approval schema before returning permission-bearing objects.

The authority key lives in this module process-locally (single-operator
station); the boundary is cooperative + auditable, labeled as such.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from scripts.agents.agent_language_views import atomic_write_text
from scripts.agents.writer_authority import WriterAuthority, classify_write

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPTS_PATH = REPO_ROOT / "outputs" / "settlement_receipts.jsonl"
_AUTHORITY = WriterAuthority()


def authority() -> WriterAuthority:
    return _AUTHORITY


def settle_artifact(path: Path, text: str) -> dict[str, Any]:
    """Classify, tokenize, atomically write, and receipt one artifact."""
    kind = classify_write(path, REPO_ROOT)
    if kind == "forbidden":
        raise PermissionError(f"writer boundary: forbidden write target {path}")
    content = text.encode("utf-8")
    token = _AUTHORITY.issue(str(path), content)
    if not _AUTHORITY.verify(str(path), content, token):
        raise PermissionError(f"writer boundary: token verification failed for {path}")
    atomic_write_text(path, text)
    receipt = {
        "path": str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path),
        "kind": kind,
        "token_prefix": token[:12],
        "bytes": len(content),
    }
    RECEIPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RECEIPTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return receipt
