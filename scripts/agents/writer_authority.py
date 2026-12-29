#!/usr/bin/env python3
"""Enforceable writer boundary for SharpEdge observer artifacts (OBS-08).

Integrates the E1-proven TokenAuthority pattern (HMAC token bound to
content hash, broker-held key in E1 round 2) at the station's writer seam:
canonical artifact writes require a valid writer token issued by the
WriterAuthority; observer writes are confined to observer-owned paths.
The key is generated per-process for the canonical writer; verification is
available to readers via verify_artifact_token with the authority instance.
For this single-operator local station the boundary is cooperative +
auditable (see settlement matrix: MITIGATED, not kernel-enforced).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

# Paths relative to repo root that only canonical writers may settle.
CANONICAL_PATHS = {
    "outputs/approval_decision.json",
    "outputs/approval_decision.txt",
    "outputs/workflow_state.json",
    "outputs/workflow_state.txt",
    "outputs/execution_plan.json",
    "outputs/execution_plan.txt",
    "outputs/journal.json",
    "outputs/journal.txt",
    "outputs/agent_v1_decision.json",
    "outputs/agent_v1_decision.txt",
    "outputs/agent_controller_decision.json",
    "outputs/agent_controller_prompt.txt",
    "outputs/generation_manifest.json",
    "outputs/settlement_receipts.jsonl",
}
OBSERVER_PATHS = {
    "outputs/observer_drop.json",
    "outputs/observer_drop.txt",
    "outputs/morning_open_dashboard.json",
    "outputs/morning_open_dashboard.txt",
    "outputs/operator_brief.json",
    "outputs/operator_brief.txt",
    "outputs/operator_watchlist.json",
    "outputs/robinhood_beta_execution.json",
    "outputs/robinhood_beta_execution.txt",
    "outputs/operator_decision_card.json",
    "cockpit/operator_decision_card.html",
}


class WriterAuthority:
    """HMAC token authority (E1 TokenAuthority pattern, reused)."""

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)
        self._used: set[str] = set()

    def issue(self, path: str, content: bytes) -> str:
        digest = hashlib.sha256(content).hexdigest()
        msg = f"writer:{path}:{digest}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def verify(self, path: str, content: bytes, token: str) -> bool:
        if token in self._used:
            return False
        expect = self.issue(path, content)
        if not hmac.compare_digest(expect, token):
            return False
        self._used.add(token)
        return True


def classify_write(path: Path, repo_root: Path) -> str:
    """Return 'canonical', 'observer', or 'forbidden' for a write target."""
    try:
        rel = str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        rel = str(path)
    if rel in CANONICAL_PATHS:
        return "canonical"
    if rel in OBSERVER_PATHS:
        return "observer"
    return "forbidden"


def authority_key() -> bytes:
    """Cooperative-tier key source: env override, else local key file.

    Track B proved same-uid key isolation is cooperative-only on this host;
    broker-RAM custody is the enforced-tier path. This keeps issuance and
    verification consistent within the application boundary.
    """
    env_key = os.environ.get("SHARPEDGE_AUTHORITY_KEY")
    if env_key:
        return env_key.encode()
    key_file = Path(__file__).resolve().parents[2] / "outputs" / ".authority_key"
    if key_file.exists():
        if key_file.stat().st_mode & 0o077:
            raise RuntimeError("authority key file permissions too open (group/other access); require 0600")
        return key_file.read_bytes().strip()
    # No silent public trust root (Track C FAIL): fail closed.
    raise RuntimeError("authority key unavailable: set SHARPEDGE_AUTHORITY_KEY or provision outputs/.authority_key")


_MAC_EXCLUDED_KEYS = ("authority_mac", "authority_mac_alg", "resolution_source")


def _mac_canonical(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k not in _MAC_EXCLUDED_KEYS}


def sign_authority_payload(payload: dict) -> str:
    import json as _json
    canonical = _json.dumps(_mac_canonical(payload), sort_keys=True, separators=(",", ":"))
    return hmac.new(authority_key(), canonical.encode(), hashlib.sha256).hexdigest()


def verify_authority_payload(payload: dict, mac: object) -> bool:
    if not isinstance(mac, str) or not mac:
        return False
    try:
        authority_key()
    except RuntimeError:
        return False
    return hmac.compare_digest(sign_authority_payload(payload), mac)
