#!/usr/bin/env python3
"""Versioned, hash-pinned governance policy for SharpEdge observers (OBS-03).

Single source of truth for gate floors/TTLs. Consumers read the policy file,
verify its SHA-256 against the pinned expectation, and embed the hash in
their artifacts. Environment may only tighten values within policy bounds;
the floors here are enforced in code regardless of env.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

POLICY_PATH = Path(__file__).resolve().parents[2] / "governance" / "observer_policy.v1.json"


# Independently anchored digest (B4): recorded at settlement freeze.
# Consumers must compare against THIS constant, never against a hash of the
# current file alone — otherwise policy+overlay co-substitution passes.
PINNED_POLICY_SHA256 = "d56579e6d2d7734af51ebe08fe85249fb7ce1aa21d9fc467092d334b230cbcca"


def policy_sha256() -> str | None:
    if not POLICY_PATH.exists():
        return None
    return hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest()


def policy_matches_pin() -> bool:
    return policy_sha256() == PINNED_POLICY_SHA256


def load_policy() -> dict[str, Any]:
    if not POLICY_PATH.exists():
        return {}
    try:
        payload = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def policy_binding() -> dict[str, Any]:
    return {
        "policy_path": str(POLICY_PATH.relative_to(Path(__file__).resolve().parents[2]))
        if POLICY_PATH.exists()
        else str(POLICY_PATH),
        "policy_version": load_policy().get("version"),
        "policy_sha256": policy_sha256(),
    }
