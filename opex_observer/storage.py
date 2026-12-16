"""Immutable evidence and isolated card output for the OPEX observer."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORBIDDEN_FILENAMES = {"signal.json", "trade_intent.json", "approval_decision.json"}


def canonical_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _assert_isolated(path: Path) -> None:
    if path.name in FORBIDDEN_FILENAMES:
        raise ValueError(f"OPEX observer may not write authority artifact {path.name}")
    if "opex_observer" not in path.parts:
        raise ValueError("OPEX observer writes must remain inside an opex_observer directory")


def write_immutable_raw(root: Path, received_stamp: str, payload: Any) -> tuple[Path, str]:
    """Create, never overwrite, a gzip-compressed raw source receipt."""
    digest = sha256_payload(payload)
    safe_stamp = received_stamp.replace(":", "").replace("+", "_")
    path = root / "opex_observer" / "raw" / f"{safe_stamp}_{digest[:12]}.json.gz"
    _assert_isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("xb") as raw_file,
        gzip.GzipFile(fileobj=raw_file, mode="wb", mtime=0) as compressed,
    ):
        compressed.write(canonical_json_bytes(payload))
    return path, digest


def write_immutable_json(root: Path, category: str, payload: Mapping[str, Any]) -> Path:
    """Create an immutable, content-addressed research artifact."""
    digest = sha256_payload(payload)
    observed_at = str(payload.get("observation", {}).get("observed_at", "unknown"))
    safe_stamp = observed_at.replace(":", "").replace("+", "_")
    path = root / "opex_observer" / category / f"{safe_stamp}_{digest[:12]}.json"
    _assert_isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return path


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def render_card(observation: Mapping[str, Any]) -> str:
    expiry = observation["expiration"]
    exposure = observation["exposure"]
    expiring = exposure["expiring"]
    share = exposure.get("expiring_share_of_window_gross")
    share_text = f"{share:.1%}" if share is not None else "unavailable"
    pin = exposure.get("candidate_pin")
    pin_text = f"${pin:g}" if pin is not None else "unavailable"
    signed = expiring.get("signed_gamma_oi_proxy")
    signed_text = f"{signed:,.2f}" if signed is not None else "unavailable"
    obs = observation["observation"]
    return "\n".join(
        [
            "STRUCTURAL EXPIRY OBSERVER — RESEARCH ONLY",
            "Authority: NONE | Cannot activate, gate, or modify a trade",
            f"Symbol: {observation['symbol']} | Spot: ${observation['market']['spot']:.2f}",
            f"Expiry: {expiry['date']} ({expiry['type']}) | {expiry['calendar_days_to_expiry']} calendar days",
            f"Candidate pin: {pin_text} | Expiring share of 35d gross proxy: {share_text}",
            f"Signed expiring GEX proxy: {signed_text}",
            f"OI represents session: {obs['oi_source_session']} | Observed: {obs['observed_at']}",
            f"Primary-study eligible: {str(obs['primary_study_eligible']).upper()} ({obs['eligibility_reason']})",
            f"Estimator: {observation['estimator']['version']} | Sign convention frozen",
            f"Primary outcome: {observation['primary_outcome']['status']}",
            "Warning: OI does not identify dealer direction; rolls require longitudinal evidence.",
        ]
    ) + "\n"


def atomic_write_text(path: Path, text: str) -> None:
    _assert_isolated(path)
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
