"""Capability commissions: concept-class gaps -> engineering coalition tasks.

When the Art Director selects a concept whose missing_capability blocks
production, the Librarian commissions the capability: a VCN job for the
implementing agent/worker queue + a catalog link from concept to the
commission record. Completed commissions flip the concept's engine_compat
and reclass it (concept -> recipe) with provenance — the library learns.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import alexandria as ax
from . import virtual_compute as vc
from .alexandria_federation import init_federation
from .sharpedge_paths import data_dir

COMMISSIONS = ("rotated-geometry", "hierarchical-transforms", "articulated-assemblies",
               "gltf-import", "edge-wear-shading", "soft-body", "sculpted-geometry")

# Capability -> substrings that match concept entries naming the gap.
ALIASES = {
    "rotated-geometry": ("rotation", "rotated"),
    "hierarchical-transforms": ("hierarch", "transform"),
    "articulated-assemblies": ("articulated", "joint"),
    "gltf-import": ("gltf", "import"),
    "edge-wear-shading": ("edge-wear", "edge_wear", "wear"),
    "soft-body": ("soft", "deform"),
    "sculpted-geometry": ("sculpt", "organic"),
}

STATE_FILE = "commissions.json"


def _state_path() -> Path:
    d = data_dir() / "alexandria"
    d.mkdir(parents=True, exist_ok=True)
    return d / STATE_FILE


def _load() -> dict:
    p = _state_path()
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return {}
    return {}


def _save(state: dict) -> None:
    _state_path().write_text(json.dumps(state, indent=2))


def commission(capability: str, entry_id: str, *, requester: str = "art-director") -> dict:
    """Open a capability commission linked from a concept entry."""
    if capability not in COMMISSIONS:
        raise ValueError(f"unknown capability {capability!r} (want {COMMISSIONS})")
    e = ax.get(entry_id)
    if e is None:
        raise ValueError(f"no catalog entry {entry_id}")
    state = _load()
    rec = state.get(capability)
    if rec and rec.get("status") in ("open", "in_progress"):
        return rec
    job_id = vc.submit_job(
        "research",
        payload={"tasks": [{"id": f"commission-{capability}",
                            "code": f"print('capability commission: {capability} for {entry_id}')"}]},
        title=f"CAPABILITY COMMISSION: {capability} (for {entry_id})",
        needs={})
    rec = {
        "capability": capability, "for_entry": entry_id, "requester": requester,
        "status": "open", "job_id": job_id, "commissioned_at": time.time(),
        "note": "implement as engine capability; on completion run complete()",
    }
    state[capability] = rec
    _save(state)
    return rec


def complete(capability: str, *, evidence: str) -> dict:
    """Mark a capability delivered; reclass linked concepts -> recipe."""
    state = _load()
    rec = state.get(capability)
    if not rec:
        raise ValueError(f"no commission for {capability}")
    rec.update({"status": "delivered", "completed_at": time.time(), "evidence": evidence})
    state[capability] = rec
    _save(state)
    # Reclassify the originating concept + peers naming this capability.
    init_federation()
    conn = ax._connect()
    promoted = []
    for row in conn.execute("SELECT * FROM entries").fetchall():
        d = ax._row_to_dict(row)
        miss = (d.get("missing_capability") or "") + " " + (d.get("engine_compat") or "")
        aliases = ALIASES.get(capability, (capability,))
        if d["cls"] == "concept" and any(a in miss.lower() for a in aliases):
            tags = [t for t in d["attributes"].split(",") if t and not t.startswith("class:")]
            tags.append("class:recipe")
            conn.execute(
                "UPDATE entries SET attributes=?, engine_compat='boxmesh-native(rotated)', "
                "missing_capability='', updated_at=? WHERE id=?",
                (",".join(tags), time.time(), d["id"]))
            promoted.append(d["id"])
    conn.commit()
    conn.close()
    return {"commission": rec, "promoted_entries": promoted}


def list_commissions() -> dict:
    return _load()
