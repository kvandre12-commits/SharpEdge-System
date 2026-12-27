"""QF5 -> Alexandria / governed-lake integration (mission req. 9).

Uses the vendored QF-IV lake (cockpit.quant_lake over the Alexandria
federation) UNMODIFIED. Every QF5 dataset is registered remote_only
first (metadata only), then materialized hash-verified through the
federation's staged-bytes path (QF-IV's own fallback: urllib hangs
on this host, curl bytes go through the same hash check + VSN
publish). The live SharpEdge-System catalog.db is NEVER opened for
writing unless the caller passes allow_live=True AND the safety
predicates hold (QF4 IDs present; consumed holdout untouched).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from . import sources as src


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lake_safety_snapshot(db_path: Path) -> dict:
    """Read-only inspection of the live catalog state (or sandbox)."""
    out = {"db": str(db_path), "exists": db_path.exists()}
    if not db_path.exists():
        return out
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        out["tables"] = sorted(tables)
        if "entries" in tables:
            out["alexandria_entries"] = con.execute(
                "SELECT COUNT(*) FROM entries").fetchone()[0]
        if "lake_datasets" in tables:
            rows = con.execute("SELECT id, consumed, residency "
                               "FROM lake_datasets ORDER BY id").fetchall()
            out["lake_datasets"] = [dict(r) for r in rows]
            consumed = [dict(r) for r in rows if r["consumed"] == 1]
            out["consumed_datasets"] = consumed
        else:
            out["lake_datasets"] = None
    finally:
        con.close()
    return out


def assert_live_write_safe(snapshot: dict, *, allow_live: bool) -> None:
    """Live-catalog write guard (revised after 2026-12-27 forensics).

    Finding: the live Alexandria catalog.db on this device holds the
    23 creative entries but NO lake tables — QF-IV's lake DB lived in
    the tree that ran PR #39/#40 and is not present here (their VSN
    archives ARE on the backend). So the honest live target is this
    catalog: init_lake creates lake_datasets here, QF-IV context rows
    are registered first (incl. the consumed freeze, catalog-only),
    then QF5 rows. The guard therefore requires: catalog exists,
    Alexandria entries present (this really is the Alexandria DB),
    and — if lake state already exists — the consumed holdout row
    exactly as QF-IV left it."""
    if not allow_live:
        return  # sandbox mode: caller pointed SHARPEDGE_HOME elsewhere
    if not snapshot.get("exists"):
        raise RuntimeError("live catalog.db missing — refusing (fail closed)")
    if not snapshot.get("alexandria_entries"):
        raise RuntimeError("no Alexandria entries — wrong catalog.db? "
                           "refusing (fail closed)")
    datasets = snapshot.get("lake_datasets")
    if datasets:  # lake state pre-exists: holdout must be intact
        consumed = snapshot.get("consumed_datasets") or []
        if not any(d["id"] == "spy-frozen-qf2-CONSUMED" for d in consumed):
            raise RuntimeError("consumed-holdout row missing/altered — "
                               "refusing live write (fail closed)")


def register_and_materialize(*, dataset_id: str, title: str, category: str,
                             symbol: str, raw: bytes, license_: str,
                             source_name: str, source_url: str,
                             fetch_method: str, terms_snapshot: str,
                             granularity: str, schema: dict,
                             coverage: tuple[str, str],
                             pit_note: str, universe_note: str = "",
                             consumed: int = 0, costs: dict | None = None) -> dict:
    """Register remote_only in the lake, bind hash, stage bytes through
    the federation into the VSN, mirror residency back into the lake
    row (dual-truth unified, QF-IV round-1 lesson). Returns a record
    suitable for the QF5 manifest."""
    from cockpit import alexandria as ax
    from cockpit import virtual_compute as vc
    from cockpit.alexandria_federation import register_remote, residency_of
    from cockpit.quant_lake import (get_dataset, init_lake, record_cost,
                                    record_revision, register_dataset)

    init_lake()
    sha = _sha(raw)
    register_dataset({
        "id": dataset_id, "title": title, "category": category,
        "symbol": symbol, "license": license_, "source_name": source_name,
        "source_url": source_url, "fetch_method": fetch_method,
        "terms_snapshot": terms_snapshot, "granularity": granularity,
        "schema_json": json.dumps(schema), "coverage_first": coverage[0],
        "coverage_last": coverage[1], "expected_sha256": sha,
        "expected_size": len(raw), "pit_available_from": pit_note,
        "universe_note": universe_note, "consumed": consumed,
    })
    record_revision(dataset_id, f"fetch {time.strftime('%Y-%m-%d')}",
                    sha256=sha, note=f"{len(raw)} bytes; {fetch_method}")
    for kind, (measured, note) in (costs or {}).items():
        record_cost(dataset_id, kind, float(measured), note)

    # federation twin (dual residency truth starts here)
    _cls = ("usable" if license_ in ("public_domain", "cc0", "cc_by", "cc_by_sa")
            else "reference")  # Alexandria doctrine: usable needs permissive license
    ax.add_entry({"id": dataset_id, "cls": _cls, "title": title,
                  "category": category, "license": license_,
                  "attribution": source_name, "source_url": source_url},
                 replace=True)
    register_remote(dataset_id, url=source_url, sha256=sha, size=len(raw))

    # staged-bytes materialization (QF-IV proven fallback on this host)
    tmpdir = ax.data_dir() / "alexandria" / "incoming"
    tmpdir.mkdir(parents=True, exist_ok=True)
    job = tmpdir / f"{dataset_id}-r{int(time.time())}"
    job.mkdir(parents=True, exist_ok=True)
    staged = job / f"{dataset_id}.bin"
    staged.write_bytes(raw)
    assert _sha(staged.read_bytes()) == sha, "staged bytes hash drift"
    # backend_store refuses to overwrite an existing archive name, and
    # QF-IV already minted e.g. job-alexandria-fred-vixcls-result on
    # this device (probed 2026-12-27). Timestamped suffix = unique VSN.
    _jobname = f"alexandria-{dataset_id}-{int(time.time())}"
    handle = vc._publish_result(job, _jobname)
    if not handle:
        # No VSN root configured (bare sandbox): stay HONESTLY
        # remote_only. Bytes remain at the staged path + raw dir;
        # residency is NOT upgraded. QF-IV doctrine: never fake it.
        return {
            "dataset_id": dataset_id, "sha256": sha, "bytes": len(raw),
            "residency": residency_of(dataset_id),
            "lake_residency": (get_dataset(dataset_id) or {}).get("residency"),
            "vsn_ref": "", "staged_path": str(staged),
            "method": "registered remote_only; VSN publish failed "
                      "(no configured root in this environment) — bytes "
                      f"retained at staged path; hash {sha[:12]}… recorded",
            "consumed": consumed,
        }
    con = ax._connect()
    con.execute("UPDATE entries SET residency='materialized', vsn_ref=?, "
                "updated_at=? WHERE id=?", (handle, time.time(), dataset_id))
    con.execute("UPDATE lake_datasets SET residency='materialized', "
                "vsn_ref=?, fetched_at=?, updated_at=? WHERE id=?",
                (handle, time.time(), time.time(), dataset_id))
    con.commit()
    con.close()
    record_cost(dataset_id, "storage", float(len(raw)),
                "materialized payload bytes (VSN-resident)")
    row = get_dataset(dataset_id)
    return {
        "dataset_id": dataset_id, "sha256": sha, "bytes": len(raw),
        "residency": residency_of(dataset_id),
        "lake_residency": (row or {}).get("residency"),
        "vsn_ref": handle, "staged_path": str(staged),
        "method": "staged-bytes (curl/yfinance bytes through federation "
                  "hash-check + VSN publish; urllib hangs on this host — QF-IV)",
        "consumed": consumed,
    }
