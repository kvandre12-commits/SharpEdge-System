"""ALEXANDRIA — Universal Creative Library catalog (2026-12-26).

One SQLite catalog over content-addressed VSN payloads. Every entry
carries the mandated fields: visual representation, category/
subcategory/attributes, geometry/materials structure, source/license/
provenance, engine compatibility + import pathways, procedural
reconstruction possibilities, related assets, VSN references.

Classes (rigorous, never blended):
  reference   — look, don't take (license restricts or unknown)
  usable      — production-ready under its recorded license
  recipe      — procedural construction notes for the BoxMesh engine
  concept     — needs new capability (tag names the missing piece)

Storage: catalog DB at data/alexandria/catalog.db (gitignored payloads
live in the VSN backend; thumbnails + payloads referenced by se://).
Embeddings-free full-text via SQLite FTS5 over name/description/tags.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from .sharpedge_paths import data_dir

__all__ = ["init_db", "add_entry", "search", "get", "related", "stats", "CLASSES"]

CLASSES = ("reference", "usable", "recipe", "concept")
LICENSES = ("public_domain", "cc0", "cc_by", "cc_by_sa", "unknown", "proprietary_ref")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  category TEXT NOT NULL,
  subcategory TEXT DEFAULT '',
  description TEXT DEFAULT '',
  visual_ref TEXT DEFAULT '',          -- VSN handle of thumbnail/contact image
  vsn_ref TEXT DEFAULT '',              -- VSN handle of payload (if stored)
  geometry TEXT DEFAULT '',             -- dims/structure summary (JSON or prose)
  materials TEXT DEFAULT '',
  source_url TEXT DEFAULT '',
  source_name TEXT DEFAULT '',
  license TEXT DEFAULT 'unknown',
  attribution TEXT DEFAULT '',
  provenance TEXT DEFAULT '',
  restrictions TEXT DEFAULT '',
  engine_compat TEXT DEFAULT '',        -- e.g. 'boxmesh-native | gltf-import | needs-rotation'
  import_path TEXT DEFAULT '',          -- how it enters the engine today
  procedural_notes TEXT DEFAULT '',     -- recipe construction notes
  missing_capability TEXT DEFAULT '',   -- for concept class
  attributes TEXT DEFAULT '',           -- CSV tags for search
  related TEXT DEFAULT '',              -- comma ids
  created_at REAL, updated_at REAL
);
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
  title, description, category, subcategory, attributes,
  content='entries', content_rowid='rowid');
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
  INSERT INTO entries_fts(rowid, title, description, category, subcategory, attributes)
  VALUES (new.rowid, new.title, new.description, new.category, new.subcategory, new.attributes);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
  INSERT INTO entries_fts(entries_fts, rowid, title, description, category, subcategory, attributes)
  VALUES ('delete', old.rowid, old.title, old.description, old.category, old.subcategory, old.attributes);
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
  INSERT INTO entries_fts(entries_fts, rowid, title, description, category, subcategory, attributes)
  VALUES ('delete', old.rowid, old.title, old.description, old.category, old.subcategory, old.attributes);
  INSERT INTO entries_fts(rowid, title, description, category, subcategory, attributes)
  VALUES (new.rowid, new.title, new.description, new.category, new.subcategory, new.attributes);
END;
"""


def db_path() -> Path:
    d = data_dir() / "alexandria"
    d.mkdir(parents=True, exist_ok=True)
    return d / "catalog.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path()))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> Path:
    conn = _connect()
    conn.executescript(_SCHEMA)
    conn.commit()
    conn.close()
    return db_path()


def _slug(title: str) -> str:
    import re
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s[:60] or "entry"


def add_entry(entry: dict, *, replace: bool = False) -> str:
    """Insert (or replace) one catalog entry. Returns its id."""
    init_db()
    eid = entry.get("id") or _slug(entry.get("title", "entry"))
    cls = entry.get("cls", "reference")
    if cls not in CLASSES:
        raise ValueError(f"bad class {cls!r} (want {CLASSES})")
    lic = entry.get("license", "unknown")
    if lic not in LICENSES:
        raise ValueError(f"bad license {lic!r} (want {LICENSES})")
    if cls == "usable" and lic in ("unknown", "proprietary_ref"):
        raise ValueError("usable class requires a permissive recorded license "
                         "(public_domain/cc0/cc_by/cc_by_sa), never unknown/proprietary")
    now = time.time()
    row = {
        "id": eid, "title": entry.get("title", eid), "category": entry.get("category", ""),
        "subcategory": entry.get("subcategory", ""), "description": entry.get("description", ""),
        "visual_ref": entry.get("visual_ref", ""), "vsn_ref": entry.get("vsn_ref", ""),
        "geometry": entry.get("geometry", ""), "materials": entry.get("materials", ""),
        "source_url": entry.get("source_url", ""), "source_name": entry.get("source_name", ""),
        "license": lic, "attribution": entry.get("attribution", ""),
        "provenance": entry.get("provenance", ""), "restrictions": entry.get("restrictions", ""),
        "engine_compat": entry.get("engine_compat", ""), "import_path": entry.get("import_path", ""),
        "procedural_notes": entry.get("procedural_notes", ""),
        "missing_capability": entry.get("missing_capability", ""),
        "attributes": entry.get("attributes", ""), "related": entry.get("related", ""),
        "created_at": now, "updated_at": now,
    }
    # class rides in attributes-adjacent column via subcategory prefix? No:
    # store class in its own deterministic slot inside geometry JSON is ugly;
    # use a dedicated hidden column via ALTER-on-first-use is overkill — the
    # class is part of `attributes` contract: first tag `class:<name>`.
    tags = [t for t in row["attributes"].split(",") if t and not t.startswith("class:")]
    row["attributes"] = ",".join([f"class:{entry.get('cls','reference')}"] + tags)
    cols = list(row.keys())
    conn = _connect()
    # Federation columns (alexandria_federation) may exist alongside the
    # base schema; build the INSERT from the live column list so schema
    # evolution never breaks the positional-values contract.
    live = [r[1] for r in conn.execute("PRAGMA table_info(entries)")]
    vals = [row.get(c, "") for c in live]
    ph = ",".join("?" * len(live))
    if replace:
        conn.execute(f"INSERT OR REPLACE INTO entries ({','.join(live)}) VALUES ({ph})", vals)
    else:
        conn.execute(f"INSERT INTO entries ({','.join(live)}) VALUES ({ph})", vals)
    conn.commit()
    conn.close()
    return eid


def _row_to_dict(r: sqlite3.Row) -> dict:
    d = dict(r)
    cls = "reference"
    for t in (d.get("attributes") or "").split(","):
        if t.startswith("class:"):
            cls = t.split(":", 1)[1]
    d["cls"] = cls
    return d


def get(entry_id: str) -> dict | None:
    init_db()
    conn = _connect()
    r = conn.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
    conn.close()
    return _row_to_dict(r) if r else None


def search(query: str = "", *, category: str | None = None, cls: str | None = None,
           license: str | None = None, limit: int = 50) -> list[dict]:
    """FTS5 search over title/description/category/tags + structured filters."""
    init_db()
    conn = _connect()
    where, params = [], []
    if query:
        # FTS5 phrase-safe: quote tokens, OR-join for recall.
        toks = [t for t in query.replace('"', " ").split() if t]
        if toks:
            fts = " OR ".join(f'"{t}"*' for t in toks[:8])
            rows = conn.execute(
                "SELECT e.* FROM entries e JOIN entries_fts f ON f.rowid=e.rowid "
                f"WHERE entries_fts MATCH ? ORDER BY rank LIMIT ?",
                (fts, limit * 4)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM entries LIMIT ?", (limit * 4,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM entries LIMIT ?", (limit * 4,)).fetchall()
    out = []
    for r in rows:
        d = _row_to_dict(r)
        if category and category.lower() not in (d["category"] + "/" + d["subcategory"]).lower():
            continue
        if cls and d["cls"] != cls:
            continue
        if license and d["license"] != license:
            continue
        out.append(d)
        if len(out) >= limit:
            break
    conn.close()
    return out


def related(entry_id: str) -> list[dict]:
    e = get(entry_id)
    if not e:
        return []
    ids = [x.strip() for x in (e.get("related") or "").split(",") if x.strip()]
    return [r for r in (get(i) for i in ids) if r]


def stats() -> dict:
    init_db()
    conn = _connect()
    total = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    by_class: dict[str, int] = {}
    by_cat: dict[str, int] = {}
    for r in conn.execute("SELECT category, attributes FROM entries"):
        d = _row_to_dict(r)
        by_class[d["cls"]] = by_class.get(d["cls"], 0) + 1
        by_cat[d["category"]] = by_cat.get(d["category"], 0) + 1
    conn.close()
    return {"total": total, "by_class": by_class, "by_category": by_cat}
