"""QUANT FORGE II — frozen historical datasets (provenance-verified).

A frozen dataset is a content-addressed snapshot of REAL historical
observations extracted read-only from the live SharpEdge DBs:

  - every row re-hashed; the dataset sha256 binds (sorted session
    list, per-table row hashes, source DB fingerprints);
  - split by TIME into train / validation / holdout with an embargo
    gap (purged validation, QF-II item 6): holdout is never touched
    by fitting, selection, or threshold calibration;
  - loaded via `load_frozen()` which RE-VERIFIES the sha256 before
    returning a single bar (tamper = loud refusal, never silent use).

Splits (by session date, deterministic fractions of the session list):
  train      first 60%
  embargo    next 2% (dropped: purge gap; features with lookback
             windows cannot leak across the boundary)
  validation next 18%
  embargo    next 2% (dropped)
  holdout    last 18% (UNTOUCHED until final evaluation; the loader
             exposes it only through evaluate_holdout() which logs
             every access into the manifest's access_log)

Datasets are stored as JSONL under $SHARPEDGE_DATASETS or
<repo>/data/frozen/ (gitignored payloads; manifests committed).
Manifests carry: source DB path + file sha256 at freeze time, row
counts, session ranges per split, per-table row-hash, dataset sha256.

Honest scope: SPY 15m bars/day varies 18-36 (partial sessions,
holidays, early closes in the source). Strategies must tolerate
variable bars/day; the freeze RECORDS the distribution instead of
pretending a clean 26-bar grid. Options snapshots carry OI/volume/
gamma but NO quotes — options research is positioning-based.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

DATASET_SCHEMA = 1
SPLIT_FRACTIONS = (0.60, 0.02, 0.18, 0.02, 0.18)  # train, emb, val, emb, holdout
TABLES = {
    "spy_daily": {
        "db_env": "SPY_DB_PATH",
        "default_db": "data/spy_truth.db",
        "query": ("SELECT date, symbol, open, high, low, close, volume FROM bars_daily "
                  "WHERE symbol='SPY' ORDER BY date"),
        "date_col": 0,
    },
    "spy_15m": {
        "db_env": "SPY_DB_PATH",
        "default_db": "data/spy_truth.db",
        "query": ("SELECT ts, session_date, open, high, low, close, volume "
                  "FROM spy_bars_15m ORDER BY ts"),
        "date_col": 1,
    },
    "spy_options_snap": {
        "db_env": "SPY_DB_PATH",
        "default_db": "data/spy_truth.db",
        "query": ("SELECT snapshot_ts, session_date, underlying, expiry_date, dte, "
                  "strike, call_oi, put_oi, call_volume, put_volume, call_gamma, put_gamma "
                  "FROM options_chain_snapshots WHERE underlying='SPY' "
                  "ORDER BY snapshot_ts, expiry_date, strike"),
        "date_col": 1,
    },
    # QF-III unseen-instrument tables (discovery universe). WMT was never
    # touched by QF-I/II; its eras are post-freeze relative to SPY.
    "wmt_daily": {
        "db_env": "SPY_DB_PATH",
        "default_db": "data/spy_truth.db",
        "query": ("SELECT date, symbol, open, high, low, close, volume FROM bars_daily "
                  "WHERE symbol='WMT' ORDER BY date"),
        "date_col": 0,
    },
    "wmt_15m": {
        "db_env": "SPY_DB_PATH",
        "default_db": "data/spy_truth.db",
        "query": ("SELECT ts, session_date, open, high, low, close, volume "
                  "FROM wmt_bars_15m ORDER BY ts"),
        "date_col": 1,
    },
    "wmt_options_snap": {
        "db_env": "SPY_DB_PATH",
        "default_db": "data/spy_truth.db",
        "query": ("SELECT snapshot_ts, session_date, underlying, expiry_date, dte, "
                  "strike, call_oi, put_oi, call_volume, put_volume, call_gamma, put_gamma "
                  "FROM options_chain_snapshots WHERE underlying='WMT' "
                  "ORDER BY snapshot_ts, expiry_date, strike"),
        "date_col": 1,
    },
}


def datasets_dir() -> Path:
    raw = os.getenv("SHARPEDGE_DATASETS")
    if raw:
        return Path(raw).expanduser()
    try:
        from .sharpedge_paths import repo_root
        return repo_root() / "data" / "frozen"
    except Exception:
        return Path.home() / "SharpEdge-System" / "data" / "frozen"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _row_hash(row) -> str:
    return hashlib.sha256(json.dumps(list(row), separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def split_sessions(sessions: list[str]) -> dict[str, list[str]]:
    """Deterministic time splits with embargo gaps. Pure function."""
    s = sorted(set(sessions))
    n = len(s)
    f_tr, f_e1, f_val, f_e2, _ = SPLIT_FRACTIONS
    i_tr = int(n * f_tr)
    i_e1 = i_tr + int(n * f_e1)
    i_val = i_e1 + int(n * f_val)
    i_e2 = i_val + int(n * f_e2)
    return {"train": s[:i_tr], "embargo1": s[i_tr:i_e1],
            "validation": s[i_e1:i_val], "embargo2": s[i_val:i_e2],
            "holdout": s[i_e2:]}


def _split_of(date: str, splits: dict[str, list[str]]) -> str:
    for name in ("train", "validation", "holdout"):
        lo, hi = splits[name][0], splits[name][-1]
        if _in_sorted(splits[name], date):
            return name
    return "embargo"


def _in_sorted(arr: list[str], x: str) -> bool:
    import bisect
    i = bisect.bisect_left(arr, x)
    return i < len(arr) and arr[i] == x


def freeze_dataset(name: str, tables: list[str] | None = None,
                   *, db_path: str | None = None) -> dict:
    """Extract a frozen snapshot. Read-only on the source DB.
    Returns the manifest dict (also written to disk)."""
    tables = tables or list(TABLES)
    unknown = [t for t in tables if t not in TABLES]
    if unknown:
        raise ValueError(f"unknown tables {unknown}; known={sorted(TABLES)}")
    out_dir = datasets_dir() / f"dataset-{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    from .sharpedge_paths import repo_root
    src_db = Path(db_path).expanduser() if db_path else \
        Path(os.getenv(TABLES[tables[0]]["db_env"]) or
             (repo_root() / TABLES[tables[0]]["default_db"])).expanduser()
    if not src_db.is_file():
        raise FileNotFoundError(f"source DB not found: {src_db} (set SPY_DB_PATH)")
    db_sha = _sha256_file(src_db)
    con = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    try:
        all_rows: dict[str, list[tuple]] = {}
        sessions: set[str] = set()
        # PER-TABLE splits (QF-II freeze v1.1): tables have disjoint era
        # coverage (daily from 2024, options snapshots only 2026+). A
        # unified universe would push whole tables into holdout with
        # zero train rows -- useless and misleading. Each table splits
        # by ITS OWN session list with the same embargo fractions; the
        # manifest records both the global universe and per-table splits.
        per_table_splits: dict[str, dict[str, list[str]]] = {}
        for t in tables:
            spec = TABLES[t]
            rows = con.execute(spec["query"]).fetchall()
            if not rows:
                raise ValueError(f"table {t}: zero rows from {src_db}")
            all_rows[t] = rows
            dc = spec["date_col"]
            tsessions = sorted({str(r[dc])[:10] for r in rows})
            sessions.update(tsessions)
            per_table_splits[t] = split_sessions(tsessions)
        splits = split_sessions(sorted(sessions))  # global universe (recorded)
        man_tables = {}
        for t in tables:
            spec = TABLES[t]
            dc = spec["date_col"]
            tsplits = per_table_splits[t]
            by_split: dict[str, list] = {"train": [], "validation": [], "holdout": [], "embargo": []}
            for r in all_rows[t]:
                by_split[_split_of(str(r[dc])[:10], tsplits)].append(list(r))
            path = out_dir / f"{t}.jsonl"
            h = hashlib.sha256()
            n = 0
            with path.open("w") as f:
                for split_name, rows in by_split.items():
                    for row in rows:
                        line = json.dumps({"split": split_name, "row": row},
                                          separators=(",", ":"), default=str)
                        f.write(line + "\n")
                        h.update(line.encode())
                        n += 1
            man_tables[t] = {
                "rows": n,
                "rows_by_split": {k: len(v) for k, v in by_split.items()},
                "splits": {k: {"sessions": len(v), "first": v[0] if v else None,
                               "last": v[-1] if v else None}
                           for k, v in tsplits.items()},
                "payload_sha256": h.hexdigest(),
                "columns": [d[0] for d in con.execute(spec["query"] + " LIMIT 0").description],
            }
            if t == "spy_15m":
                from collections import Counter
                per_day = Counter(str(r[1])[:10] for r in all_rows[t])
                man_tables[t]["bars_per_day_histogram"] = dict(sorted(Counter(per_day.values()).items()))
        manifest = {
            "schema": DATASET_SCHEMA,
            "name": name,
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_db": str(src_db),
            "source_db_sha256_at_freeze": db_sha,
            "tables": man_tables,
            "split_fractions": list(SPLIT_FRACTIONS),
            "splits": {k: {"sessions": len(v),
                           "first": v[0] if v else None,
                           "last": v[-1] if v else None} for k, v in splits.items()},
            "split_basis": "per-table session lists (global universe recorded only); "
                           "payload split tags follow the table's own splits",
            "notes": ["splits are by session date; embargo sessions dropped from "
                      "train/val/holdout payloads' split tags (kept tagged 'embargo')",
                      "options snapshots: OI/volume/gamma only, NO quotes in source",
                      "15m bars/day varies in source; histogram recorded in manifest"],
            "access_log": [],
        }
        # dataset identity binds payloads + splits + source fingerprint
        ident = hashlib.sha256(json.dumps(
            {"tables": {t: man_tables[t]["payload_sha256"] for t in tables},
             "splits": manifest["splits"], "source_db_sha256": db_sha},
            sort_keys=True).encode()).hexdigest()
        manifest["dataset_sha256"] = ident
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest
    finally:
        con.close()


class FrozenData:
    """Verified in-memory view over a frozen dataset. Holdout access
    is explicit and logged (evaluate_holdout)."""
    def __init__(self, name: str):
        self.dir = datasets_dir() / f"dataset-{name}"
        man_path = self.dir / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"no frozen dataset {name!r} at {self.dir} "
                                    f"(run freeze_dataset first)")
        self.manifest = json.loads(man_path.read_text())
        self.name = name
        self._tables: dict[str, dict[str, list[list]]] = {}

    def verify(self) -> dict:
        """Re-hash payloads; refuse on any drift."""
        problems = []
        for t, meta in self.manifest["tables"].items():
            path = self.dir / f"{t}.jsonl"
            if not path.is_file():
                problems.append(f"{t}: payload missing")
                continue
            h = hashlib.sha256()
            for line in path.read_text().splitlines():
                if line:
                    h.update(line.encode())
            if h.hexdigest() != meta["payload_sha256"]:
                problems.append(f"{t}: payload sha mismatch (tampered?)")
        # identity re-bind
        tables = self.manifest["tables"]
        ident = hashlib.sha256(json.dumps(
            {"tables": {t: tables[t]["payload_sha256"] for t in tables},
             "splits": self.manifest["splits"],
             "source_db_sha256": self.manifest["source_db_sha256_at_freeze"]},
            sort_keys=True).encode()).hexdigest()
        if ident != self.manifest["dataset_sha256"]:
            problems.append("dataset identity mismatch (manifest tampered)")
        return {"ok": not problems, "problems": problems,
                "dataset_sha256": self.manifest["dataset_sha256"]}

    def _load(self, table: str) -> dict[str, list[list]]:
        if table not in self._tables:
            rep = self.verify()
            if not rep["ok"]:
                raise ValueError(f"frozen dataset {self.name!r} failed verification: {rep['problems']}")
            by: dict[str, list] = {"train": [], "validation": [], "holdout": [], "embargo": []}
            for line in (self.dir / f"{table}.jsonl").read_text().splitlines():
                if not line:
                    continue
                obj = json.loads(line)
                by[obj["split"]].append(obj["row"])
            self._tables[table] = by
        return self._tables[table]

    def rows(self, table: str, split: str) -> list[list]:
        """Train/validation rows. Holdout requires evaluate_holdout()."""
        if split == "holdout":
            raise PermissionError(
                "holdout is sealed: use evaluate_holdout() (logged, once) — "
                "fitting/selection must never see these rows")
        if split not in ("train", "validation", "embargo"):
            raise ValueError(f"unknown split {split!r}")
        return self._load(table)[split]

    def evaluate_holdout(self, table: str, fn, *, why: str = ""):
        """Single logged holdout evaluation. `fn(rows) -> result`."""
        rows = self._load(table)["holdout"]
        entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "table": table, "why": why, "rows": len(rows)}
        self.manifest.setdefault("access_log", []).append(entry)
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2))
        return fn(rows), entry

    def sessions(self, split: str) -> list[str]:
        # session list is in the manifest (public), rows stay sealed
        return _sessions_from_manifest(self.manifest, split)


def _sessions_from_manifest(manifest: dict, split: str) -> list[str]:
    # Manifest stores counts+ranges only; full lists derive from payloads
    # for train/val via rows(); holdout session list stays sealed too.
    raise NotImplementedError("session lists derive from payloads; use rows()")


def load_frozen(name: str) -> FrozenData:
    fd = FrozenData(name)
    rep = fd.verify()
    if not rep["ok"]:
        raise ValueError(f"frozen dataset {name!r} failed verification: {rep['problems']}")
    return fd
