"""spy_truth verified-backup discipline (mission 2).

The script is the kennel pattern generalized: snapshot -> verify (integrity
+ row parity) -> prune. These tests pin: happy path keeps a verified copy,
missing-tables parity rejects (two MISSINGs must not pass), prune honors KEEP.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "backup_spy_truth.sh"


def _make_db(path: Path, *, with_tables: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    if with_tables:
        for t in ("bars_daily", "options_chain_snapshots", "overlays_daily"):
            conn.execute(f"CREATE TABLE {t}(x)")
            conn.execute(f"INSERT INTO {t} VALUES (1)")
    else:
        conn.execute("CREATE TABLE t(x)")
    conn.commit(); conn.close()


def _run(db: Path, backups: Path, **env) -> subprocess.CompletedProcess:
    e = {**os.environ, "SPY_TRUTH_DB": str(db), "SPY_TRUTH_BACKUP_DIR": str(backups), **env}
    return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=e)


def test_happy_path_snapshot_verified_and_kept(tmp_path):
    db, backups = tmp_path / "spy.db", tmp_path / "backups"
    _make_db(db)
    r = _run(db, backups)
    assert r.returncode == 0
    snaps = list(backups.glob("spy_truth.autobackup.*.db"))
    assert len(snaps) == 1
    conn = sqlite3.connect(str(snaps[0]))
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM bars_daily").fetchone()[0] == 1
    assert "OK snapshot" in (backups / "backup.log").read_text()


def test_missing_tables_rejected_not_kept(tmp_path):
    db, backups = tmp_path / "bogus.db", tmp_path / "backups"
    _make_db(db, with_tables=False)
    r = _run(db, backups)
    assert r.returncode == 2
    assert list(backups.glob("spy_truth.autobackup.*.db")) == []
    assert "REJECTED" in (backups / "backup.log").read_text()


def test_missing_source_fails_closed(tmp_path):
    r = _run(tmp_path / "nope.db", tmp_path / "backups")
    assert r.returncode == 1
    assert "FATAL" in r.stderr


def test_prune_keeps_newest_k(tmp_path):
    import time
    db, backups = tmp_path / "spy.db", tmp_path / "backups"
    _make_db(db)
    # Filename timestamps are 1-second resolution: runs inside the same
    # second overwrite (documented behavior -- the daily throttle makes
    # collisions a non-issue in production). Space runs >1s apart here.
    for _ in range(3):
        assert _run(db, backups, KEEP="2").returncode == 0
        time.sleep(1.1)
    assert len(list(backups.glob("spy_truth.autobackup.*.db"))) == 2
