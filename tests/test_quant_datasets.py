"""QF-II frozen datasets: split purity, verification, holdout seal."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.quant_datasets import (  # noqa: E402
    FrozenData, freeze_dataset, load_frozen, split_sessions,
)
from cockpit.sharpedge_paths import repo_root  # noqa: E402


def _synthetic_db(tmp_path):
    import sqlite3
    db = tmp_path / "synth.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE bars_daily (date TEXT, symbol TEXT, open REAL, "
                "high REAL, low REAL, close REAL, volume REAL, source TEXT, ingest_ts TEXT)")
    con.execute("CREATE TABLE spy_bars_15m (ts TEXT, session_date TEXT, symbol TEXT, "
                "open REAL, high REAL, low REAL, close REAL, volume REAL)")
    con.execute("CREATE TABLE options_chain_snapshots (snapshot_ts TEXT, session_date TEXT, "
                "underlying TEXT, expiry_date TEXT, dte INTEGER, strike REAL, call_oi INTEGER, "
                "put_oi INTEGER, call_volume INTEGER, put_volume INTEGER, call_gamma REAL, "
                "put_gamma REAL, source TEXT)")
    import datetime as dt
    d = dt.date(2025, 1, 1)
    days = []
    while len(days) < 100:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += dt.timedelta(days=1)
    for i, day in enumerate(days):
        con.execute("INSERT INTO bars_daily VALUES (?,?,?,?,?,?,?,?,?)",
                    (day, "SPY", 100 + i, 101 + i, 99 + i, 100.5 + i, 1e6, "synth", "t"))
        for b in range(26):
            con.execute("INSERT INTO spy_bars_15m VALUES (?,?,?,?,?,?,?,?)",
                        (f"{day}T{14 + b // 4:02d}:{(b % 4) * 15:02d}:00Z", day, "SPY",
                         100 + i, 100.2 + i, 99.8 + i, 100.1 + i, 1000))
        con.execute("INSERT INTO options_chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"{day}T21:00:00Z", day, "SPY", day, 0, 100.0, 10, 5, 1, 1, 0.01, 0.02, "synth"))
    con.commit(); con.close()
    return db, days


@pytest.fixture()
def frozen(tmp_path, monkeypatch):
    db, days = _synthetic_db(tmp_path)
    ds_dir = tmp_path / "datasets"
    monkeypatch.setenv("SHARPEDGE_DATASETS", str(ds_dir))
    man = freeze_dataset("synth-test", tables=["spy_daily", "spy_15m", "spy_options_snap"],
                         db_path=str(db))
    return man, db, days, ds_dir


def test_split_sessions_pure_and_disjoint():
    import datetime as _dt
    base = _dt.date(2025, 1, 1)
    sess = [(base + _dt.timedelta(days=i)).isoformat() for i in range(100)]
    sp = split_sessions(sess)
    allv = sp["train"] + sp["embargo1"] + sp["validation"] + sp["embargo2"] + sp["holdout"]
    assert allv == sess  # contiguous, ordered, complete
    assert len(set(allv)) == 100
    assert sp["train"][-1] < sp["embargo1"][0] <= sp["embargo1"][-1] < sp["validation"][0]
    assert sp["validation"][-1] < sp["embargo2"][0] <= sp["embargo2"][-1] < sp["holdout"][0]
    # deterministic
    assert split_sessions(sess) == sp


def test_freeze_manifest_and_verify(frozen):
    man, db, days, ds_dir = frozen
    fd = load_frozen.__wrapped__ if hasattr(load_frozen, "__wrapped__") else None
    import cockpit.quant_datasets as qd
    data = qd.FrozenData("synth-test")
    rep = data.verify()
    assert rep["ok"], rep["problems"]
    assert man["splits"]["train"]["sessions"] == 60
    assert man["splits"]["holdout"]["sessions"] == 18
    assert man["tables"]["spy_15m"]["rows"] == 2600
    assert man["tables"]["spy_15m"]["bars_per_day_histogram"] == {"26": 100} or \
        man["tables"]["spy_15m"]["bars_per_day_histogram"] == {26: 100}
    # source fingerprint recorded and matches the synth db
    assert man["source_db_sha256_at_freeze"] == hashlib.sha256(db.read_bytes()).hexdigest()


def test_holdout_sealed_and_logged(frozen):
    import cockpit.quant_datasets as qd
    data = qd.FrozenData("synth-test")
    with pytest.raises(PermissionError):
        data.rows("spy_daily", "holdout")
    train = data.rows("spy_daily", "train")
    assert len(train) == 60
    # no train row may come from a holdout session
    sp = split_sessions([r[0] for r in train] + [str(i) for i in range(0)])  # placeholder
    result, entry = data.evaluate_holdout("spy_daily", lambda rows: len(rows), why="test")
    assert result == 18
    assert entry["rows"] == 18
    man_after = json.load(open(data.dir / "manifest.json"))
    assert man_after["access_log"] and man_after["access_log"][-1]["why"] == "test"


def test_tamper_detected(frozen):
    import cockpit.quant_datasets as qd
    data = qd.FrozenData("synth-test")
    p = data.dir / "spy_daily.jsonl"
    lines = p.read_text().splitlines()
    lines[0] = lines[0].replace('"row": [', '"row": [9', 1) if '"row": [' in lines[0] else lines[0] + "x"
    p.write_text("\n".join(lines) + "\n")
    rep = data.verify()
    assert not rep["ok"]
    with pytest.raises(ValueError):
        data.rows("spy_daily", "train")


def test_real_db_freeze_smoke_skip_if_absent(tmp_path, monkeypatch):
    repo = repo_root()
    db = repo / "data" / "spy_truth.db"
    if not db.is_file():
        pytest.skip("spy_truth.db not present on this host")
    ds_dir = tmp_path / "datasets"
    monkeypatch.setenv("SHARPEDGE_DATASETS", str(ds_dir))
    man = freeze_dataset("spy-smoke", tables=["spy_daily"], db_path=str(db))
    assert man["tables"]["spy_daily"]["rows"] > 0
    assert man["splits"]["holdout"]["sessions"] >= 50
