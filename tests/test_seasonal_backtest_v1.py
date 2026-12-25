from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cockpit" / "seasonal_intelligence"))

from historical_backtest import load_monthly_returns, run_h1_walk_forward  # noqa: E402


def _seed_db(path: Path, years: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE bars_daily (date TEXT, symbol TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, source TEXT, ingest_ts TEXT)")
    price = 100.0
    rows = []
    for y in range(2020, 2020 + years):
        for m in range(1, 13):
            # H1 gently up (+1%/mo), H2 flat — seasonal should win on this toy tape
            price *= 1.01 if m <= 6 else 1.0
            rows.append((f"{y}-{m:02d}-28", "SPY", price, price, price, price, 1e6, "toy", ""))
    con.executemany("INSERT INTO bars_daily VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit(); con.close()


def test_monthly_returns_from_closes(tmp_path):
    db = tmp_path / "toy.db"; _seed_db(db)
    mr = load_monthly_returns(str(db))
    assert mr[(2021, 1)] == math.prod([1.01]) - 1 or abs(mr[(2021, 1)] - 0.01) < 1e-9
    assert (2020, 1) not in mr  # no prior close -> no fabricated return


def test_walk_forward_costs_and_uncertainty(tmp_path):
    db = tmp_path / "toy.db"; _seed_db(db)
    res = run_h1_walk_forward(str(db))
    assert res["authority"].startswith("research_only")
    assert len(res["per_year"]) >= 5
    assert res["seasonal_h1"]["n"] == len(res["per_year"])
    assert res["seasonal_h1"]["ci95_pct"][0] <= res["seasonal_h1"]["mean_pct"] <= res["seasonal_h1"]["ci95_pct"][1] or res["seasonal_h1"]["stdev_pct"] == 0.0
    # higher round-trip cost must not improve net mean
    grid = res["cost_sensitivity_bps_round_trip"]
    assert grid["0.0"]["seasonal_mean_net_pct"] >= grid["10.0"]["seasonal_mean_net_pct"]
    assert res["verdict"] in {"SEASONAL_BEAT_BUYHOLD_ON_SAMPLE", "SEASONAL_DID_NOT_BEAT_BUYHOLD_ON_SAMPLE", "INSUFFICIENT_SAMPLE — local history too short to promote any seasonal edge claim; module ships as read-only intelligence only."}


def test_real_db_run_is_honest_about_short_sample():
    db = ROOT / "data" / "spy_truth.db"
    if not db.exists():
        return
    res = run_h1_walk_forward(str(db))
    # Whatever the numbers, the sample disclaimer must travel with them.
    assert "CANNOT confirm" in res["data"]["limitation"]
    assert res["verdict"] is not None
