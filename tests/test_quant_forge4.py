"""QF-IV lake: catalog, intersection gates, PIT, missing-vs-zero, firewall."""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.quant_lake import (  # noqa: E402
    as_of_rows, classify_value, coverage_profile, get_dataset,
    intersection_gate, list_datasets, register_dataset, record_revision,
    record_cost, cost_ledger, init_lake,
)
from cockpit.quant_sources import SOURCES  # noqa: E402


@pytest.fixture()
def lake(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARPEDGE_HOME", str(tmp_path))
    (tmp_path / "cockpit").mkdir()
    (tmp_path / "data").mkdir()
    init_lake()
    return tmp_path


def _ds(**kw):
    base = {"id": "test-ds", "title": "Test", "category": "daily_bars",
            "license": "public_domain", "symbol": "SPY",
            "coverage_first": "2024-01-01", "coverage_last": "2026-01-01",
            "granularity": "1d", "fetch_method": "test"}
    base.update(kw)
    return base


def test_register_and_license_guard(lake):
    r = register_dataset(_ds())
    assert r["residency"] == "remote_only"  # cataloged WITHOUT materializing
    d = get_dataset("test-ds")
    assert d["license"] == "public_domain"
    with pytest.raises(AssertionError):
        register_dataset(_ds(id="bad", license="unknown"))


def test_intersection_gate_f3_lesson(lake):
    # The F3 failure shape: disjoint eras -> empty intersection -> UNTESTABLE
    specs = [{"id": "daily", "coverage_first": "2024-05-28", "coverage_last": "2026-03-31"},
             {"id": "m15", "coverage_first": "2026-05-27", "coverage_last": "2026-09-18"}]
    g = intersection_gate(specs, min_sessions=20)
    assert g["testable"] is False
    assert g["window"] is None
    # overlapping eras pass
    specs2 = [{"id": "daily", "coverage_first": "2024-01-01", "coverage_last": "2026-12-31"},
              {"id": "m15", "coverage_first": "2025-01-02", "coverage_last": "2026-06-15"}]
    g2 = intersection_gate(specs2, min_sessions=100)
    assert g2["testable"] is True
    assert g2["window"] == ["2025-01-02", "2026-06-15"]
    # too-short overlap fails min_sessions
    g3 = intersection_gate(specs2, min_sessions=10_000)
    assert g3["testable"] is False


def test_pit_and_missing_vs_zero():
    rows = [{"session_date": "2024-01-02", "v": 1.0, "avail_from": "2024-02-01"},
            {"session_date": "2024-01-03", "v": 2.0, "avail_from": "2024-01-04"},
            {"session_date": "2024-01-04"}]
    got = as_of_rows(rows, as_of="2024-01-15", available_key="avail_from")
    # row1 (avail 2024-02-01) excluded; row2 (avail 2024-01-04) kept;
    # row3 has NO avail_from -> falls back to session_date <= as_of (kept,
    # stated conservative fallback: no revision-lag protection claimed)
    assert [r["session_date"] for r in got] == ["2024-01-03", "2024-01-04"]
    prof = coverage_profile([{"a": 0.0}, {"a": None}, {"b": 1}, {"a": 2.5}], ["a", "b"])
    assert prof["a"]["zero"] == 1 and prof["a"]["null"] == 1
    assert prof["a"]["missing"] == 1 and prof["a"]["value"] == 1
    assert prof["b"]["missing"] == 3
    assert classify_value(None) == "null"
    assert classify_value(0.0) == "zero"
    assert classify_value(0.5) == "value"


def test_cost_ledger_and_revisions(lake):
    register_dataset(_ds())
    record_cost("test-ds", "acquisition", 12345, "bytes")
    record_cost("test-ds", "compute", 2.5, "seconds")
    record_revision("test-ds", "fetch-1", sha256="ab" * 32)
    led = cost_ledger("test-ds")
    assert led["test-ds"]["acquisition"] == 12345
    assert led["test-ds"]["compute"] == 2.5


def test_consumed_flag_and_sources(lake):
    assert SOURCES["fred"]["cost"] == "free"
    assert SOURCES["fred"]["license"].startswith("public_domain")
    assert SOURCES["alpaca_data"]["verified_live"] is False
    # consumed datasets remain catalog-visible but flagged
    register_dataset(_ds(id="consumed-ds", consumed=1))
    assert get_dataset("consumed-ds")["consumed"] == 1
    ids = [d["id"] for d in list_datasets("daily_bars")]
    assert "consumed-ds" in ids


def test_firewall_still_holds():
    from cockpit.quant_governance import assert_discovery_legal
    with pytest.raises(PermissionError):
        assert_discovery_legal("5289537286e1171d266394f7b024ae2c0aa1d61307d84f956afc171b99ae5682",
                               "discovery")
