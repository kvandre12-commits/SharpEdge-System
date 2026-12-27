# Quant Forge V — Research Re-Underwriting Engine

Reusable engine that re-underwrites an external research package as of a
stated date. Doctrine: Missing != null != zero. Fresh prices != fresh
thesis. RV is never IV. No promotion without independent verification.
Research only — no broker, no orders, no execution authority.

## Modules
- `baselines.py` — freeze/verify byte-identical baselines (sha256 manifests)
- `pack_intake.py` — parse stacked-section pack CSVs (gates/flags/pairs/options)
- `sources.py` — governed acquisition: Yahoo bars+chains, FRED (curl), SEC EDGAR
- `lake_bridge.py` — register remote_only, materialize VSN-hashed, live-write guard
- `metrics.py` — PIT 52w ranges, realized vol, correlations, pair ratios
- `iv.py` — timestamped ATM IV -> IV30 (sanitized; missing stays missing)
- `trading_calendar.py` — session/holiday verification of dated claims
- `provenance.py` — per-field freshness/provenance ledger
- `depgraph.py` — dependency graph w/ downstream invalidation (stale/missing/revised)
- `gates.py` + `gate_evidence.py` — evidence-based verdicts; UNKNOWN first-class
- `filing_check.py` — journal-claim checks vs primary 10-Q text
- `workbook.py` — re-underwritten workbook (originals preserved + QF5 tabs)
- `run_reunderwrite.py` — conductor CLI (10 phases, manifest-recorded)
- `cockpit/` — vendored QF-IV Alexandria/lake code (unmodified, from 3098ac2)

## Run
    PYTHONPATH=. SHARPEDGE_HOME=<home> python3 -m qf5engine.run_reunderwrite \
      --package <pack_root> --refresh-workcopy <dir> --evidence-dir <dir> \
      --as-of YYYY-MM-DD --out <out_dir> [--allow-live-lake]

Tests: `python3 -m pytest qf5engine/tests/test_qf5.py -q` (14 tests)
