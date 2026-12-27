# External Audit Round 2 — A1/A2 Remediation Receipt (2026-12-27)

Base: `eb03fdc` (A1 PARTIAL ACCEPT). MERGE HOLD respected throughout;
no execution authorization implied anywhere.

## A1 — dependency-graph invariants (6/6 fixed, regression-tested)

| # | Defect (before) | Fix (after) | Test |
|---|---|---|---|
| 1 | `add_node()` returned the live internal dict; `value`/`meta` aliased caller objects | Deep-copy in, deep-copy out; returned dict is a copy | `test_add_node_defensive_ownership` |
| 2 | `value=None` nodes initialized VALID; `set_value(None)` marked REVISED | Born MISSING with recorded reason; `set_value(None)` → MISSING | `test_add_node_none_value_born_missing`, `test_set_value_none_is_missing_not_revised` |
| 3 | `revalidate()` restored VALID unconditionally | Requires non-empty recomputation evidence AND worst-upstream == VALID; else `RevalidationError`, graph unchanged | `test_revalidate_requires_evidence_and_valid_upstream` |
| 4 | `supersede()` retained obsolete edges (child depended on old AND new) | Dependents rewired old→new; old edge removed; old SUPERSEDED, dependents INVALIDATED | `test_supersede_rewires_and_invalidates` |
| 5 | `supersede()` mutated state before cycle validation (refusal left hash changed) | Validate-first (existence, self, cycle clash), mutate after; refused ops leave `canonical_hash()` identical | `test_supersede_refusal_is_atomic` |
| 6 | `add_edge()` onto already-invalid upstream left dependent silently VALID | Immediate taint + propagation with recorded reason | `test_add_edge_to_invalid_upstream_taints_dependent` |

Plus: propagation reasons now name the full causal path (direct upstream,
not just the seed); taint reports include previously-tainted nodes
(never understated). Conductor uses `revalidate(..., evidence=...)`.

## A2 — GATE-02 regulatory evidence semantics

Before: `transit_hit or subpoena_hit → trigger=True` on raw keyword
presence, with hardcoded channel findings.

After (`cockpit/qf5/testimony_semantics.py`): sentence-level
adjudication over text re-extracted from the hashed primary PDF
(`verify_extraction` binds claimed text to PDF sha256; mismatch fails
closed). Compound trigger requires BOTH conjuncts affirmed in
non-negated, non-hypothetical, subject-correct sentences; quotations
recorded verbatim. Channel findings derived from acquired evidence
(evidence-dir artifacts, EDGAR submissions payload), never hardcoded.

Adversarial fixtures (`tests/test_gate02_semantics.py`, real generated
PDFs end-to-end): explicit denial → denied; unrelated subpoena →
taiwan conjunct absent; hypothetical/if-asked → hypothetical_only;
partial compound (one conjunct) → not triggered; extraction mismatch →
fails closed; missing evidence → absent. Genuine compound affirmation
control → TRIGGERED (proves the gate can fire only on real evidence).

Real testimony adjudication (hash `8fce80ba…`, 73 sentences):
transshipment=`hypothetical_only` ("If you smuggle American technology
to our adversaries, BIS will bring you to justice." — conditional
threat, not a pledge), taiwan_subpoena=`absent` → **UNKNOWN preserved**.
Q&A channel: absent (index page is not a transcript).

## Invariants preserved

- `metrics.json` byte-identical across all runs: `6d89b973…`
- Baselines zero-drift; GATE-02 verdict unchanged (UNKNOWN) for the
  right reasons; all other gate verdicts unchanged
- Graph: 67 nodes / 74 edges; zero VALID-with-None-value nodes
- Suites: QF5 graph+doctrine 27 tests, GATE-02 semantics 7 tests
