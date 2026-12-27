# External Audit Round 3 — Alpha/Beta/Gamma/Delta/Omega Receipt

Base: `10eb362` (A1 PARTIAL ACCEPT). MERGE HOLD continues. No execution
authorization. Baselines and consumed holdout preserved (zero drift;
holdout catalog-flagged, never read).

## Alpha — graph invariants sealed
Reproduced first, all 4: (1) MISSING root revalidated by any nonempty
string; (2) set_value aliasing caller-mutated lists; (3) supersede(A,B)
with B dependent on A created B→B self-loop AND mutated before refusal;
(4) late edge on a computed node left old result VALID.
Fixes: evidence-bound revalidation (value fingerprint + dependency
version fingerprints must match current state; MISSING nodes repairable
only with a concrete bound value); deep-copy in set_value; supersede
refuses new ∈ dependents(old); late-attach taints SEALED (computed)
results — `computed` is an explicit seal (mark_computed/set_value/
revalidate), distinguishing construction-wiring from post-hoc edits;
graph-wide invariant sweep after EVERY public mutation (no self-edges,
no cycles, no VALID-with-None, symmetric adjacency); refused ops leave
canonical_hash identical. 6 Alpha regressions + 2 Omega property tests
(randomized sequences, 3 seeds × 60 ops, hash-stability on refusal).

## Beta — GATE-02 predicate–subject binding
Counterexample (pledge about office efficiency while discussing
transshipment) reproduced: old code affirmed both conjuncts. Now:
span-aware predicate–subject binding (proximity + demoting-frame
detection), speaker attribution (other-before-predicate = reported
speech), retraction-overrides-affirmation. Hash+extract from ONE
immutable byte buffer. Regex remains the sensor; TRIGGERED now requires
bound, attributed, uncontradicted affirmation on hash-verified text.
Real testimony unchanged: hypothetical_only / absent → UNKNOWN.

## Gamma — IV30 corrected (numbers CHANGED, published)
Total-variance interpolation w(T)=σ²T linear in T (replaces sigma blend);
Black-Scholes oracle repricing from bid/ask midpoints (vendor divergence
reported, ~+2.5pp vendor premium at ATM); timestamp eligibility
(as-of-session prints only); SINGLE_EXPIRY_PROXY honest labels.
**IV30: 48.27% (reported) → 45.94% (corrected), Δ −2.33pp (−4.82%)** —
decomposed: interpolation + oracle repricing. BS oracle round-trips to
1e-6. Per-expiry ATM (oracle): 45.98% (22d), 45.79% (29d), 46.66% (36d).

## Delta — eligibility & alignment
clean_rows(): PIT by published_at when present (latest-vintage labeled
where absent); duplicates refused+counted; NaN/inf/≤0 rejected+counted.
log_returns_by_date: only consecutive-TRADING-session pairs count as
daily (gap-spanning moves excluded). Zero-width range → pct_of_range
None (no div0). Reference data: 0 rejections triggered (clean Yahoo
history); correlations unchanged (n=126 preserved).

## Omega — verification package
53 tests green (27 graph/doctrine + 10 semantics + 8 gamma/delta +
2 properties + 6 alpha). Property sweep caught one more path
(VALID-with-None via revalidate on INVALIDATED None node) — fixed.
Reference run: 10/10 phases, graph 67/67 VALID (all bound-revalidated),
metrics hash moves ONLY via Gamma: 6d89b973… → 58167c7e…. Full CI gate
green expected on push. Remaining limitations: vendor chain timestamps
are per-contract last-trade (no unified snapshot clock); Yahoo IV
convention (American exercise, discrete dividends) approximated by
European BS oracle — divergence disclosed, not hidden; latest-vintage
bars (no ALFRED-style vintages for equities without a paid feed).
