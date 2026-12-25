# Runtime Sovereignty Contract — SharpEdge (v1, 2026-12-25)

> The runtime owns orchestration, state, authority, settlement, and lifecycle.
> External frameworks provide replaceable capabilities. They do not acquire
> authority merely by becoming dependencies. Every capability must earn its
> operational cost, declare its failure modes, demonstrate rollback, and
> preserve the operator's control.

## Articles

**1. Ownership.** The qualified runtime (SharpEdge-System cockpit/agents +
Robinhood-Bridge decide path + settlement seam) owns: orchestration, state,
authority decisions, artifact settlement, and process lifecycle. Frameworks
(pydantic-ai, harness, pax, monty, Alpaca, Yahoo, CBOE) are *suppliers of
replaceable capabilities* behind local contracts. Dependency ≠ authority.

**2. Earned cost.** No capability enters the qualified path without measured
cost (installs, imports, startup, memory, tokens, requests) and a stated
benefit measured on the real target. Unmeasured = doesn't enter. The
12-gate policy (`runtime-adoption-policy-v1.json`) is the enforcement form;
this applies to SharpEdge-owned code with no preferential treatment
(native candidate scored REFUSE alongside Pax, for different gates).

**3. Declared failure modes.** Every adapter declares how it fails and what
the operator sees: missing creds → typed fallback or explicit raise;
CBOE outage → `available:False` + provenance; stale data → demotion, never
silent freshness; forbidden write → `PermissionError`. Absence of optional
support is an honest, nonfatal, *visible* state.

**4. Demonstrated rollback.** Every integrated slice is one atomic commit
with a written revert receipt, drilled in a detached worktree where
feasible (Bridge S3: 174 passed at commit, 121 passed at parent). Env kill
switches (`SHARPEDGE_PRICE_PROVIDER=yahoo`) must exist where a commit
revert is disproportionate. Rollback drills are evidence, not intentions.

**5. Operator control.** No autonomous submission path: proposals terminate
at `awaiting_operator_confirm`/`blocked_by_risk`. Kill switches, provider
selectors, and watchdog market-hours guards are operator-owned. The
operator can delete any capability module and the runtime must degrade
honestly, not fail mysteriously (verified: price seam removal = Yahoo).

**6. Authority honesty.** Cooperative mechanisms are labeled cooperative.
Process-local HMAC settlement is tamper-evidence + accident-resistance on a
single-operator station — explicitly NOT adversarial isolation. Any claim
stronger than the mechanism is a contract violation.

**7. Quarantine discipline.** Unintegrated strata (the 336-file island,
settlement-copy cockpit, fomc/bounce observers) stay inert: inventoried,
hashed, graph-mapped, measured — never wired into tracked entry points
without a fresh authorization + gate assessment. Quarantine is a state
with receipts, not a junk drawer.

**8. Evidence over posture.** Commits land with: pre-commit targeted suites,
probes, rollback receipts, and (for runtime candidates) evaluator receipts
under the shared 12-gate policy. "We built it" without receipts is
uncommitted work, however good it is.

## Standing prohibitions
- No blanket staging, no destructive cleanup of baselines, no silent
  re-pinning of frozen hashes (regeneration requires a stated, reviewed
  reason — see 832e386/7d2e004 precedent).
- No activation of quarantined code through tracked entry points without
  authorization.
- No production promotion from this contract alone; promotion remains a
  separate operator decision.

Adopted 2026-12-25 under the Runtime Sovereignty Directive. Commits:
SE b4d1d46, b3adbd5, 2b2efbb, e6d6be7, 3d39c4f, 7d2e004; Bridge 43750e3.
