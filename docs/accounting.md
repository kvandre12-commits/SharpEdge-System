# Separate performance accounting

Five mutually exclusive ledgers under `outputs/accounting/`. Each result class is
isolated so none can contaminate another's statistics. Entries are append-only
and reference their source receipts; they never copy-mutate or delete originals.

| Ledger | Meaning | A trade? |
|--------|---------|----------|
| `activated_target_hits` | A **published** activation reached its target | yes |
| `activated_failures` | A **published** activation hit its invalidation | yes |
| `unactivated_opportunities` | Price reached an objective with **no prior published activation** | **no** — retrospective note |
| `watch_observations` | Independent WATCH observer firings | no — observational |
| `opex_research` | OPEX structural-expiry research observations | no — research |

## Rules

1. An outcome may be recorded in exactly one ledger.
2. `activated_*` require a prior published activation on record. Without one, a
   completion is an `unactivated_opportunities` entry, never an activated result.
3. WATCH and OPEX are never trades and never mix into activated/unactivated
   trade statistics.
4. `source_ref` must point at the preserved original receipt.
5. Nothing in accounting loosens or changes activation criteria.

## API

`accounting.ledger.append_entry(root, category, event_id=..., session_date=...,
source_ref=..., summary=..., payload=...)` and `summary(root)` for counts.
