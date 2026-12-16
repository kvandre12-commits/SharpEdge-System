"""Separate performance accounting for distinct result classes.

Five mutually exclusive ledgers are maintained so that no class of outcome can
contaminate another's statistics:

  * activated_target_hits     — a published activation reached its target
  * activated_failures        — a published activation hit its invalidation
  * unactivated_opportunities — price reached an objective with NO prior
                                published activation (retrospective, not a trade)
  * watch_observations        — independent WATCH observer firings
  * opex_research             — OPEX structural-expiry research observations

Entries are append-only and reference their source receipts by path/id; they
never copy-mutate or delete the original receipts.
"""
