# Unified Storage Interface

Integrated 2026-12-25 on Kurtis's directive: every agent discovers,
retrieves, and uses archived assets on demand through one logical API,
expandable beyond this phone without rewriting applications.

## Layering

    agents / cockpit / scripts
             |
    cockpit/storage_interface.py     logical handles, roots, writer guard
             |
    env-configured roots             local | external | pc | cloud
             |
    backend_store.py (per root)      verified archive/restore/scrub pipeline
             |
    cold/*.tar.zst + catalog/*.json  payloads + SHA-256 anchors

## Handles

`se://<backend>/<name>@<hash16>` — content-addressed (payload SHA-256
prefix), host-path-free, petabyte-scale by construction: the address
space is the hash space, roots are ordered config, and new tiers
(external drive, PC share, cloud mount) join via env vars
`SHARPEDGE_STORAGE_EXTERNAL/_PC/_CLOUD` with no application changes.

## Semantics

- **Discover:** `list_assets()` / CLI `list` across all present roots.
- **Resolve:** handle → verified Asset (payload hash checked; mismatch
  refuses). Read-only.
- **Retrieve:** verified archive path, or extract-to-fresh-dest with
  per-file manifest verification. Refuses existing dests. Never deletes.
- **Archive (destructive):** delegates to the backend's
  manifest→tar.zst→rehash-before-delete pipeline; refuses while
  `make_cockpit.py`/watchdog writers are alive; `--force` is for
  quiesced trees only.

## Honest scope

Same-device archive manager today (one 220G pool; Tier R+C hold 22
assets, 9.07 GB net freed disk 88%). NOT distributed storage, NOT an
independent backup. Verification covers regular-file contents;
symlink targets are carried by tar but unhashed. Full blind-audit
record: `SharpEdge-Backend/catalog/AUDIT-20261225.md`.

## Agent surface

Skill `sharpedge-storage` (installed) + CLI `scripts/storage_cli.py` +
Python API `cockpit.storage_interface`. Tests:
`tests/test_storage_interface.py` (discovery, handle round-trip,
tamper refusal, retrieve verification, writer-guard shape).
