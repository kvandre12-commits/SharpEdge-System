# OPERATION QUANT FORGE V — Research Re-Underwriting (2026-12-27)

**Verdict: ACCEPT_WITH_FINDINGS** (independent verifier obsidian-agent;
round 1 ACCEPT_WITH_FINDINGS 10/13 with 2 majors — ledger vol-row
evidence hashes, filing-check single-char matches — both fixed and
re-verified round 2 ACCEPT_WITH_FINDINGS 16/20, majors closed;
round-2 minors fixed in the final run, one minor documented-open).

Builder: SharpEdge (code-puppy-2cb290). Engine: `cockpit/qf5/`.
Driver: `scripts/quant_forge5_reunderwrite.py`.
Tests: `tests/test_quant_forge5.py` (14 tests).

## Four-axis verdict (kept separate by doctrine)

- **Data integrity: VERIFIED** — Dec 11 pristine package (16 files) and
  Dec 27 refresh snapshot hash-frozen (`dec11-pristine.sha256`,
  `dec27-refresh-workcopy.sha256`) and re-verified byte-identical after
  every run. Pack ZIP SHA-256 `604b4a52…abb`; internal manifest 15/15.
- **Analytical validity: VERIFIED** — all material numbers reproduced
  independently from raw payloads: NVDA Dec 24 close $141.83, rolling
  52w intraday range [$118.25 (Dec 16), $243.37 (Oct 6)], IV30 48.27%
  (variance blend across 3 expirations), RV30 111.96% (sample stdev of
  30 log returns × √252 — never substituted for IV), correlations
  (NVDA–SMH 0.810, NVDA–SPY 0.748, NVDA–MU 0.630, 126d), pair ratios
  2.809 / 5.219 / 5.360, CRWV cushion +44.98% over the $39.35 kill
  switch. `metrics.json` byte-identical across runs 2–4.
- **Thesis validity: NOT ASSERTED** — every gate re-underwritten from
  current evidence; no Dec 11 conclusion inherited. GATE-01 and
  GATE-02 = UNKNOWN; GATE-03..15 = OPEN (windows ahead / ongoing, no
  trigger evidence filed). Fresh prices ≠ fresh thesis.
- **Execution authorization: DENIED** — research only. No broker, no
  orders, no promotion without independent acceptance.

## GATE-02 (identified from the pack, researched from primary sources)

Senate Banking "Oversight of U.S. Export Controls", Thu Dec 17 2026,
9:00 AM ET, Hart 216, witness Commerce Secretary Howard Lutnick —
confirmed verbatim by the committee's own hearing page and the
testimony PDF (SHA-256 `8fce80ba…`, 3 pp). Prepared statement carries
general enforcement posture ($16M → $324M penalties) but **zero**
mentions of Megaspeed, transshipment, subpoena, or Huang; no official
Q&A transcript was retrievable (committee index empty, govinfo
POST-only, EDGAR silent Dec 10–27). Pack trigger therefore neither
confirmed nor refuted → **UNKNOWN retained** (Missing ≠ false).

## Lake integration

Live Alexandria catalog predicated read-only before any write
(23 creative entries; QF-IV runtime lake DB not present on device —
code on `origin/main`, VSN archives present; guard revised and
documented in `cockpit/qf5/lake_bridge.py`). QF-IV context registered
catalog-only (consumed holdout flagged `consumed=1`, bytes never
read), then 11 QF5 datasets materialized hash-verified into the VSN
(FRED hashes match QF-IV's pins: DGS10 `d9484ed2…`, VIXCLS `cf6bc2f8…`).
Banked gotcha: `backend_store` refuses archive overwrites — QF5 uses
timestamped VSN job names.

## Honest residuals

- Filing-check standard is figure-text + keyword **presence**, not
  semantic verification (stated in output); verifier's independent
  semantic spot-checks found the pack's core figures true.
- GATE-03's cliff date (2027-01-10) is a Sunday — non-session day.
- Stooq probed JS-walled; Alpaca needs operator keys; LinkedIn
  login-walled — all recorded as unavailable channels, never scraped.
