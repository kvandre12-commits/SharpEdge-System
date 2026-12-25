# Seasonal Intelligence v1.0 — Almanac 2027 H1 (governed integration)

Freeze manifest: `cockpit/seasonal_intelligence/FREEZE_MANIFEST_v1.json` (sha256 061eb837…).
Frozen module/data copies live in `cockpit/seasonal_intelligence/`; source discrepancies
(Jan-2027 R2000 Up+Down=58 > 48yr sample) and missing-data flags (daily pp.123–130 not
transcribed ⇒ unknown D/S/N = null, never interpolated) are preserved verbatim.

Layers are separated in every packet: `historical_seasonality` (frozen tables),
`published_forecast` (Hirsch +12…16% FY27 — publisher's, not ours),
`live_market_observation` (caller VWAP/vol/OPEX/breadth), `execution_decision: None`.
`h1_return_math` reports arithmetic sums and compounded-of-averages separately, labelled.
June-2027 expiration = Thu 2027-06-17 (3rd-Friday rule + Juneteenth holiday);
official exchange affirmation is `pending_official` (nyse/cboe/sec bot-walled 2026-12-25).

Backtest (`historical_backtest.py`, receipt `evidence/seasonal_backtest_spy_h1_v1.json`):
walk-forward H1-long vs buy-and-hold on local SPY bars (2025–26 complete years only),
costs 0/2/5/10 bps round-trip, bootstrap CIs. Verdict: INSUFFICIENT_SAMPLE.

Authority: READ-ONLY. Gate-6 tighten-only preserved — seasonality never authorizes
execution, increases size, loosens gates, or bypasses operator confirmation.
Sealed execution baseline untouched. Independent verifier (skill-audit-blind): 10/10 PASS.

**Promotion verdict: PROMOTE AS READ-ONLY INTELLIGENCE ONLY.** Not an edge/signal claim.
