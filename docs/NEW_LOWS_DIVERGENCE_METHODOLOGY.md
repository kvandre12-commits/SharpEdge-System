# New-Lows Divergence — Pre-Registered Methodology

_Locked before first backtest run. Same house rules as `fvg/METHODOLOGY.md`:
we try to kill the idea; survival is the only graduation. If a rule feels
inconvenient later, that is the rule doing its job._

## 0. The question

> Among names approaching new lows, which are merely having a bad season
> (temporary distress / capitulation texture) versus names whose business
> is actually deteriorating (structural decline) — and does that
> distinction, made point-in-time, separate forward returns?

Price decline alone is four animals in one trench coat. This scanner's
job is to name them mechanically, then let the test window judge.

## 1. The taxonomy (locked definitions)

| Label | Mechanical rule (all inputs knowable at as-of) |
|---|---|
| `temporary_distress` | Within 10% of trailing 252d low **and** fundamental health = healthy (see §2). **The candidate bucket.** |
| `sector_rotation` | In ≥25% drawdown, peers' median drawdown ≥25%, this name's RS-slope percentile among peers in [0.30, 0.70] (not special). Needs peer data; absent peers it never fires. |
| `structural_decline` | Fundamental health = deteriorating **and** (near low or ≥25% drawdown). **Veto bucket: never a candidate, even with a volume climax.** |
| `capitulation` | Volume climax (≥2× 20d-median volume) within last 5 sessions inside a ≥25% drawdown, without near-low healthy read. Also reported as `capitulation_overlay` on distress names. Texture, not a business judgment. |
| `unclassified` | Everything else. The honest default. |

Ordering matters: deteriorating-health veto is checked **before**
distress/capitulation, so a dead-cat volume spike on a melting business
cannot launder itself into a candidate.

## 2. Fundamental health (locked scoring)

Start at 0. Each knowable component tilts ±:

- Latest knowable quarter (period-end + 45d lag — never period-end dating):
  revenue YoY > +2% / < −2% (±1.0); net-income YoY > +5% / < −5% (±1.0,
  positive-base only); gross-margin YoY ±0.5pp (±0.5).
- Earnings surprise streak: ≥1 straight beat / ≥1 straight miss (±0.75).
- Analyst-action proxy (90d): net score ≥ +1 / ≤ −2 (±0.75). **Proxy**
  for consensus revisions from timestamped upgrades/downgrades + PT
  raises/cuts. No free vintage consensus series exists; we say so.
- Insider open-market net buying (90d): +0.5. Grants/awards excluded.

`healthy` := score > 0 with ≥1 positive component. `deteriorating` :=
score < 0 with ≥2 negative components (or score ≤ −0.5). Else `unknown`.

**Institutional (13F) accumulation is deliberately absent.** Vendor
holder data is a current snapshot without vintage history; using it in a
backtest would leak the future. It joins only via a PIT 13F ingest
(filing-date keyed share counts). FINRA ATS dark volume exists in
`spy_truth.db` for SPY/WMT only — surfaced later per-symbol, never faked.

## 3. Price features (locked presets, `detectors.PRESETS`)

- Near-low: close ≤ 52w-low × 1.10. Drawdown alert: ≥25% below 52w high.
- RS: 63d sym-minus-SPY return; RS slope = OLS slope of sym/SPY ratio
  over 21d & 63d (normalized by level).
- Volume texture: 3d vol-mult vs 20d median; 5d climax flag; down/up-day
  volume ratio (20d).
- Guards: price ≥ $5, 20d dollar volume ≥ $5M, ≥260 bars history.

## 4. The test (locked)

- Event = classification on session T (sampled every 5th session per name
  to bound compute; overlaps disclosed via distinct symbol-date counts).
- Entry **T+1 open** → exit close T+21 / T+63 / T+126. Net of 5bp
  round-trip cost. Benchmark excess = same entry/exit on SPY.
- **Train/test wall: 2024-12-31.** TEST = events after the wall. The
  verdict that counts is TEST-only.
- Primary contrasts: candidate-vs-decline spread (Welch t) and candidate
  excess-vs-benchmark (t vs 0), per horizon.
- Survivorship bias acknowledged: today's liquid universe excludes
  delisted names, which flatters the distress bucket. A graduation claim
  must survive that headwind note, not ignore it.

### Graduation ladder

- **Rung A — Candidate:** TEST spreads positive at 21/63/126d with
  consistent sign vs both decline bucket and benchmark.
- **Rung B — Powered candidate:** TEST spread t → ~1.7+, effect size does
  not halve as data accrues; sign holds in both calendar halves of TEST.
- **Rung C — Edge:** TEST-only t ≥ 2.0 with multiple-comparisons haircut
  (we have one pre-registered family here; keep Bonferroni-ish gut-check).
- **Rung D — Deployed sleeve:** only after C; thin sleeve, distress
  bucket only, decline bucket hard-vetoed, pre-set halt band. Still
  behind the operator approval gate — the scanner ranks, humans decide.

**Kill rule:** if TEST spreads flip sign or collapse toward 0 as data
accrues, the idea goes in the river. No retuning presets, no redefining
"healthy," to rescue it. Changes happen in their own committed turn with
a new lock date.

## 5. Known limitations (stated, not hidden)

1. Analyst channel is a proxy, not vintage consensus revisions.
2. 13F accumulation excluded (no free PIT vintage).
3. Backtest v1 has no peer/sector context → `sector_rotation` inert there.
4. Survivorship bias (see §4).
5. Overlapping sampled events inflate nominal n; judge by distinct counts
   and effect-size stability, per house precedent.

## 5b. Run log (append-only; verdicts recorded, presets untouched)

**2026-12-15 — v1 first run (49-name liquid universe, 534 events, 5bp cost).**

- Plumbing found two data bugs before any verdict was trusted: yfinance
  quarterly history (~5Q) starved YoY, and a NaN close poisoned features.
  Fixed via SEC EDGAR filed-date fundamentals + OHLC cleaning. Presets
  and health scoring were **not** changed to chase a better answer.
- TEST (post-2024-12-31): candidate-vs-decline spreads **negative at all
  horizons** (21d −172bp t=−1.5; 63d −1,007bp t=−5.3; 126d −1,343bp
  t=−5.1). Candidate excess vs SPY also negative at all horizons.
  Train window had ~4 candidates (no power, sign meaningless).
- Audit before accepting: the TEST "decline" bucket is dominated by one
  co-moving episode (TSLA Feb–Jun 2025, mean +42.6% over 126d) and the
  candidate bucket by repeated overlapping prints in a handful of names
  (MSFT/GOOGL/META in the sample). Effective independent n is far below
  nominal n. The one robust positive: **capitulation texture** averaged
  +23.6% (126d, n=68) — consistent with your "sellers exhausted" read,
  but still episode-concentrated.
- **Standing: Rung A NOT reached. Hypothesis as locked does not survive
  first contact.** Recorded, not rescued. The decline-veto still earns
  its keep as a *risk* label (it correctly refuses to call deteriorating
  businesses candidates), but "healthy business at new lows" did not
  separate returns in this window/universe at these horizons.
- Next honest steps (each its own committed turn, new lock if rules
  change): (1) episode-clustered inference (one event per name-episode),
  (2) S&P 500 universe + peer context so sector_rotation actually fires,
  (3) PIT 13F accumulation ingest, (4) capitulation-overlay as its own
  pre-registered hypothesis rather than a post-hoc souvenir.

## 6. Artifacts

- Detectors/taxonomy: `scripts/divergence_scanner/` (pure, unit-tested).
- Live scan: `scripts/scan_new_lows_divergence.py` →
  `outputs/divergence_scan_latest.json` (`sharpedge.divergence_scan.v1`).
- Backtest: `scripts/backtest_new_lows_divergence.py` →
  `outputs/divergence_backtest.json` (`sharpedge.divergence_backtest.v1`).
- Vendor cache: `data/divergence_cache/` (reproducibility; `--no-cache` to refetch).
