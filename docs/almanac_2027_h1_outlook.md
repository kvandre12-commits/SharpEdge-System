# SharpEdge × Stock Trader's Almanac 2027 — H1 Outlook (Jan–Jun 2027)

**Ingested:** 2026-12-25 from Kurtis's photos (`/sdcard/DCIM/Camera/20261225_0927xx–0930xx`, 37 frames).
**Code:** `cockpit/almanac_outlook.py` · **Data:** `data/almanac_2027_outlook_h1.json` · **Tests:** `tests/test_almanac_outlook.py`
**Nature:** historical seasonal frequencies from a published almanac. Not a forecast, not investment advice.

## The 2027 setup (pp.10–11, Jeffrey A. Hirsch, May 26 2026)
2027 = **pre-election year** — strongest year of the 4-year cycle (+17.2% avg since 1949,
up 17 of last 19). Almanac base case: **+12–16% full-year 2027** (absent a black-swan event).
Pattern: Q1 volatility/pullback risk → strengthening “Sweet Spot” into year-end highs.
NASDAQ's “Worst Four Months” (Jul–Oct) still applies, just after this H1 window.

## H1 seasonal drift (sum of monthly averages — approximation, not a target)

| Index | All-years H1 | Pre-election H1* | Best month (pre-el.) | Worst month (pre-el.) |
|---|---|---|---|---|
| S&P 500 | +4.3% | **+12.1%** | Jan +4.2% | May −0.1% |
| NASDAQ | +7.6% | **+20.4%** | Jan +7.1% | May +1.5% |
| DJIA | +3.6% | +11.4% | Apr +3.9% | May −0.5% |
| Russell 1000 | +5.3% | +12.3% | Jan +3.7% | May +0.5% |
| Russell 2000 | +6.5% | +15.1% | Jan +4.4% | Jun +2.4% (worst is still positive) |

\*2027 is a pre-election year, so this column is the relevant baseline.

Month-by-month story: **Jan** is the year's tell (Barometer .737; NASDAQ pre-election Jan +7.1%, rank #1).
**Feb** is the weak link in “Best Six Months” (S&P all-years −0.03%). **Mar** strong mid-month, choppy late.
**Apr** = #2 month all-years, ends Best Six Months. **May** = danger gate into Worst Six Months (pre-election S&P −0.1%).
**Jun** quiet (+0.2% S&P all-years) but pre-election Junes rank #5 across the board; Juneteenth shifts monthly
expiration to **Thu Jun 17** (verified in photo crop — book is correct, Friday Jun 18, 2027 is the holiday).

Full per-index rank/up/down/avg/pre-election tables: `monthly_row(month, index)` in the module.

## SharpEdge usage rules
1. Use as a **seasonality prior / context flag**, never as a standalone signal or sizing input.
2. January's Barometer/Trifecta (pp.16–22, photographed: First Five Days, January Barometer, Trifecta, Down-January record) is the H1 confirmation gate — weak January historically vetoes the bullish pre-election script.
3. May–June: respect the “sell in May” seasonality drift only as reduced-conviction context; Almanac's own May note says “better to reposition in May than sell.”
4. Daily D/S/N probabilities in the JSON are **partial** (photographed planner weeks only). Full daily grids are pp.123–130 — not photographed. `daily_probability()` returns `None` rather than guessing.

## Gaps / next photos if we want completeness
- pp.123–130 Market Probability Calendars (daily grids, long-term + 21-yr)
- pp.42–44 one-year seasonal pattern charts (photographed, not digitized)
- pp.94–98 sector seasonalities; pp.151–155 annual highs/lows
- Jul/Aug monthly rows already included (photographed); Sep–Dec not photographed

## Provenance
Photo→page map: Jan p.14, Feb p.24, Mar p.32, Apr p.40, May p.48, Jun p.58, Jul p.66, Aug p.74,
Outlook pp.10–11, Strategy Calendar pp.12–13. One uncertain cell flagged in JSON (Jan R2000 Up reads 37 but 37+21=58 > 48yr sample; likely 27). May/Jun/Aug up+down = sample−1 (partial May 2026 in source data).
