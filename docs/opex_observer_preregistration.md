# Structural Expiry Observer v1 — Preregistration

Status: **research only; no execution authority**

## Isolation boundary

The observer MUST NOT write `outputs/signal.json`, invoke a webhook, alter an
activation card, participate in `decide()`, or gate an existing signal. Its only
mutable artifacts live under `outputs/opex_observer/`; immutable evidence lives
under `data/opex_observer/`.

## Falsifiable hypothesis

The magnitude and composition of estimated expiring gamma exposure explain
closing proximity to a predeclared candidate pin more effectively out of sample
than a naked expiration-calendar indicator.

Expiration is the calendar label. Estimated exposure composition is the proposed
mechanism. Open interest does not reveal dealer direction, and GEX is an
assumption-dependent proxy rather than observed dealer inventory.

## Point-in-time rule

Published morning open interest normally represents the prior session's close.
Every observation MUST carry distinct values for:

- OI source session;
- provider publication time, when known;
- SharpEdge receipt time; and
- observation time.

The estimator MUST reject `oi_source_session >= observation_session`. Recording
a warning is not sufficient. When the provider supplies no trustworthy OI as-of
field, the source session must be supplied explicitly and the limitation retained.

## Frozen estimator v1

Version: `opex-gex-proxy-v1`

For each strike:

```text
call_component = call_gamma * call_open_interest
put_component  = put_gamma  * put_open_interest
signed_proxy   = sum(call_component) - sum(put_component)
gross_proxy    = sum(call_component + put_component)
```

The candidate pin is the strike with maximum gross proxy for the monthly expiry.
This convention is frozen before outcomes are examined. Its sign MUST NOT be
reinterpreted as observed dealer direction, and it MUST NOT be flipped after
seeing results.

The composition feature is the expiring expiry's share of gross proxy across the
expiry plus the following 35 calendar days. A roll requires longitudinal evidence;
expiry alone never implies that exposure disappeared.

## Primary outcome

One primary outcome is graded first:

```text
absolute_close_distance_from_frozen_pin_bps =
    abs(official_close - frozen_candidate_pin) / frozen_observation_spot * 10,000
```

The candidate pin and observation spot are frozen before the official close is
known. The canonical primary-study observation time is **09:45 ET**; snapshots
from any other minute are retained as research observations but MUST NOT enter
the primary test or be graded as primary outcomes. Intraday range, realized
volatility, break continuation, and following-day behavior are secondary and
cannot rescue a failed primary result.

## Comparison design

Compare, out of sample:

1. confounder-only baseline;
2. baseline plus naked OPEX indicator;
3. baseline plus estimated exposure composition; and
4. baseline plus both.

Match or adjust for confounders such as volatility regime, verified macro-event
status, weekday, and recent behavior. Do **not** match on estimated gamma or
exposure composition, because that would partially match away the mechanism.

No result promotes into the activation pipeline unless the exposure model beats
the naked calendar flag out of sample and integration receives explicit approval.
Friday's expiration is an observation to record, not a rule to trade.
