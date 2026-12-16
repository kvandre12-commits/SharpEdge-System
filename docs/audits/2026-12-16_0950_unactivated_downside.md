# Audit — 2026-12-16 09:50 ET downside objective reached, no published activation

**Scope:** audit only. No activation criteria were changed and the established
strategy was not modified. All source receipts are preserved.

## Question

At ~09:50 ET a downside objective was reached with no published activation.
Classify as: correct abstention, delayed evaluation, stale inputs, or
notification failure.

## Evidence

- `outputs/2026-12-16_trade_card_monitor_state.json`
  - `activations: {}` — no bull or bear activation was ever published.
  - `notified_states: ["bear_completed_no_chase_unplanned"]`.
  - `last_notification.checked_at = 2026-12-16T09:50:22-05:00`, `spot 689.69`,
    reason "completion detected with no prior activation on record —
    retrospective note, not a completed trade".
  - `last_delivery.channel = discord` with a receipt id — **notification
    succeeded**.
- Monitor process `11923` running, uptime ~1h (started ~09:45 ET), `--date 2026-12-16`.
- Monitor launch arguments (from `/proc/11923/cmdline`):
  `--pdl 697.33 --pdc 697.43 --pdh 711.64 --downside-intermediate 697.33`.
- Actual daily levels (Yahoo):
  - Dec-14: H **711.64** L **697.33** C **697.43**
  - Dec-15: H 701.89 L 688.45 C **688.57**
  - Dec-16: open 691.12, prev_close 688.57, early low 688.33.
- The monitor's computed fields were fresh (premarket_high 694.47,
  premarket_low 691.56 match today); only the hand-supplied prior-day levels
  were wrong.

## Finding

**Primary classification: STALE INPUTS.** The Dec-16 monitor was launched with
**Dec-14's** prior-day levels (711.64 / 697.33 / 697.43) instead of Dec-15's
(701.89 / 688.45 / 688.57). The `downside_intermediate` (697.33) therefore sat
~6 points **above** the open (691.12) and prev_close (688.57), so price was below
the "objective" from the opening bell.

**The strategy behaved correctly given those inputs (correct abstention):**
- Two post-open 5-minute confirmation closes cannot exist before ~09:40, by
  which time price was already far below the stale 697.33 objective.
- The no-chase guard then correctly refused to publish a late `bear_activated`
  and instead emitted an honest `bear_completed_no_chase_unplanned` retrospective
  note — explicitly "not a completed trade".
- The note was delivered to Discord successfully.

**Ruled out:**
- *Delayed evaluation* — monitor was live and evaluating (09:50:22 receipt);
  a ~09:45 start is immaterial because the stale level was already breached at
  the open.
- *Notification failure* — a Discord receipt is on record.
- *A genuine missed activation* — no valid non-chase entry ever existed; the
  objective was an artifact of the stale level.

## Classification for accounting

Recorded in `unactivated_opportunities` and tagged `stale_inputs_artifact` so it
does not count as a genuine missed-opportunity signal.

## Recommendation (not implemented — audit only)

Input hygiene upstream of the monitor: the prior-day levels fed via CLI must be
the immediately-preceding session's actual values. This is a data-wiring fix,
**not** a change to activation criteria. The no-chase guard and notifier require
no changes.
