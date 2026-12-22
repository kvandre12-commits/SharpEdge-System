"""Shared outcome-first target targeting for trade cards (2026-12-22, Kurtis order).

Pre-fix, the graded first target was wherever the nearest prior-day / premarket
level happened to sit — 0.04pt to 4.09pt away on the same scoreboard, and
714.69 (15.8pt away) as the nominal first bear target on 2026-12-21. In chop
the direction could be right (MFE +2.11pt) while the race was graded a loss:
that target was never touched and the VWAP invalidation hit first.

Outcome-first rule, fixed BEFORE outcomes are known (no hindsight):
  primary target = entry +/- 1R, where R = |entry - invalidation| from the
  card's own pre-committed invalidation. The target-before-invalidation race
  then measures direction, not level-placement luck.

Structural levels (gap fill, PDH/PDL, premarket extremes) remain in the card
as stretch objectives, listed after the primary, for operator context only.
They never grade the episode.

Edge cases are fail-honest: missing/invalid invalidation or non-positive risk
-> no primary target (None); callers must not invent one.
"""
from __future__ import annotations

PRIMARY_R_MULTIPLE = 1.0


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def primary_target(direction: str, reference, invalidation, *, r_multiple: float = PRIMARY_R_MULTIPLE):
    """Entry +/- r_multiple*R; None when the card carries no usable risk."""
    ref, inv = _num(reference), _num(invalidation)
    if ref is None or inv is None or direction not in ("bull", "bear"):
        return None
    risk = abs(ref - inv)
    if risk <= 0:
        return None
    return ref + r_multiple * risk if direction == "bull" else ref - r_multiple * risk


def outcome_first_targets(direction: str, reference, invalidation, structural=(), *, r_multiple: float = PRIMARY_R_MULTIPLE):
    """[primary 1R, *structural stretch levels in given order, de-duplicated].

    Structural levels are kept only when strictly favorable vs the reference
    (they were already in that direction historically; re-checking keeps this
    helper safe for any caller). Order matters: index 0 is the graded target.
    """
    primary = primary_target(direction, reference, invalidation, r_multiple=r_multiple)
    ref = _num(reference)
    out = [primary] if primary is not None else []
    if ref is not None and direction in ("bull", "bear"):
        for raw in structural or ():
            level = _num(raw)
            if level is None or (direction == "bull" and level <= ref) or (direction == "bear" and level >= ref):
                continue
            if level not in out:
                out.append(level)
    return out
