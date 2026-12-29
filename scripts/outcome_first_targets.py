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

# v1.1 hardening (2026-12-22, outcome-first skill cycle): the contract id
# stamped on every episode record so future audits know which ruler graded
# it, and the predeclared R-ladder reported alongside the primary race.
# Rungs are a measuring convention fixed BEFORE data — never tune on samples.
OUTCOME_CONTRACT_ID = "1R.v1"
R_LADDER = (0.5, 1.0, 1.5, 2.0)
DEGENERATE_RISK_FRACTION = 0.25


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


def ladder_targets(direction: str, reference, invalidation, *, rungs=R_LADDER):
    """{rung: price} for the predeclared R-ladder; empty if no usable risk."""
    return {
        rung: price
        for rung in rungs
        if (price := primary_target(direction, reference, invalidation, r_multiple=rung)) is not None
    }


def is_degenerate_risk(reference, invalidation, typical_5m_range):
    """True when the card's risk is tiny vs typical 5m range (diagnostic only).

    Predeclared rule (hardening brief, 2026-12-22): risk < 0.25 * median 5m
    range of the session so far. Returns None (UNKNOWN) when any input is
    unusable — never coerced to False. A flag NEVER suppresses grading;
    it only marks the race as noise-dominated on reports.
    """
    ref, inv, rng = _num(reference), _num(invalidation), _num(typical_5m_range)
    if ref is None or inv is None or rng is None or rng <= 0:
        return None
    return abs(ref - inv) < DEGENERATE_RISK_FRACTION * rng
