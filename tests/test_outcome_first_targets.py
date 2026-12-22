"""Outcome-first targeting regressions (2026-12-22, Kurtis order).

The graded target must be 1R from the card's own invalidation — fixed before
outcomes are known — never whichever structural level happens to sit nearest.
2026-12-21 is the motivating receipt: bear fired 09:45 @730.46, invalidation
VWAP 732.19 (R=1.73), old first target = premarket low 727.39 (never traded;
session low 728.45) so a right-direction read graded 'invalidation first'.
At 1R (728.73) the same path grades 'target first' (10:09 vs 10:48).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from outcome_first_targets import outcome_first_targets, primary_target


def test_primary_is_one_r_from_own_invalidation():
    assert primary_target("bear", 730.46, 732.19) == pytest.approx(728.73)
    assert primary_target("bull", 737.20, 736.75) == pytest.approx(737.65)


def test_structural_levels_are_stretch_after_primary():
    targets = outcome_first_targets("bear", 730.46, 732.19, [714.69, 727.39])
    assert targets[0] == pytest.approx(728.73)
    assert targets[1:] == [714.69, 727.39]


def test_unfavorable_or_duplicate_structural_levels_dropped():
    targets = outcome_first_targets("bull", 737.20, 736.75, [736.00, 738.86, 738.86])
    assert targets[0] == pytest.approx(737.65)
    assert targets[1:] == [738.86]


def test_missing_or_degenerate_risk_is_fail_honest():
    assert primary_target("bear", 100.0, None) is None
    assert primary_target("bull", 100.0, 100.0) is None
    assert primary_target("neutral", 100.0, 99.0) is None
    assert primary_target("bull", True, 99.0) is None
    assert outcome_first_targets("bear", 100.0, None, [98.0]) == [98.0]


def test_dec21_race_flips_only_because_target_is_outcome_first():
    # Pure path arithmetic on the recorded Dec 21 extremes (no DB): the
    # post-activation low (728.35) crossed 1R 728.73 but never 727.39, while
    # the post-activation high (733.10) crossed invalidation 732.19 later.
    low, inv = 728.35, 732.19
    assert low <= primary_target("bear", 730.46, inv)  # 1R target traded
    assert low > 727.39  # old structural target never traded
