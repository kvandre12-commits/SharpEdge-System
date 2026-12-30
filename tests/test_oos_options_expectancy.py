"""Tests for the executable (debit-spread) expectancy MODEL."""

from __future__ import annotations

from scripts.oos_options_expectancy import (
    breakeven_friction,
    net_expectancy,
    spread_pnl_on_debit,
)


def test_pnl_is_linear_in_small_move():
    assert abs(spread_pnl_on_debit(0.1, alpha=3.0) - 0.3) < 1e-12


def test_pnl_loss_capped_at_minus_one():
    # A big adverse move can't lose more than the debit.
    assert spread_pnl_on_debit(-5.0, alpha=3.0) == -1.0


def test_pnl_profit_capped_at_cap():
    assert spread_pnl_on_debit(5.0, alpha=3.0, cap=2.0) == 2.0


def test_breakeven_friction_scales_with_alpha_and_edge():
    # 0.10R mean edge at 3x leverage -> edge dies at 30% friction.
    assert abs(breakeven_friction(0.10, 3.0) - 0.30) < 1e-12


def test_net_expectancy_zero_at_breakeven_friction():
    trades = [{"r_multiple": 0.10} for _ in range(100)]  # tiny moves -> linear
    alpha = 3.0
    bf = breakeven_friction(0.10, alpha)  # 0.30
    s = net_expectancy(trades, alpha, bf)
    assert abs(s["mean_net_on_debit"]) < 1e-9  # exactly breakeven
    # A hair more friction pushes it negative.
    assert net_expectancy(trades, alpha, bf + 0.05)["mean_net_on_debit"] < 0


def test_net_expectancy_winrate():
    trades = [{"r_multiple": 0.2}, {"r_multiple": -0.2}]  # one up, one down
    s = net_expectancy(trades, alpha=3.0, friction=0.05)
    # up: 0.6-0.05=+0.55 (win); down: -0.6->capped? -0.6-0.05=-0.65 (loss)
    assert s["winrate"] == 0.5
