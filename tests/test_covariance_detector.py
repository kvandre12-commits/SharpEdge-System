"""Covariance (team drive) detector: pure-function tests, synthetic tape."""
import math
import random
import unittest

from setups import detect_covariance, read_covariance_state


def _bars(closes, start_minute=570):
    return [(start_minute + i, c, c, c, c, 1000) for i, c in enumerate(closes)]


def _correlated(seed_shared=3, seed_noise=11, noise=0.0002, n=90):
    """Three symbols sharing one shock stream (+ tiny idiosyncratic noise)."""
    shared_rng = random.Random(seed_shared)
    shared = [shared_rng.gauss(0, 0.001) for _ in range(n)]
    closes = {}
    for si, sym in enumerate(("SPY", "QQQ", "NVDA")):
        rng = random.Random(seed_noise + si)
        price, cs = 500.0 + si * 10, []
        for i in range(n + 1):
            price *= math.exp(shared[min(i, n - 1)] + rng.gauss(0, noise))
            cs.append(price)
        closes[sym] = _bars(cs)
    return closes


class CovarianceStateTests(unittest.TestCase):
    def test_team_drive_when_symbols_move_together(self) -> None:
        st = read_covariance_state(_correlated())
        self.assertEqual(st["state"], "TEAM_DRIVE")
        self.assertGreaterEqual(st["avg_corr"], 0.70)
        self.assertEqual(st["overlap_minutes"], 60)  # window-capped trailing bars

    def test_freelance_when_one_symbol_diverges(self) -> None:
        closes = _correlated()
        # NVDA breaks away: add a strong idiosyncratic ramp mid-window.
        nv = [c for (_, _, _, _, c, _) in closes["NVDA"]]
        for i in range(91):
            if 40 <= i < 70:
                nv[i] *= 1.004 ** (i - 39)
            elif i >= 70:
                nv[i] *= 1.004 ** 30 * (0.996 ** (i - 69))
        closes["NVDA"] = _bars(nv)
        st = read_covariance_state(closes)
        self.assertIn(st["state"], ("FREELANCE", "MIXED_DRIVE"))
        self.assertLess(st["avg_corr"], 0.70)

    def test_split_squad_when_symbols_oppose(self) -> None:
        # Opposition via mirrored shocks (distinct seeds): QQQ = -SPY shocks.
        shock_rng = random.Random(9)
        shocks = [shock_rng.gauss(0, 0.001) for _ in range(91)]

        def walk(sign, seed):
            rng = random.Random(seed)
            price, cs = 500.0, []
            for i in range(91):
                price *= math.exp(sign * shocks[i] + rng.gauss(0, 0.0002))
                cs.append(price)
            return _bars(cs)

        closes = {"SPY": walk(1.0, 21), "QQQ": walk(-1.0, 22), "NVDA": walk(-1.0, 23)}
        st = read_covariance_state(closes)
        self.assertEqual(st["state"], "SPLIT_SQUAD")
        self.assertLessEqual(st["avg_corr"], -0.20)

    def test_insufficient_data_is_unknown_and_card_none(self) -> None:
        short = {"SPY": _bars([500.0] * 11), "QQQ": _bars([500.0] * 11)}
        st = read_covariance_state(short)
        self.assertEqual(st["state"], "unknown")
        self.assertIsNone(detect_covariance(short))

    def test_missing_symbol_degrades(self) -> None:
        only_spy = {"SPY": _bars([500.0] * 91)}
        st = read_covariance_state(only_spy)
        self.assertEqual(st["state"], "unknown")

    def test_flat_prices_do_not_fabricate_correlation(self) -> None:
        flat = {s: _bars([500.0] * 91) for s in ("SPY", "QQQ", "NVDA")}
        st = read_covariance_state(flat)
        self.assertEqual(st["state"], "unknown")

    def test_card_shape_and_vol_annotation(self) -> None:
        card = detect_covariance(_correlated(), {"volatility_state": "expansion"})
        self.assertIsNotNone(card)
        self.assertEqual(card["tag"], "COVARIANCE TEAM_DRIVE")
        self.assertIn("best friend", card["bias"])
        self.assertEqual(card["kind"], "info")
        self.assertIn("covariance", card)


if __name__ == "__main__":
    unittest.main()
