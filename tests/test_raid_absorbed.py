"""Liquidity-raid-absorbed detector: synthetic tape tests.

Doctrine under test: someone pushes price DOWN to the level they want to
buy at (or UP to where they want to sell). The tell that they got filled
and absorbed: heavy-volume stab through the level that fails to follow
through and reclaims fast. Follow the absorber, not the push.
"""
import unittest

from setups import detect_raid_absorbed


def _bars(rows):
    """rows: list of (minute, open, high, low, close, volume)."""
    return [(m, o, h, l, c, v) for (m, o, h, l, c, v) in rows]


def _down_raid_tape(climax_vol=3000):
    """Flat base, violent stab below PDL 500.00 on climax volume, fast reclaim."""
    rows = []
    m = 570
    for _ in range(30):
        rows.append((m, 505.0, 506.0, 504.0, 505.0, 1000)); m += 1
    # raid bar: deep stab to 496.00 (below PDL 500) on climax volume
    rows.append((m, 505.0, 505.5, 496.0, 497.0, climax_vol)); m += 1
    # reclaim bar: close back above the level
    rows.append((m, 497.5, 502.5, 497.0, 502.0, 1800)); m += 1
    for _ in range(3):
        rows.append((m, 502.0, 503.0, 501.0, 502.5, 1000)); m += 1
    return _bars(rows)


def _up_raid_tape(climax_vol=3000):
    rows = []
    m = 570
    for _ in range(30):
        rows.append((m, 505.0, 506.0, 504.0, 505.0, 1000)); m += 1
    rows.append((m, 505.0, 514.0, 504.5, 513.0, climax_vol)); m += 1  # spike above PDH 510
    rows.append((m, 512.5, 513.0, 507.5, 508.0, 1800)); m += 1  # rejection back below
    for _ in range(3):
        rows.append((m, 508.0, 509.0, 507.0, 508.5, 1000)); m += 1
    return _bars(rows)


LEVELS = {"ORL": 490.0, "PDL": 500.0, "ORH": 520.0, "PDH": 510.0}


class RaidAbsorbedTests(unittest.TestCase):
    def test_downside_raid_absorbed_calls(self) -> None:
        card = detect_raid_absorbed(
            _down_raid_tape(), LEVELS,
            op={"put_wall": 498.0, "call_wall": 515.0},
            dealer={"actionable_put_wall_strike": 498.0},
            pa={"vol_mult": 1.0},
        )
        self.assertIsNotNone(card)
        self.assertEqual(card["tag"], "LIQUIDITY RAID ABSORBED")
        self.assertIn("CALLS", card["bias"])
        self.assertEqual(card["raid"]["side"], "downside")
        self.assertGreaterEqual(card["raid"]["climax_x"], 1.8)
        # level 500 vs put wall 498 -> within 0.5%
        self.assertIsNotNone(card["raid"]["wall_prox_pct"])
        self.assertLessEqual(card["raid"]["wall_prox_pct"], 0.50)

    def test_upside_raid_absorbed_puts(self) -> None:
        card = detect_raid_absorbed(
            _up_raid_tape(), LEVELS,
            op={"call_wall": 512.0, "put_wall": 495.0},
            dealer={}, pa={"vol_mult": 1.0},
        )
        self.assertIsNotNone(card)
        self.assertIn("PUTS", card["bias"])
        self.assertEqual(card["raid"]["side"], "upside")

    def test_no_raid_no_card(self) -> None:
        rows = [(570 + i, 505.0, 506.0, 504.0, 505.0, 1000) for i in range(40)]
        card = detect_raid_absorbed(_bars(rows), LEVELS, op={}, dealer={}, pa={})
        self.assertIsNone(card)

    def test_shallow_stab_is_not_a_raid(self) -> None:
        # Tiny 0.02% dip below PDL with reclaim: noise, not a raid.
        rows = []
        m = 570
        for _ in range(30):
            rows.append((m, 505.0, 506.0, 504.0, 505.0, 1000)); m += 1
        rows.append((m, 505.0, 505.2, 499.9, 500.1, 1100)); m += 1
        rows.append((m, 500.5, 502.0, 500.2, 501.5, 1000)); m += 1
        for _ in range(8):
            rows.append((m, 501.5, 502.5, 501.0, 502.0, 1000)); m += 1
        card = detect_raid_absorbed(_bars(rows), LEVELS, op={}, dealer={}, pa={})
        self.assertIsNone(card)

    def test_missing_inputs_fail_soft(self) -> None:
        self.assertIsNone(detect_raid_absorbed([], {}, op=None, dealer=None, pa=None))
        self.assertIsNone(detect_raid_absorbed(_down_raid_tape(), {}, op=None, dealer=None, pa=None) or None)


if __name__ == "__main__":
    unittest.main()
