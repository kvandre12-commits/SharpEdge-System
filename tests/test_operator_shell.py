from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path

COCKPIT_DIR = Path(__file__).resolve().parents[1] / "cockpit"
if str(COCKPIT_DIR) not in sys.path:
    sys.path.insert(0, str(COCKPIT_DIR))

from operator_shell import build_operator_status, render_operator_shell  # noqa: E402


class OperatorShellTests(unittest.TestCase):
    def test_status_exposes_gate_freshness_and_nerv_health(self) -> None:
        now = dt.datetime(2026, 11, 26, 16, 0, tzinfo=dt.UTC)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "outputs/nerv_cockpit_standard").mkdir(parents=True)
            (root / "outputs/signal.json").write_text(
                json.dumps(
                    {
                        "spot": 716.7,
                        "day_chg": -0.29,
                        "trade_permission": {
                            "trade_gate": "BLOCK",
                            "trade_permission_score": 59,
                            "bias": "PUTS",
                            "setup_conviction": {"setup_tag": "UPSIDE EXHAUSTION"},
                        },
                        "source_freshness": {
                            "price": {
                                "provider": "yahoo",
                                "last_bar_utc": "2026-11-26T15:55:00+00:00",
                            },
                            "live_quote": {"market_status": "REG_MKT"},
                            "options": {"provider": "cboe", "available": False},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "outputs/nerv_cockpit_standard/nerv_options_snapshot.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "quote_count": 2610,
                            "error_count": 0,
                            "fetch_timestamp": "2026-11-26T15:58:00+00:00",
                            "data_mode": "research",
                        }
                    }
                ),
                encoding="utf-8",
            )

            status = build_operator_status(root, now=now)

        self.assertEqual(status["gate"], "BLOCK")
        self.assertEqual(status["gate_tone"], "block")
        self.assertEqual(status["bias"], "PUTS")
        self.assertEqual(status["nerv_quotes"], 2610)
        self.assertFalse(status["price_stale"])
        self.assertFalse(status["nerv_stale"])
        self.assertEqual(status["health"], "DEGRADED")
        self.assertIn("CBOE offline", status["health_notes"])

    def test_missing_inputs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            status = build_operator_status(Path(directory))

        self.assertEqual(status["gate"], "BLOCK")
        self.assertTrue(status["price_stale"])
        self.assertTrue(status["nerv_stale"])
        self.assertEqual(status["health"], "DEGRADED")

    def test_shell_has_professional_views_and_polling(self) -> None:
        html = render_operator_shell(
            {
                "gate": "BLOCK",
                "gate_tone": "block",
                "health": "GOOD",
                "health_notes": [],
            },
            poll_seconds=5,
        )

        self.assertIn("SharpEdge Live Desk", html)
        self.assertIn('data-view="split"', html)
        self.assertIn('data-view="options"', html)
        self.assertIn("operator_status.json", html)
        self.assertNotIn('http-equiv="refresh"', html)


if __name__ == "__main__":
    unittest.main()
