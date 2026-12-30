from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.daily_objectives as objectives


class DailyObjectivesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = dt.date(2099, 1, 2)
        self._tmp = tempfile.TemporaryDirectory()
        self.output_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_plan_has_schema_and_date(self) -> None:
        plan = objectives.empty_plan(self.date)
        self.assertEqual(plan["schema"], objectives.SCHEMA)
        self.assertEqual(plan["date"], "2099-01-02")
        self.assertEqual(plan["levels"], [])
        self.assertEqual(plan["objectives"], [])

    def test_add_level_rejects_unknown_kind(self) -> None:
        plan = objectives.empty_plan(self.date)
        with self.assertRaisesRegex(ValueError, "level kind must be"):
            objectives.add_level(plan, "SPY", "banana", 1.0)

    def test_add_level_normalises_symbol_and_price(self) -> None:
        plan = objectives.empty_plan(self.date)
        objectives.add_level(plan, "spy", "resistance", "605", note="gap")
        level = plan["levels"][0]
        self.assertEqual(level["symbol"], "SPY")
        self.assertEqual(level["price"], 605.0)
        self.assertFalse(level["hit"])

    def test_mark_objective_out_of_range_raises(self) -> None:
        plan = objectives.empty_plan(self.date)
        objectives.add_objective(plan, "do the thing")
        with self.assertRaisesRegex(IndexError, "no objective #2"):
            objectives.mark_objective(plan, 2)

    def test_mark_round_trip_toggles_flags(self) -> None:
        plan = objectives.empty_plan(self.date)
        objectives.add_objective(plan, "patience")
        objectives.mark_objective(plan, 1, done=True)
        self.assertTrue(plan["objectives"][0]["done"])
        objectives.mark_objective(plan, 1, done=False)
        self.assertFalse(plan["objectives"][0]["done"])

    def test_save_and_load_is_idempotent(self) -> None:
        plan = objectives.empty_plan(self.date)
        objectives.add_objective(plan, "keep notes")
        objectives.save_plan(self.output_dir, plan)
        reloaded = objectives.load_plan(self.output_dir, self.date)
        self.assertEqual(reloaded["objectives"][0]["text"], "keep notes")
        self.assertIsNotNone(reloaded["updated_at"])

    def test_render_shows_ascii_checkboxes_and_progress(self) -> None:
        plan = objectives.empty_plan(self.date)
        objectives.add_objective(plan, "wait for range")
        objectives.add_objective(plan, "size down")
        objectives.mark_objective(plan, 1)
        text = objectives.render(plan)
        self.assertIn("[x] wait for range", text)
        self.assertIn("[ ] size down", text)
        self.assertIn("1/2 objectives done", text)

    def test_post_is_idempotent_until_again(self) -> None:
        plan = objectives.empty_plan(self.date)
        objectives.save_plan(self.output_dir, plan)
        with patch.object(objectives, "send_discord", return_value={"id": "1"}) as sender:
            first = objectives.post_plan(self.output_dir, plan)
            second = objectives.post_plan(self.output_dir, plan)
            third = objectives.post_plan(self.output_dir, plan, again=True)
        self.assertEqual(first["result"], "posted")
        self.assertEqual(second["result"], "already_posted")
        self.assertEqual(third["result"], "posted")
        self.assertEqual(sender.call_count, 2)
        receipt = objectives.receipt_path(self.output_dir, self.date)
        self.assertTrue(receipt.is_file())
        self.assertIn("discord", json.loads(receipt.read_text()))


if __name__ == "__main__":
    unittest.main()
