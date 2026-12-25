from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.send_trade_card_to_discord as discord_sender


class SendTradeCardToDiscordTests(unittest.TestCase):
    def test_post_requires_webhook(self) -> None:
        with (
            patch.object(discord_sender, "WEBHOOK", ""),
            patch.object(discord_sender, "DEFAULT_WEBHOOK_FILE", Path("/missing/webhook")),
        ):
            with self.assertRaisesRegex(RuntimeError, "Discord webhook missing"):
                discord_sender._post("hello")

    def test_resolve_webhook_reads_private_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "webhook"
            path.write_text("https://discord.invalid/example\n", encoding="utf-8")
            with patch.object(discord_sender, "WEBHOOK", ""):
                assert discord_sender.resolve_webhook(path) == "https://discord.invalid/example"

    def test_webhook_post_requests_message_receipt(self) -> None:
        url = discord_sender._with_wait("https://discord.com/api/webhooks/1/secret?thread_id=2")
        self.assertIn("thread_id=2", url)
        self.assertIn("wait=true", url)
        self.assertNotIn("wait=false", url)

    def test_message_url_targets_only_one_webhook_message(self) -> None:
        url = discord_sender._message_url(
            "https://discord.com/api/webhooks/1/secret?wait=true",
            "999",
        )
        self.assertEqual(url, "https://discord.com/api/webhooks/1/secret/messages/999")

    def test_send_splits_large_messages(self) -> None:
        posted: list[str] = []
        huge = ("x" * 1200) + "\n" + ("y" * 1200)

        with patch.object(discord_sender, "_post", side_effect=posted.append):
            discord_sender.send(huge)

        self.assertEqual(len(posted), 2)
        self.assertTrue(posted[0].startswith("**(part 1/2)**\n"))
        self.assertTrue(posted[1].startswith("**(part 2/2)**\n"))


if __name__ == "__main__":
    unittest.main()
