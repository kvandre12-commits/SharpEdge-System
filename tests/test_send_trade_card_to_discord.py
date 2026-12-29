from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import scripts.send_trade_card_to_discord as discord_sender


def test_resolve_webhook_reads_private_file(tmp_path: Path) -> None:
    webhook_file = tmp_path / "discord_webhook_url"
    webhook_file.write_text("https://discord.invalid/example\n", encoding="utf-8")

    with patch.object(discord_sender, "WEBHOOK", ""):
        assert (
            discord_sender.resolve_webhook(webhook_file)
            == "https://discord.invalid/example"
        )


def test_post_fails_clearly_when_webhook_is_missing(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing"

    with (
        patch.object(discord_sender, "WEBHOOK", ""),
        patch.object(discord_sender, "DEFAULT_WEBHOOK_FILE", missing_file),
        pytest.raises(RuntimeError, match="Discord webhook missing"),
    ):
        discord_sender._post("hello")
