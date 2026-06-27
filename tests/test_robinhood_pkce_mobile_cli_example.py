from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.utils import robinhood_pkce_mobile_cli_example as pkce


class RobinhoodPkceMobileCliExampleTests(unittest.TestCase):
    def test_code_challenge_matches_known_value(self) -> None:
        verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        challenge = pkce.generate_code_challenge(verifier)
        self.assertEqual(challenge, "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")

    def test_build_authorize_url_contains_expected_params(self) -> None:
        url = pkce.build_authorize_url(
            client_id="client123",
            redirect_uri="http://127.0.0.1:3000/callback",
            scope="internal",
            code_challenge="challenge123",
            state="state123",
        )

        self.assertIn("response_type=code", url)
        self.assertIn("client_id=client123", url)
        self.assertIn("redirect_uri=http%3A%2F%2F127.0.0.1%3A3000%2Fcallback", url)
        self.assertIn("code_challenge=challenge123", url)
        self.assertIn("code_challenge_method=S256", url)
        self.assertIn("state=state123", url)

    def test_extract_code_and_state_reads_redirect_url(self) -> None:
        code, state, error = pkce.extract_code_and_state(
            "http://127.0.0.1:3000/callback?code=abc123&state=xyz789"
        )
        self.assertEqual(code, "abc123")
        self.assertEqual(state, "xyz789")
        self.assertIsNone(error)

    def test_command_exchange_rejects_state_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "state.json"
            state_file.write_text(
                json.dumps(
                    {
                        "client_id": "client123",
                        "redirect_uri": "http://127.0.0.1:3000/callback",
                        "code_verifier": "verifier123",
                        "state": "expected",
                        "token_endpoint": "https://example.com/token",
                    }
                ),
                encoding="utf-8",
            )
            args = pkce.build_parser().parse_args(
                [
                    "exchange",
                    "--state-file",
                    str(state_file),
                    "--redirect-url",
                    "http://127.0.0.1:3000/callback?code=abc&state=wrong",
                ]
            )
            result = args.func(args)

        self.assertEqual(result, 1)

    def test_command_exchange_calls_token_exchange(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "state.json"
            state_file.write_text(
                json.dumps(
                    {
                        "client_id": "client123",
                        "redirect_uri": "http://127.0.0.1:3000/callback",
                        "code_verifier": "verifier123",
                        "state": "expected",
                        "token_endpoint": "https://example.com/token",
                    }
                ),
                encoding="utf-8",
            )
            args = pkce.build_parser().parse_args(
                [
                    "exchange",
                    "--state-file",
                    str(state_file),
                    "--redirect-url",
                    "http://127.0.0.1:3000/callback?code=abc&state=expected",
                ]
            )
            with patch.object(
                pkce,
                "exchange_code_for_token",
                return_value={"access_token": "token123"},
            ) as mock_exchange:
                result = args.func(args)

        self.assertEqual(result, 0)
        mock_exchange.assert_called_once_with(
            code="abc",
            client_id="client123",
            redirect_uri="http://127.0.0.1:3000/callback",
            code_verifier="verifier123",
            token_endpoint="https://example.com/token",
        )


if __name__ == "__main__":
    unittest.main()
