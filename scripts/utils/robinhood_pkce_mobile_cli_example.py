#!/usr/bin/env python3
"""Example Robinhood OAuth PKCE flow for a mobile CLI client.

This is a deliberately small, stdlib-only helper for beta-phase manual auth.
It does not auto-launch the full MCP flow or place trades. It only helps a
mobile CLI client:

1. generate a PKCE verifier/challenge pair
2. build an authorization URL
3. parse a pasted redirect URL
4. exchange an authorization code for tokens

Observed Robinhood metadata as of 2026-06-10:
- auth endpoint: https://robinhood.com/oauth
- token endpoint: https://api.robinhood.com/oauth2/token/
- client id from registration endpoint: LtLiNmbs9owbYfWgBlC68Z2VujIPuvGoAiSYr8xW
- token endpoint auth method: none
- PKCE challenge method: S256
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CLIENT_ID = "LtLiNmbs9owbYfWgBlC68Z2VujIPuvGoAiSYr8xW"
DEFAULT_AUTH_ENDPOINT = "https://robinhood.com/oauth"
DEFAULT_TOKEN_ENDPOINT = "https://api.robinhood.com/oauth2/token/"
DEFAULT_SCOPE = "internal"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:3000/callback"
DEFAULT_STATE_FILE = Path("outputs/robinhood_pkce_state.json")


def generate_code_verifier(num_bytes: int = 48) -> str:
    return secrets.token_urlsafe(num_bytes).rstrip("=")


def generate_code_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def generate_state(num_bytes: int = 24) -> str:
    return secrets.token_urlsafe(num_bytes).rstrip("=")


def build_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    scope: str,
    code_challenge: str,
    state: str,
    auth_endpoint: str = DEFAULT_AUTH_ENDPOINT,
) -> str:
    query = urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": scope,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "state": state,
        }
    )
    return f"{auth_endpoint}?{query}"


def extract_code_and_state(
    redirect_url: str,
) -> tuple[str | None, str | None, str | None]:
    parsed = urllib.parse.urlparse(redirect_url.strip())
    query = urllib.parse.parse_qs(parsed.query)
    code = query.get("code", [None])[0]
    state = query.get("state", [None])[0]
    error = query.get("error", [None])[0]
    return code, state, error


def save_state_bundle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_state_bundle(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def exchange_code_for_token(
    *,
    code: str,
    client_id: str,
    redirect_uri: str,
    code_verifier: str,
    token_endpoint: str = DEFAULT_TOKEN_ENDPOINT,
) -> dict[str, Any]:
    form = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        token_endpoint,
        data=form,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"token exchange failed: status={exc.code} body={body}"
        ) from exc


def command_init(args: argparse.Namespace) -> int:
    verifier = generate_code_verifier()
    challenge = generate_code_challenge(verifier)
    state = generate_state()
    authorize_url = build_authorize_url(
        client_id=args.client_id,
        redirect_uri=args.redirect_uri,
        scope=args.scope,
        code_challenge=challenge,
        state=state,
        auth_endpoint=args.auth_endpoint,
    )
    bundle = {
        "client_id": args.client_id,
        "redirect_uri": args.redirect_uri,
        "scope": args.scope,
        "state": state,
        "code_verifier": verifier,
        "code_challenge": challenge,
        "authorize_url": authorize_url,
        "auth_endpoint": args.auth_endpoint,
        "token_endpoint": args.token_endpoint,
    }
    save_state_bundle(args.state_file, bundle)

    print("ROBINHOOD PKCE INIT")
    print(f"state_file: {args.state_file}")
    print(f"redirect_uri: {args.redirect_uri}")
    print("\nOpen this URL in a browser and sign in:\n")
    print(authorize_url)
    print("\nAfter approval, paste the full redirect URL into the exchange step.")
    return 0


def command_exchange(args: argparse.Namespace) -> int:
    bundle = load_state_bundle(args.state_file)
    redirect_url = args.redirect_url or input("Paste full redirect URL: ").strip()
    code, returned_state, error = extract_code_and_state(redirect_url)

    if error:
        print(f"oauth_error={error}", file=sys.stderr)
        return 1
    if not code:
        print("No authorization code found in redirect URL.", file=sys.stderr)
        return 1
    if returned_state != bundle.get("state"):
        print("State mismatch. Refusing token exchange.", file=sys.stderr)
        return 1

    token_payload = exchange_code_for_token(
        code=code,
        client_id=str(bundle["client_id"]),
        redirect_uri=str(bundle["redirect_uri"]),
        code_verifier=str(bundle["code_verifier"]),
        token_endpoint=str(bundle["token_endpoint"]),
    )
    print(json.dumps(token_payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Example Robinhood OAuth PKCE flow for a mobile CLI client."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init", help="Generate PKCE state and print auth URL."
    )
    init_parser.add_argument("--client-id", default=DEFAULT_CLIENT_ID)
    init_parser.add_argument("--auth-endpoint", default=DEFAULT_AUTH_ENDPOINT)
    init_parser.add_argument("--token-endpoint", default=DEFAULT_TOKEN_ENDPOINT)
    init_parser.add_argument("--scope", default=DEFAULT_SCOPE)
    init_parser.add_argument("--redirect-uri", default=DEFAULT_REDIRECT_URI)
    init_parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
    init_parser.set_defaults(func=command_init)

    exchange_parser = subparsers.add_parser(
        "exchange",
        help="Parse redirect URL and exchange code for tokens.",
    )
    exchange_parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
    exchange_parser.add_argument("--redirect-url")
    exchange_parser.set_defaults(func=command_exchange)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
