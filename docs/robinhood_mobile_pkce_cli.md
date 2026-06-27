# Robinhood OAuth PKCE Example for a Mobile CLI Client

```bash
python scripts/utils/robinhood_pkce_mobile_cli_example.py init
python scripts/utils/robinhood_pkce_mobile_cli_example.py exchange
```

This is a stdlib-only example for a beta-phase mobile CLI flow.
It is intentionally manual and conservative:

- generate PKCE verifier / challenge / state
- print the authorize URL
- let the operator approve in a browser
- paste the final redirect URL back into the CLI
- exchange the code for tokens

## Why manual paste-back?

For a mobile CLI / Termux-style beta flow, manual paste-back is simpler than
trying to own local callback listeners, app deep links, or browser-session
handoff before the auth path is fully stable.

## Suggested redirect URI

```text
http://127.0.0.1:3000/callback
```

Observed Robinhood endpoints:

- auth: `https://robinhood.com/oauth`
- token: `https://api.robinhood.com/oauth2/token/`
- registration: `https://agent.robinhood.com/oauth/trading/register`
- MCP transport: `https://agent.robinhood.com/mcp/trading`

Observed fixed public client id from the registration endpoint:

```text
LtLiNmbs9owbYfWgBlC68Z2VujIPuvGoAiSYr8xW
```

## Example flow

### 1) Generate PKCE bundle and auth URL

```bash
python scripts/utils/robinhood_pkce_mobile_cli_example.py init \
  --redirect-uri http://127.0.0.1:3000/callback
```

This writes state to:

- `outputs/robinhood_pkce_state.json`

### 2) Open the printed URL

Sign in and approve in the browser.

### 3) Paste the redirected URL back

```bash
python scripts/utils/robinhood_pkce_mobile_cli_example.py exchange
```

Or pass it directly:

```bash
python scripts/utils/robinhood_pkce_mobile_cli_example.py exchange \
  --redirect-url 'http://127.0.0.1:3000/callback?code=...&state=...'
```

## Safety note

This helper is for auth bootstrapping only.
It does not bind the MCP server, submit trades, or bypass the existing
approval-gated beta posture.
