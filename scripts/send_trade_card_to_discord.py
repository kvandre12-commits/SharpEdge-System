import json
import os
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MAX = 1900  # keep buffer under 2000
WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
DEFAULT_WEBHOOK_FILE = Path(__file__).resolve().parents[1] / ".operator" / "discord_webhook_url"


def resolve_webhook(webhook_file: Path | None = None) -> str:
    if WEBHOOK:
        return WEBHOOK
    path = webhook_file or DEFAULT_WEBHOOK_FILE
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def _with_wait(webhook: str) -> str:
    parts = urllib.parse.urlsplit(webhook)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    query = [(key, value) for key, value in query if key != "wait"]
    query.append(("wait", "true"))
    return urllib.parse.urlunsplit((*parts[:3], urllib.parse.urlencode(query), parts.fragment))


def _message_url(webhook: str, message_id: str) -> str:
    parts = urllib.parse.urlsplit(webhook)
    path = f"{parts.path.rstrip('/')}/messages/{message_id}"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _post(content: str, webhook_file: Path | None = None) -> dict:
    webhook = resolve_webhook(webhook_file)
    if not webhook:
        raise RuntimeError("Discord webhook missing")
    payload = json.dumps({"content": content}).encode("utf-8")
    req = urllib.request.Request(
        _with_wait(webhook),
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "SharpEdge-System/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Discord HTTP {e.code}: {body}") from e


def fetch_message(message_id: str, webhook_file: Path | None = None) -> dict:
    webhook = resolve_webhook(webhook_file)
    if not webhook:
        raise RuntimeError("Discord webhook missing")
    req = urllib.request.Request(
        _message_url(webhook, message_id),
        headers={"User-Agent": "SharpEdge-System/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Discord HTTP {e.code}: {body}") from e


def send(msg: str):
    msg = msg.strip()
    if len(msg) <= MAX:
        return _post(msg)

    # Split on lines first (cleaner), then hard-wrap as fallback
    chunks = []
    buf = ""
    for line in msg.splitlines(True):  # keep line breaks
        if len(buf) + len(line) <= MAX:
            buf += line
        else:
            if buf:
                chunks.append(buf.rstrip())
            # if a single line is huge, wrap it
            if len(line) > MAX:
                chunks.extend(textwrap.wrap(line, width=MAX))
                buf = ""
            else:
                buf = line
    if buf:
        chunks.append(buf.rstrip())

    receipts = []
    for i, c in enumerate(chunks, 1):
        prefix = f"**(part {i}/{len(chunks)})**\n" if len(chunks) > 1 else ""
        receipts.append(_post(prefix + c))
    return receipts
