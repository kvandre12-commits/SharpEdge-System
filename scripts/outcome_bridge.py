#!/usr/bin/env python3
"""Outcome read-back bridge: screenshots + episode ledger -> operator actions.

Kurtis takes Robinhood screenshots; the market ledger (episode_ledger.py)
records what the monitor knew; this bridge connects them WITHOUT ever
inventing a fill. Design laws:

* Read-only by default. Nothing is applied unless --apply is passed AND
  the parse is confident AND an episode matches unambiguously.
* Ambiguous or low-confidence parses land in a review inbox
  (outputs/outcome_review.json) for a human to confirm or reject.
  A human decision is recorded with its source, never rewritten as OCR.
  Chart screens (OHLC/about blocks with no action, order price, spread,
  or position return) are classified non-fill and skipped outright --
  Kurtis's Robinhood shots are mostly chart/position screens, e.g. a
  held "SPY 702/701 Puts debit spread" or a pending "$0.46 Limit" order.
  Position/pending screens stage for human confirm; they never auto-apply.
* Money fields only: contract symbol, action, entry/exit/realized P&L.
  Account numbers, balances, and other P&L-adjacent PII are never
  extracted, stored, or posted anywhere. Raw OCR text is kept ONLY in
  the local review queue (never sent to Discord, never logged remotely).
* Discord is write-only here (webhook POST via send_trade_card_to_discord).
  The bridge posts settlement reports INTO the same channel the cards
  already go to -- it never reads the channel, and needs no bot token.
* Voice/TTS is an opt-in spoken mirror (termux-tts-speak). Off by default;
  the cockpit "voices" are advisory reads, not audio, and are untouched.
* Email: no inbox access. If Kurtis ever saves a Robinhood email as .eml
  into the mail drop folder, --mail can parse it the same conservative
  way. Gmail IMAP would need an app password in .operator/ (not built;
  fail-closed) because Robinhood trade emails give no reliable ETA --
  statements land next business day, confirmations vary from minutes
  to overnight, and only the screenshot is ever instant.

Sources:
  screenshots : ~/storage/dcim/Screenshots + ~/storage/pictures/Screenshots
                (Robinhood app-tagged files preferred, filename date used
                only as a tie-breaker -- content always wins over name)
  ledger      : data/spy_truth.db signal_episodes + episode_outcomes
  inbox       : outputs/outcome_review.json (staged, human-confirmed)
  writer      : episode_operator_actions via episode_ledger.connect()

Usage:
  python3 scripts/outcome_bridge.py --scan                 # dry-run scan
  python3 scripts/outcome_bridge.py --scan --only-newest 4 # bounded proof scan
  python3 scripts/outcome_bridge.py --scan --apply         # apply confident matches
  python3 scripts/outcome_bridge.py --report [--discord]   # settlement report
  python3 scripts/outcome_bridge.py --inbox                # show review queue
  python3 scripts/outcome_bridge.py --confirm IDX --action took --entry 1.20 --exit 1.55
  python3 scripts/outcome_bridge.py --reject IDX
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ET = ZoneInfo("America/New_York")
SCHEMA_NAME = "sharpedge.outcome_bridge.v1"

SHOT_DIRS = [
    Path.home() / "storage" / "dcim" / "Screenshots",
    Path.home() / "storage" / "pictures" / "Screenshots",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_DB = ROOT / "data" / "spy_truth.db"
DEFAULT_REVIEW = ROOT / "outputs" / "outcome_review.json"
DEFAULT_STATE = ROOT / "outputs" / "outcome_bridge_state.json"
DEFAULT_MAIL_DIR = ROOT / "data" / "outcome_mail"

# A confident parse needs at least this much of: instrument, action, money.
MIN_CONFIDENT_SCORE = 0.70
# Price proximity (entry vs episode reference) within this % counts as a match.
PRICE_MATCH_PCT = 2.0
# Episode match window: fill must be after observed_at, within this many hours.
MATCH_WINDOW_HOURS = 26

# --------------------------------------------------------------------------
# OCR (tesseract via subprocess; pytesseract optional). Returns (text, ok).
# A 0-byte / unreadable head (Android scoped-storage placeholders) fails soft.
# --------------------------------------------------------------------------

def ocr_image(path: Path) -> tuple[str, str]:
    """Return (text, status). status: ok | unreadable | no_ocr | empty."""
    try:
        head = path.read_bytes()[:16]
    except OSError:
        return "", "unreadable"
    if not head or head == b"\x00" * 16:
        return "", "unreadable"
    if shutil.which("tesseract"):
        try:
            done = subprocess.run(
                ["tesseract", str(path), "stdout", "--psm", "6"],
                capture_output=True, text=True, timeout=25, check=False,
            )
            text = (done.stdout or "").strip()
            return (text, "ok" if text else "empty")
        except (OSError, subprocess.TimeoutExpired):
            return "", "no_ocr"
    try:  # pragma: no cover - environment dependent
        import pytesseract  # type: ignore

        from PIL import Image  # type: ignore

        return pytesseract.image_to_string(Image.open(path)).strip(), "ok"
    except Exception:
        return "", "no_ocr"


# --------------------------------------------------------------------------
# Parsing. Conservative regexes over OCR text. Money/contract fields only.
# Never matches account numbers: requires label context (price/$/buy/sell).
# --------------------------------------------------------------------------

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}

_OCC_RE = re.compile(
    r"\b([A-Z]{1,5})\s*(\d{2})(\d{2})(\d{2})\s*([CP])\s*\$?(\d+(?:\.\d+)?)\b")
_OCC_LOOSE_RE = re.compile(
    r"\b([A-Z]{1,5})\s+(\d{1,2}/\d{1,2}(?:/\d{2,4})?)\s+(\d+(?:\.\d+)?)\s*(CALL|PUT)\b", re.I)
_EQUITY_RE = re.compile(r"\b(SPY|QQQ|NVDA|SMH|WMT)\b")
_ACTION_RE = re.compile(r"\b(BUY|SELL|BOUGHT|SOLD|BUY TO OPEN|SELL TO CLOSE|BTO|STC)\b", re.I)
_MONEY_RE = re.compile(r"\$?\s*(-?\d{1,3}(?:,\d{3})*\.\d{2}|-?\d+\.\d{2})\b")
_PNL_RE = re.compile(
    # "Realized P&L -$24.00" / "Realized gain/loss $24.00": label, then a
    # SHORT non-digit gap (never crossing another money value), optional $,
    # optional sign, amount. Sign BEFORE $ (-$24) is the Robinhood form.
    r"(?:realized|profit\s*/?\s*loss|p\s*&\s*l|gain\s*/?\s*loss)[^\d\-$]{0,16}?(-?\$?-?[\d,]+\.\d{2})", re.I)
_DATE_RE = re.compile(
    r"\b(Dec|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov)\w*\s+(\d{1,2})(?:,\s*(\d{4}))?\b"
    r"|\b(20\d{2})-(\d{2})-(\d{2})\b|\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", re.I)
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*([AaPp][Mm])\b")
# Robinhood position/pending screens (the shots Kurtis actually takes):
# "SPY 702/ $701 Puts 12/15 - 1 Debit Spread", "SPY $702 / $701 Puts $0.46 Limit",
# "$28.75 (57.29%) Today". Chart screens carry an OHLC block instead.
_SPREAD_RE = re.compile(
    r"\b(SPY|QQQ|NVDA|SMH|WMT)\s*\$?\s*(\d+(?:\.\d+)?)\s*/\s*\$?\s*(\d+(?:\.\d+)?)\s*(CALLS?|PUTS?)\b", re.I)
_ORDER_PRICE_RE = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)\s*(?:Limit|Debit|Credit|Market)\b", re.I)
_RETURN_TODAY_RE = re.compile(r"\$\s*(-?[\d,]+\.\d{2})\s*\(\s*(-?[\d.]+)\s*%\s*\)\s*Today\b", re.I)
_CHART_BLOCK_RE = re.compile(
    r"Open\s*\$[^$]{0,20}Close\s*\$[^$]{0,20}High\s*\$[^$]{0,20}Low\s*\$", re.I | re.S)
_POSITION_LABEL_RE = re.compile(r"\b(pending orders|open options positions)\b", re.I)


def _money_after(text: str, labels: tuple[str, ...]) -> float | None:
    # Label-anchored, currency-first: "Avg Price $1.20" matches; a bare
    # "$1.20" after an OCC symbol (email confirmations) must NOT, because
    # the OCC strike already consumed the nearby digits. The (?:...\$)?
    # group forbids skipping over a $ to reach a later number.
    for m in re.finditer(r"\b(" + "|".join(labels) + r")\b(?:[^\d\-]{0,12}?\$)?\s*(-?[\d,]+\.\d{2})", text, re.I):
        try:
            return float(m.group(2).replace(",", ""))
        except ValueError:
            continue
    return None


def _safe_date(year: int, month: int, day: int) -> dt.date | None:
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def parse_ocr_text(text: str, *, fallback_date: dt.date | None = None,
                   fallback_time: dt.time | None = None) -> dict[str, Any]:
    """Parse ONE screenshot's OCR text into a candidate operator action.

    Returns dict with fields + confidence in [0,1]. Confidence rewards:
    OCC contract symbol (0.35), action verb (0.25), entry price (0.20),
    exit/realized (0.15), parseable date (0.05). Equity-only fills score
    lower (no OCC) and therefore usually stage for human review.
    """
    upper = text.upper()
    contract: str | None = None
    kind = "unknown"
    option_side: str | None = None  # "C" | "P" (tracked, never string-sniffed)
    is_spread = False
    m = _OCC_RE.search(upper)
    if m:
        sym, yy, mm, dd, cp, strike = m.groups()
        contract = f"{sym} {yy}{mm}{dd} {cp} {float(strike):g}"
        kind = "option"
        option_side = cp
    else:
        sm = _SPREAD_RE.search(text)
        if sm:
            sym = sm.group(1).upper()
            cp_word = "CALL" if sm.group(4).upper().startswith("CALL") else "PUT"
            contract = (f"{sym} {float(sm.group(2)):g}/{float(sm.group(3)):g} "
                        f"{cp_word} Spread")
            kind = "option"
            option_side = "C" if cp_word == "CALL" else "P"
            is_spread = True
        else:
            m2 = _OCC_LOOSE_RE.search(text)
            if m2:
                sym = m2.group(1).upper()
                cp_word = m2.group(4).upper()
                contract = f"{sym} {m2.group(2)} {m2.group(3)} {cp_word}"
                kind = "option"
                option_side = "C" if cp_word == "CALL" else "P"
            else:
                em = _EQUITY_RE.search(upper)
                if em:
                    contract = em.group(1)
                    kind = "equity"

    am = _ACTION_RE.search(text)
    action_raw = am.group(1).upper() if am else None
    action = None
    if action_raw:
        action = "buy" if action_raw.startswith(("BUY", "BTO", "BOUGHT")) else "sell"

    entry = _money_after(text, ("avg", "average", "price", "fill", "cost", "entry"))
    if entry is None:
        # Email/order-detail fallback: "Buy to Open $1.20" / "Bought ... $1.20" --
        # the action verb itself anchors the money, OCC digits cannot match.
        entry = _money_after(text, ("buy to open", "sell to close", "bought", "sold"))
    exit_ = _money_after(text, ("exit", "sold at", "proceeds"))
    pnl_m = _PNL_RE.search(text)
    realized = None
    if pnl_m:
        token = pnl_m.group(1).replace("$", "").replace(",", "")
        try:
            realized = float(token)
        except ValueError:
            realized = None

    order_m = _ORDER_PRICE_RE.search(text)
    order_price = float(order_m.group(1).replace(",", "")) if order_m else None
    if entry is None and order_price is not None:
        # Pending-order screens: "$0.46 Limit" IS the intended entry debit.
        entry = order_price
    ret_m = _RETURN_TODAY_RE.search(text)
    # "$28.75 (57.29%) Today" is Robinhood's ACCOUNT day-P&L header -- it
    # appears on chart screens too (proved live: Nov 30 chart shot). It is
    # account context, NEVER a contract return and NEVER realized P&L.
    account_day_usd = float(ret_m.group(1).replace(",", "")) if ret_m else None
    account_day_pct = float(ret_m.group(2)) if ret_m else None

    fill_date: dt.date | None = None
    dm = _DATE_RE.search(text)
    if dm:
        # OCR noise ("Dec 0" from a price) must never crash the scan --
        # invalid calendar dates simply fall through to the filename date.
        if dm.group(4):  # ISO
            fill_date = _safe_date(int(dm.group(4)), int(dm.group(5)), int(dm.group(6)))
        elif dm.group(7):  # M/D/Y
            y = int(dm.group(9))
            fill_date = _safe_date(y + 2000 if y < 100 else y, int(dm.group(7)), int(dm.group(8)))
        else:
            fill_date = _safe_date(fallback_date.year if fallback_date else dt.date.today().year,
                                   _MONTHS[dm.group(1).upper()[:3]], int(dm.group(2)))
    if fill_date is None:
        fill_date = fallback_date

    fill_time: dt.time | None = None
    tm = _TIME_RE.search(text)
    if tm:
        h = int(tm.group(1)) % 12
        if tm.group(3).upper() == "PM":
            h += 12
        fill_time = dt.time(h, int(tm.group(2)))
    elif fallback_time:
        fill_time = fallback_time

    # Screen classification. Chart screens (OHLC block / About / indicators)
    # with no fill signal are NOT outcomes and must never stage or apply.
    lower = text.lower()
    chart_like = bool(_CHART_BLOCK_RE.search(text)) or "about spdr" in lower or "ema, sma, vwap" in lower
    # Account-day header alone does NOT make a position screen (see above).
    position_like = bool(is_spread or _POSITION_LABEL_RE.search(text)
                         or (kind == "option" and account_day_usd is not None))
    if order_price is not None and "pending" in lower:
        screen_type = "pending_order"
    elif position_like:
        screen_type = "position"
    elif chart_like:
        screen_type = "chart"
    elif action or realized is not None or entry is not None:
        screen_type = "fill"
    else:
        screen_type = "unknown"
    is_fill_candidate = screen_type in ("fill", "position", "pending_order")

    score = 0.0
    if contract:
        score += 0.35 if kind == "option" else 0.20
    if action:
        score += 0.25
    if entry is not None:
        score += 0.20
    if exit_ is not None or realized is not None:
        score += 0.15
    if account_day_usd is not None and (is_spread or kind == "option"):
        score += 0.10
    if fill_date:
        score += 0.05
    if not is_fill_candidate:
        score = min(score, 0.25)

    direction: str | None = None
    if kind == "option" and option_side:
        if action == "sell" and not is_spread:
            direction = "bull" if option_side == "P" else "bear"
        else:  # long option / long spread (or unknown action): puts=BEAR, calls=BULL
            direction = "bear" if option_side == "P" else "bull"
    elif action == "buy":
        direction = "bull"
    elif action == "sell":
        direction = "bear"

    return {
        "contract_symbol": contract,
        "kind": kind,
        "action": action,
        "direction_hint": direction,
        "entry_price": entry,
        "exit_price": exit_,
        "realized_pnl": realized,
        "order_price": order_price,
        "account_day_usd": account_day_usd,
        "account_day_pct": account_day_pct,
        "screen_type": screen_type,
        "is_fill_candidate": is_fill_candidate,
        "fill_date": fill_date.isoformat() if fill_date else None,
        "fill_time": fill_time.isoformat() if fill_time else None,
        "confidence": round(min(score, 1.0), 3),
    }


def parse_robinhood_email_text(text: str) -> dict[str, Any] | None:
    """Parse a saved .eml / pasted Robinhood confirmation. Same conservatism."""
    if not re.search(r"robinhood", text, re.I):
        return None
    parsed = parse_ocr_text(text)
    parsed["source"] = "robinhood_email_drop"
    return parsed


# --------------------------------------------------------------------------
# Episode matching. Conservative: direction must agree (when known),
# fill after observed_at within window, entry near reference price.
# Exactly-one survivor applies; ties/zero stage for review.
# --------------------------------------------------------------------------

def _episode_candidates(con: sqlite3.Connection, parsed: dict[str, Any]) -> list[sqlite3.Row]:
    fill_date_s = parsed.get("fill_date")
    if not fill_date_s:
        return []
    fill_day = dt.date.fromisoformat(fill_date_s)
    start = (fill_day - dt.timedelta(days=2)).isoformat()
    end = (fill_day + dt.timedelta(days=1)).isoformat()
    rows = con.execute(
        "SELECT * FROM signal_episodes WHERE session_date BETWEEN ? AND ? "
        "ORDER BY observed_at DESC",
        (start, end),
    ).fetchall()
    out = []
    fill_at = None
    if parsed.get("fill_time"):
        try:
            fill_at = dt.datetime.combine(
                fill_day, dt.time.fromisoformat(parsed["fill_time"])).replace(tzinfo=ET)
        except ValueError:
            fill_at = None
    for row in rows:
        if row["direction"] == "neutral":
            continue
        if parsed.get("direction_hint") and parsed["direction_hint"] != row["direction"]:
            continue
        observed = dt.datetime.fromisoformat(row["observed_at"])
        if fill_at and observed.tzinfo and fill_at < observed - dt.timedelta(minutes=5):
            continue
        if fill_at and (fill_at - observed).total_seconds() > MATCH_WINDOW_HOURS * 3600:
            continue
        entry = parsed.get("entry_price")
        if entry is not None and row["reference_price"]:
            drift = abs(entry - row["reference_price"]) / row["reference_price"] * 100
            if drift > PRICE_MATCH_PCT and parsed.get("kind") == "equity":
                continue
        out.append(row)
    return out


def _action_label(parsed: dict[str, Any]) -> str:
    # Human verbs from --confirm arrive already normalized to buy/sell in
    # parsed["action"], EXCEPT "took": for a BULL episode taking the card
    # means buying calls/shares; for a BEAR episode it means buying puts
    # (or shorting) -- i.e. OPENING in the episode direction, never closing.
    # confirm_staged resolves direction_hint from the episode before write.
    screen = parsed.get("screen_type", "fill")
    act = parsed.get("action")
    # Explicit verb (OCR fill verb, or human took normalized to buy) wins
    # over screen type -- a confirmed position-screen "took" IS a buy_to_open.
    if act == "took":
        return "buy_to_open" if parsed.get("kind") == "option" else "bought"
    if act in ("buy", "sell"):
        if parsed.get("kind") == "option":
            return "buy_to_open" if act == "buy" else "sell_to_close"
        return "bought" if act == "buy" else "sold"
    if screen in ("position", "pending_order"):
        # No verb: the screenshot merely OBSERVES a holding/intent. A human
        # still owes took/skipped/still_holding at confirm (enforced there).
        return "observed_position" if screen == "position" else "observed_pending_order"
    if parsed.get("kind") == "option":
        return "buy_to_open" if parsed.get("action") == "buy" else "sell_to_close"
    return "bought" if parsed.get("action") == "buy" else "sold"


def _write_action(con: sqlite3.Connection, episode_id: int, parsed: dict[str, Any],
                  *, provenance: str) -> int:
    action_at = parsed.get("fill_date") or dt.datetime.now(ET).date().isoformat()
    if parsed.get("fill_time"):
        action_at = f"{parsed['fill_date']}T{parsed['fill_time']}"
    cur = con.execute(
        "INSERT INTO episode_operator_actions "
        "(episode_id, action_at, action, contract_symbol, entry_price, exit_price, realized_pnl, notes) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            episode_id, action_at, _action_label(parsed),
            parsed.get("contract_symbol"), parsed.get("entry_price"),
            parsed.get("exit_price"), parsed.get("realized_pnl"),
            f"outcome_bridge:{provenance} conf={parsed.get('confidence')} "
            f"screen={parsed.get('screen_type', 'fill')}"
            + (f" account_day=${parsed['account_day_usd']:+.2f}({parsed.get('account_day_pct')}%)"
               if isinstance(parsed.get("account_day_usd"), (int, float)) else ""),
        ),
    )
    con.commit()
    return int(cur.lastrowid or 0)


# --------------------------------------------------------------------------
# Review inbox: staged parses awaiting a human. Index-addressed lines.
# --------------------------------------------------------------------------

def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_FILENAME_RE = re.compile(r"Screenshot_(\d{8})_(\d{6})", re.I)


def _filename_stamp(path: Path) -> tuple[dt.date | None, dt.time | None]:
    m = _FILENAME_RE.search(path.name)
    if not m:
        return None, None
    try:
        return (dt.datetime.strptime(m.group(1), "%Y%m%d").date(),
                dt.datetime.strptime(m.group(2), "%H%M%S").time())
    except ValueError:
        return None, None


def discover_shots(extra_paths: list[Path] | None = None,
                   *, max_age_days: int = 14, now: dt.datetime | None = None,
                   robinhood_only: bool = True) -> list[Path]:
    """Recent Robinhood screenshots only (OCR is slow; see notes below).

    The bridge is a Robinhood-outcome reader, so untagged shots (Walmart,
    LinkedIn, Brave...) are noise by definition and are excluded unless a
    caller passes them explicitly via --file. Kurtis's folder holds ~380
    shots/14d but only ~27 Robinhood-tagged -- scanning all 380 timed out
    a live run, which is exactly the failure this filter prevents.
    History beyond the window needs explicit --file paths.
    """
    cutoff = ((now or dt.datetime.now(ET)) - dt.timedelta(days=max_age_days)).timestamp()
    shots: list[Path] = []
    for d in SHOT_DIRS:
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not (p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
                continue
            if robinhood_only and "robinhood" not in p.name.lower():
                continue
            try:
                recent = p.stat().st_mtime >= cutoff
            except OSError:
                fdate, _ = _filename_stamp(p)
                recent = bool(fdate and fdate.timestamp() >= cutoff) if fdate else False
            if recent:
                shots.append(p)
    if extra_paths:
        shots.extend(extra_paths)
    # Robinhood-app shots first (filename tag), then newest-first otherwise.
    return sorted(set(shots), key=lambda p: (0 if "robinhood" in p.name.lower() else 1, p.name))


def scan(*, db_path: Path = DEFAULT_DB, review_path: Path = DEFAULT_REVIEW,
         state_path: Path = DEFAULT_STATE, apply: bool = False,
         mail_dir: Path = DEFAULT_MAIL_DIR,
         extra_paths: list[Path] | None = None,
         bounded_paths: list[Path] | None = None,
         limit: int | None = None, speak: bool = False) -> dict[str, Any]:
    """Scan screenshots (+ optional .eml drops). Idempotent by file hash.

    bounded_paths (from --only-newest) scans EXACTLY those files -- the
    earlier bug unioned them with full discovery, so "newest 4" silently
    OCR'd all 27. .eml drops are included only in unbounded scans.
    """
    import episode_ledger  # local: needs scripts/ on path (set at import)

    state = _load_json(state_path, {"seen_hashes": {}})
    seen: dict[str, Any] = state.setdefault("seen_hashes", {})
    review = _load_json(review_path, {"schema": SCHEMA_NAME, "staged": []})
    staged: list[dict[str, Any]] = review.setdefault("staged", [])
    # Monotonic idx: len(staged) collides after confirms/rejects remove items.
    next_idx = int(review.get("next_idx") or (max((s.get("idx", -1) for s in staged), default=-1) + 1))

    results: dict[str, Any] = {"applied": [], "staged": [], "skipped": [], "unreadable": [],
                               "pending": 0}
    if bounded_paths is not None:
        candidates = [(p, "robinhood_email_drop" if p.suffix.lower() == ".eml" else "screenshot")
                      for p in bounded_paths]
    else:
        candidates = [(p, "screenshot") for p in discover_shots(extra_paths)]
    if bounded_paths is None and mail_dir.is_dir():
        candidates += [(p, "robinhood_email_drop") for p in sorted(mail_dir.iterdir())
                       if p.is_file() and p.suffix.lower() == ".eml"]

    def _checkpoint() -> None:
        # Per-file persistence: an interrupted/killed scan loses at most the
        # file in flight, never the whole run (live proof: 70s+ run blk).
        _save_json(review_path, review)
        _save_json(state_path, state)

    with episode_ledger.connect(db_path) as con:
        for pos, (path, source) in enumerate(candidates):
            results["pending"] = len(candidates) - pos
            if limit is not None and len(results["applied"]) + len(results["staged"]) >= limit:
                break
            try:
                digest = _file_hash(path)
            except OSError:
                results["unreadable"].append(str(path))
                continue
            if digest in seen:
                continue

            if source == "robinhood_email_drop":
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    results["unreadable"].append(str(path))
                    continue
                parsed = parse_robinhood_email_text(text)
                if parsed is None:
                    seen[digest] = {"source": source, "status": "not_robinhood_mail"}
                    continue
                fdate = ftime = None
            else:
                text, status = ocr_image(path)
                if status != "ok" or not text:
                    # Android placeholders (zero head) stay UNSEEN so a later
                    # real copy/hash can still be picked up -- never staged blind.
                    if status == "unreadable":
                        results["unreadable"].append(str(path))
                    else:
                        seen[digest] = {"source": source, "status": status}
                        results["skipped"].append({"file": str(path), "reason": status})
                    continue
                fdate, ftime = _filename_stamp(path)
                parsed = parse_ocr_text(text, fallback_date=fdate, fallback_time=ftime)
                parsed["source"] = "screenshot_ocr"

            parsed["origin_file"] = str(path)
            parsed["origin_hash"] = digest

            # Non-fill screens (charts/about) are skipped, never staged:
            # Kurtis takes dozens; the inbox is for outcome evidence only.
            if not parsed.get("is_fill_candidate", True):
                seen[digest] = {"source": source, "status": "skipped_nonfill",
                                "screen_type": parsed.get("screen_type")}
                _checkpoint()
                results["skipped"].append({"file": str(path), "reason": "non_fill_screen",
                                           "screen_type": parsed.get("screen_type")})
                continue

            matches = _episode_candidates(con, parsed)

            # Position/pending screens observe a holding, not a fill event:
            # stage ALWAYS (even with --apply) for a human to confirm took/
            # still-holding/skipped. Only true fill screens may auto-apply.
            fill_screen_auto = parsed.get("screen_type") == "fill"
            if (apply and fill_screen_auto and parsed["confidence"] >= MIN_CONFIDENT_SCORE
                    and len(matches) == 1 and match_is_unambiguous(parsed, matches[0])):
                action_id = _write_action(con, int(matches[0]["episode_id"]), parsed,
                                          provenance=parsed["source"])
                seen[digest] = {"source": source, "status": "applied", "action_id": action_id,
                                "episode_id": int(matches[0]["episode_id"])}
                _checkpoint()
                results["applied"].append({
                    "file": str(path), "action_id": action_id,
                    "episode_id": int(matches[0]["episode_id"]),
                    "contract": parsed.get("contract_symbol"), "confidence": parsed["confidence"],
                })
                if speak:
                    _speak(f"Outcome logged. {parsed.get('contract_symbol') or 'position'} "
                           f"matched to episode {matches[0]['episode_id']}.")
            else:
                reason = ("position_screen" if parsed.get("screen_type") in ("position", "pending_order")
                          else "low_confidence" if parsed["confidence"] < MIN_CONFIDENT_SCORE
                          else "no_episode_match" if not matches
                          else "ambiguous_match" if len(matches) > 1 else "needs_review")
                item = {
                    "idx": next_idx, "origin_file": str(path), "origin_hash": digest,
                    "source": parsed["source"], "reason": reason,
                    "parsed": {k: v for k, v in parsed.items()
                               if k not in ("origin_file", "origin_hash")},
                    "candidate_episodes": [int(m["episode_id"]) for m in matches[:5]],
                    "ocr_excerpt": text[:1200],  # LOCAL ONLY. Never posted/logged remotely.
                    "staged_at": dt.datetime.now(ET).isoformat(),
                }
                staged.append(item)
                next_idx += 1
                review["next_idx"] = next_idx
                seen[digest] = {"source": source, "status": "staged", "review_idx": item["idx"]}
                _checkpoint()
                results["staged"].append({"idx": item["idx"], "file": str(path),
                                          "reason": reason, "confidence": parsed["confidence"]})

    _checkpoint()
    results["pending"] = 0
    results["schema"] = SCHEMA_NAME
    results["applied_enabled"] = apply
    return results


def match_is_unambiguous(parsed: dict[str, Any], episode: Any) -> bool:
    """Direction agreement (or unknown) + entry proximity for equity fills."""
    if parsed.get("direction_hint") and parsed["direction_hint"] != episode["direction"]:
        return False
    entry = parsed.get("entry_price")
    if entry is not None and parsed.get("kind") == "equity" and episode["reference_price"]:
        drift = abs(entry - episode["reference_price"]) / episode["reference_price"] * 100
        return drift <= PRICE_MATCH_PCT
    return True


# --------------------------------------------------------------------------
# Human review actions (recorded as human, never as OCR truth)
# --------------------------------------------------------------------------

def confirm_staged(idx: int, *, action: str, entry_price: float | None = None,
                   exit_price: float | None = None, realized_pnl: float | None = None,
                   episode_id: int | None = None,
                   db_path: Path = DEFAULT_DB, review_path: Path = DEFAULT_REVIEW) -> dict[str, Any]:
    import episode_ledger

    review = _load_json(review_path, {"schema": SCHEMA_NAME, "staged": []})
    staged: list[dict[str, Any]] = review.get("staged") or []
    item = next((s for s in staged if s.get("idx") == idx), None)
    if item is None:
        raise ValueError(f"no staged item with idx {idx}")
    parsed = dict(item.get("parsed") or {})
    if entry_price is not None:
        parsed["entry_price"] = entry_price
    if exit_price is not None:
        parsed["exit_price"] = exit_price
    if realized_pnl is not None:
        parsed["realized_pnl"] = realized_pnl
    screen_type = parsed.get("screen_type")
    if screen_type in ("position", "pending_order") and action not in (
            "took", "skipped", "still_holding"):
        raise ValueError(
            f"idx {idx} is a {screen_type} screen (observes a holding, proves no fill); "
            "confirm with --action took|skipped|still_holding")
    if action == "still_holding":
        # Observation only: record with no fill claimed (label handles it).
        parsed["action"] = None
        parsed["human_verdict"] = "still_holding"
    elif action == "took":
        parsed["action"] = "took"  # resolved against episode direction below
    elif action in ("buy", "bought", "buy_to_open"):
        parsed["action"] = "buy"
    elif action in ("sell", "sold", "sell_to_close"):
        parsed["action"] = "sell"
    elif action == "skipped":
        parsed["human_verdict"] = "skipped"
    target_ep = episode_id
    with episode_ledger.connect(db_path) as con:
        if target_ep is None:
            cands = _episode_candidates(con, parsed)
            if len(cands) != 1:
                raise ValueError(
                    f"cannot auto-pick episode for idx {idx} ({len(cands)} candidates); "
                    "pass --episode")
            target_ep = int(cands[0]["episode_id"])
        ep_row = con.execute(
            "SELECT direction FROM signal_episodes WHERE episode_id=?", (int(target_ep),)
        ).fetchone()
        if ep_row is not None and parsed.get("human_verdict") is None:
            # Ground-truth direction comes from the EPISODE, not OCR hints
            # (a position screen has no buy/sell verb to infer from).
            if parsed["action"] == "took":
                parsed["direction_hint"] = ep_row["direction"]
                parsed["action"] = "buy"  # opening in episode direction
        action_id = _write_action(con, int(target_ep), parsed, provenance="human_confirmed")
    item["status"] = "confirmed"
    item["confirmed_episode_id"] = int(target_ep)
    item["confirmed_action_id"] = action_id
    review["staged"] = [s for s in staged if s.get("idx") != idx]
    _save_json(review_path, review)
    return {"idx": idx, "episode_id": int(target_ep), "action_id": action_id}


def reject_staged(idx: int, *, review_path: Path = DEFAULT_REVIEW) -> dict[str, Any]:
    review = _load_json(review_path, {"schema": SCHEMA_NAME, "staged": []})
    staged = review.get("staged") or []
    if not any(s.get("idx") == idx for s in staged):
        raise ValueError(f"no staged item with idx {idx}")
    review["staged"] = [s for s in staged if s.get("idx") != idx]
    _save_json(review_path, review)
    return {"idx": idx, "status": "rejected"}


# --------------------------------------------------------------------------
# Same-channel settlement report (webhook POST out; reads nothing back)
# --------------------------------------------------------------------------

def build_report(con: sqlite3.Connection, *, days: int = 7) -> str:
    since = (dt.datetime.now(ET).date() - dt.timedelta(days=days)).isoformat()
    rows = con.execute(
        "SELECT e.episode_id, e.session_date, e.state, e.direction, e.reference_price, "
        "o.directional_return_eod_pct, o.directional_return_60m_pct, o.first_hit, o.target_hit, "
        "o.invalidation_hit, o.status "
        "FROM signal_episodes e LEFT JOIN episode_outcomes o USING(episode_id) "
        "WHERE e.session_date >= ? AND e.direction != 'neutral' "
        "ORDER BY e.episode_id DESC LIMIT 30",
        (since,),
    ).fetchall()
    actions = con.execute(
        "SELECT a.action_id, a.episode_id, a.action_at, a.action, a.contract_symbol, "
        "a.entry_price, a.exit_price, a.realized_pnl FROM episode_operator_actions a "
        "ORDER BY a.action_id DESC LIMIT 20"
    ).fetchall()

    def fmt_pct(v: Any) -> str:
        return f"{v:+.2f}%" if isinstance(v, (int, float)) else "—"

    lines = [f"**SharpEdge outcome report — last {days}d** (read-only scoreboard)", ""]
    if not rows:
        lines.append("No directional episodes in window.")
    for r in rows:
        verdict = ("TARGET" if r["target_hit"] else "INVALIDATED" if r["invalidation_hit"]
                   else (r["first_hit"] or r["status"] or "tracking"))
        lines.append(
            f"- ep#{r['episode_id']} {r['session_date']} {r['state']} @ {r['reference_price']:.2f} "
            f"| dirEOD {fmt_pct(r['directional_return_eod_pct'])} "
            f"| dir60m {fmt_pct(r['directional_return_60m_pct'])} | {verdict}")
    lines.append("")
    lines.append("**Operator fills logged (screenshot/email bridge):**")
    if not actions:
        lines.append("- none yet — takes a confirmed screenshot match or human review")
    for a in actions:
        pnl = f" P&L ${a['realized_pnl']:+.2f}" if isinstance(a["realized_pnl"], (int, float)) else ""
        lines.append(
            f"- ep#{a['episode_id']} {a['action_at']} {a['action']} "
            f"{a['contract_symbol'] or ''} entry {a['entry_price']} exit {a['exit_price']}{pnl}".strip())
    lines.append("")
    lines.append("Hypothetical episode grading, not your P&L. No broker action.")
    return "\n".join(lines)


def _speak(text: str) -> bool:
    """Opt-in spoken mirror. Off unless --speak; fail-soft if no TTS binary."""
    if not shutil.which("termux-tts-speak"):
        return False
    try:
        subprocess.run(["termux-tts-speak", text], timeout=30, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (OSError, subprocess.TimeoutExpired):
        return False


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scan", action="store_true", help="scan screenshots (+ .eml drops)")
    ap.add_argument("--apply", action="store_true", help="write confident unambiguous matches")
    ap.add_argument("--report", action="store_true", help="print settlement report")
    ap.add_argument("--discord", action="store_true", help="with --report: POST to webhook channel")
    ap.add_argument("--inbox", action="store_true", help="print review queue")
    ap.add_argument("--confirm", type=int, metavar="IDX", help="confirm staged item IDX")
    ap.add_argument("--reject", type=int, metavar="IDX", help="reject staged item IDX")
    ap.add_argument("--episode", type=int, help="episode id for --confirm")
    ap.add_argument("--action", help="took|skipped|buy|sell|bought|sold")
    ap.add_argument("--entry", type=float)
    ap.add_argument("--exit", type=float)
    ap.add_argument("--pnl", type=float)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--speak", action="store_true", help="opt-in TTS mirror of applied matches")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--review", default=str(DEFAULT_REVIEW))
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--mail-dir", default=str(DEFAULT_MAIL_DIR))
    ap.add_argument("--file", action="append", default=[], help="extra image/.eml path(s) to scan")
    ap.add_argument("--only-newest", type=int, metavar="N",
                    help="scan only the N newest Robinhood shots (bounded live proof)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    try:
        if args.scan or args.file:
            if args.only_newest or (args.file and not args.scan):
                # Explicit files / bounded proof: scan EXACTLY these paths.
                bounded = list(discover_shots()[-args.only_newest:]) if args.only_newest else []
                bounded += [Path(p) for p in args.file]
                out = scan(db_path=Path(args.db), review_path=Path(args.review),
                           state_path=Path(args.state), apply=args.apply,
                           mail_dir=Path(args.mail_dir), bounded_paths=bounded,
                           limit=args.limit, speak=args.speak)
            else:
                out = scan(db_path=Path(args.db), review_path=Path(args.review),
                           state_path=Path(args.state), apply=args.apply,
                           mail_dir=Path(args.mail_dir),
                           extra_paths=[Path(p) for p in args.file] or None,
                           limit=args.limit, speak=args.speak)
            print(json.dumps(out, indent=2, default=str))
            return 0
        if args.inbox:
            review = _load_json(Path(args.review), {"staged": []})
            view = [{k: v for k, v in s.items() if k != "ocr_excerpt"} for s in review.get("staged", [])]
            print(json.dumps(view, indent=2, default=str) or "[]")
            return 1 if view else 0
        if args.confirm is not None:
            if not args.action:
                ap.error("--confirm requires --action")
            out = confirm_staged(args.confirm, action=args.action, entry_price=args.entry,
                                 exit_price=args.exit, realized_pnl=args.pnl,
                                 episode_id=args.episode, db_path=Path(args.db),
                                 review_path=Path(args.review))
            print(json.dumps(out, indent=2))
            return 0
        if args.reject is not None:
            print(json.dumps(reject_staged(args.reject, review_path=Path(args.review))))
            return 0
        if args.report:
            import episode_ledger

            with episode_ledger.connect(Path(args.db)) as con:
                text = build_report(con, days=args.days)
            if args.discord:
                from send_trade_card_to_discord import send as send_discord

                receipt = send_discord(text)
                rid = receipt.get("id") if isinstance(receipt, dict) else None
                print(json.dumps({"posted_to_discord": True, "message_id": rid}, indent=2))
            else:
                print(text)
            if args.speak:
                _speak("Outcome report ready. " + ("Posted to Discord." if args.discord else ""))
            return 0
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
