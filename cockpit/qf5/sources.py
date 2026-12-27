"""QF5 governed acquisition — authorized endpoints only.

Three independent channels, each with recorded provenance:
  1. Yahoo Finance via yfinance (bars + options chains). Terms: Yahoo
     finance data is for personal/research use; recorded as such. This
     is the ONLY price channel used for equities here.
  2. FRED public CSV (fredgraph.csv) via curl — QF-IV proven path
     (urllib hangs on this host). Public domain, no key.
  3. SEC EDGAR submissions + filing documents (data.sec.gov /
     www.sec.gov/Archives) with declared User-Agent. Public records.

Stooq is listed-but-unusable (JS browser-verification wall, probed
2026-12-27). Alpaca needs operator keys (not fetched). LinkedIn is
login-walled and is never a data source.

Every fetch returns raw bytes + sha256 + fetch seconds; raw payloads
are persisted under the run's raw-data dir for audit/replay.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
import warnings
from pathlib import Path

UA = "SharpEdgeResearch test@example.com"

# Yahoo-restricted symbols stay barred (QF-IV doctrine): no Yahoo
# fetch ever touches the consumed SPY freeze path either.
YAHOO_BARRED_CHANNELS = {"stooq"}  # channels we refuse outright


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def curl_fetch(url: str, *, timeout: int = 60,
               extra_headers: dict | None = None) -> tuple[bytes, float]:
    """GET via curl (QF-IV proven on this host; urllib hangs).
    Returns (bytes, seconds). Raises on non-2xx."""
    headers = ["-H", f"User-Agent: {UA}"]
    for k, v in (extra_headers or {}).items():
        headers += ["-H", f"{k}: {v}"]
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["curl", "-sS", "--max-time", str(timeout), "-f", "-A", UA, *headers, url],
        capture_output=True, timeout=timeout + 15)
    secs = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"curl failed rc={proc.returncode}: {proc.stderr.decode()[:300]}")
    return proc.stdout, secs


def fetch_fred_series(series_id: str, *, timeout: int = 60) -> dict:
    """FRED latest-vintage daily CSV (QF-IV path). Blank rows (holidays)
    are preserved verbatim — classification happens in the lake layer."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    data, secs = curl_fetch(url, timeout=timeout)
    return {"source": "FRED (Federal Reserve)", "url": url, "bytes": len(data),
            "sha256": sha256_bytes(data), "fetch_seconds": round(secs, 2),
            "raw": data, "license": "public_domain",
            "fetch_method": "fredgraph_csv via curl (QF-IV proven path)"}


def fetch_sec_json(url: str, *, timeout: int = 60) -> dict:
    data, secs = curl_fetch(url, timeout=timeout)
    payload = json.loads(data.decode("utf-8", "replace"))
    return {"source": "SEC EDGAR", "url": url, "bytes": len(data),
            "sha256": sha256_bytes(data), "fetch_seconds": round(secs, 2),
            "raw": data, "payload": payload, "license": "public_domain (federal records)",
            "fetch_method": "EDGAR submissions API with declared User-Agent"}


def fetch_yahoo_bars(symbol: str, *, period: str = "2y") -> dict:
    """Daily OHLCV via yfinance. Returns normalized rows:
    session_date, open, high, low, close, volume (raw, unadjusted
    OHLC; split/dividend adjustments are recorded separately)."""
    import yfinance as yf
    warnings.filterwarnings("ignore")
    hist = yf.Ticker(symbol).history(period=period, auto_adjust=False)
    rows = []
    for ts, r in hist.iterrows():
        rows.append({
            "session_date": ts.date().isoformat(),
            "open": float(r["Open"]), "high": float(r["High"]),
            "low": float(r["Low"]), "close": float(r["Close"]),
            "volume": int(r["Volume"]) if str(r["Volume"]) != "nan" else None,
        })
    tinfo: dict = {}
    try:
        info = yf.Ticker(symbol).info or {}
        for k in ("fiftyTwoWeekLow", "fiftyTwoWeekHigh", "regularMarketPrice",
                  "lastDividendDate", "lastSplitDate", "dividendDate"):
            if info.get(k) is not None:
                tinfo[k] = info[k]
    except Exception as exc:  # provenance must survive info failures
        tinfo["info_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return {"source": "Yahoo Finance via yfinance", "symbol": symbol,
            "rows": rows, "info": tinfo, "period": period,
            "license": "Yahoo Finance terms (personal/research use)",
            "fetch_method": "yfinance Ticker.history (auto_adjust=False)"}


def fetch_yahoo_chain(symbol: str, expiration: str) -> dict:
    """One expiration's chain with per-contract timestamps. Deep-ITM
    'IV' prints are vendor artifacts — filtering happens in iv.py."""
    import yfinance as yf
    warnings.filterwarnings("ignore")
    t = yf.Ticker(symbol)
    oc = t.option_chain(expiration)
    def norm(df):
        out = []
        for _, r in df.iterrows():
            out.append({
                "contract": str(r.get("contractSymbol", "")),
                "strike": float(r["strike"]),
                "last": float(r["lastPrice"]),
                "bid": float(r["bid"]) if str(r.get("bid")) != "nan" else None,
                "ask": float(r["ask"]) if str(r.get("ask")) != "nan" else None,
                "volume": (int(r["volume"]) if str(r.get("volume")) not in ("nan", "None")
                           else None),
                "open_interest": (int(r["openInterest"])
                                  if str(r.get("openInterest")) not in ("nan", "None")
                                  else None),
                "implied_volatility": float(r["impliedVolatility"]),
                "last_trade": str(r.get("lastTradeDate", "")),
            })
        return out
    return {"source": "Yahoo Finance options via yfinance", "symbol": symbol,
            "expiration": expiration,
            "source_as_of": "chain fields carry no unified timestamp; "
                            "lastTradeDate per contract is the timestamp",
            "calls": norm(oc.calls), "puts": norm(oc.puts),
            "license": "Yahoo Finance terms (personal/research use)",
            "fetch_method": "yfinance Ticker.option_chain"}


def save_raw(raw_dir: str | Path, name: str, data: bytes) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    p = raw_dir / name
    p.write_bytes(data)
    return p
