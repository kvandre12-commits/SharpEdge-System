#!/usr/bin/env python3
"""Ingest the SpyOptionaire (DaddyAI) TA commentary feed into SharpEdge.

This is a *narrative/commentary* source, not quote data, so it deliberately
lives outside the NERV options-adapter stack. Like ``live_ingest.py`` it does
one narrow job with zero repo dependencies and stdlib only:

  * pull the public Atom feed at feed.xml
  * parse each entry (title, link, timestamps, summary, full content)
  * strip the HTML content down to readable text for the cockpit
  * upsert into data/spyoptionaire.db::feed_posts keyed on the canonical link

It is strictly read-only against the publisher and write-only to its own DB;
no other SharpEdge table is touched. Opinion-only commentary, not a signal
source of record -- surface it, don't trade it.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

FEED_URL = "https://spyoptionaire.github.io/feed.xml"
DB = "data/spyoptionaire.db"
ATOM = "{http://www.w3.org/2005/Atom}"
UA = {"User-Agent": "Mozilla/5.0 (Linux; Android) SharpEdgeCockpit/1.0"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS feed_posts (
    link         TEXT PRIMARY KEY,
    entry_id     TEXT,
    title        TEXT,
    author       TEXT,
    published    TEXT,
    updated      TEXT,
    summary      TEXT,
    content_text TEXT,
    content_html TEXT,
    fetched_at   TEXT NOT NULL
);
"""


class _TextExtractor(HTMLParser):
    """Collapse HTML into plain text, preserving paragraph/heading breaks."""

    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag in self._BLOCK:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._BLOCK:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [ln.strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def html_to_text(html: str) -> str:
    if not html:
        return ""
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


def _txt(entry: ET.Element, tag: str) -> str:
    el = entry.find(ATOM + tag)
    return (el.text or "").strip() if el is not None and el.text else ""


def _link(entry: ET.Element) -> str:
    # Prefer the alternate text/html link; fall back to the first link href.
    links = entry.findall(ATOM + "link")
    for el in links:
        if el.get("rel", "alternate") == "alternate":
            return el.get("href", "")
    return links[0].get("href", "") if links else ""


def fetch_feed(url: str = FEED_URL) -> bytes:
    req = Request(url, headers=UA)
    with urlopen(req, timeout=20) as resp:  # noqa: S310 (trusted public feed)
        return resp.read()


def parse_entries(raw: bytes) -> list[dict[str, str]]:
    root = ET.fromstring(raw)
    now = datetime.now(timezone.utc).isoformat()
    posts: list[dict[str, str]] = []
    for entry in root.findall(ATOM + "entry"):
        content_html = _txt(entry, "content")
        link = _link(entry)
        if not link:
            continue  # a post with no URL is useless to us
        posts.append(
            {
                "link": link,
                "entry_id": _txt(entry, "id"),
                "title": _txt(entry, "title"),
                "author": _author(entry),
                "published": _txt(entry, "published"),
                "updated": _txt(entry, "updated"),
                "summary": html_to_text(_txt(entry, "summary")),
                "content_text": html_to_text(content_html),
                "content_html": content_html,
                "fetched_at": now,
            }
        )
    return posts


def _author(entry: ET.Element) -> str:
    author = entry.find(ATOM + "author")
    if author is None:
        return ""
    name = author.find(ATOM + "name")
    if name is not None and name.text:
        return name.text.strip()
    return (author.text or "").strip()


def _connect(db: str) -> sqlite3.Connection:
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    return con


def upsert(con: sqlite3.Connection, posts: list[dict[str, str]]) -> int:
    cols = (
        "link", "entry_id", "title", "author", "published",
        "updated", "summary", "content_text", "content_html", "fetched_at",
    )
    placeholders = ", ".join("?" for _ in cols)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "link")
    sql = (
        f"INSERT INTO feed_posts ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(link) DO UPDATE SET {updates}"
    )
    before = con.total_changes
    con.executemany(sql, [tuple(p[c] for c in cols) for p in posts])
    con.commit()
    return con.total_changes - before


def ingest(db: str = DB, url: str = FEED_URL) -> int:
    posts = parse_entries(fetch_feed(url))
    con = _connect(db)
    try:
        return upsert(con, posts)
    finally:
        con.close()


def list_posts(db: str = DB, limit: int = 10) -> list[sqlite3.Row]:
    con = _connect(db)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(
            "SELECT title, published, link FROM feed_posts "
            "ORDER BY published DESC LIMIT ?",
            (limit,),
        )
        return cur.fetchall()
    finally:
        con.close()


def latest_text(db: str = DB) -> str:
    con = _connect(db)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT title, published, author, content_text, link "
            "FROM feed_posts ORDER BY published DESC LIMIT 1"
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return "(no posts stored yet -- run ingest first)"
    return (
        f"{row['title']}\n"
        f"{row['published']} -- {row['author'] or 'DaddyAI'}\n"
        f"{row['link']}\n\n{row['content_text']}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SpyOptionaire feed ingester")
    ap.add_argument("--db", default=DB, help="sqlite path (default: %(default)s)")
    ap.add_argument("--url", default=FEED_URL, help="feed URL")
    ap.add_argument("--list", action="store_true", help="list stored posts")
    ap.add_argument("--latest", action="store_true", help="print newest post text")
    args = ap.parse_args(argv)

    if args.list:
        for r in list_posts(args.db):
            print(f"{r['published']}  {r['title']}\n    {r['link']}")
        return 0
    if args.latest:
        print(latest_text(args.db))
        return 0

    changed = ingest(args.db, args.url)
    print(f"spyoptionaire: ingest complete, {changed} row(s) written -> {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
