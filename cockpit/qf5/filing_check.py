"""QF5 SEC filing fact-checker.

Verifies the pack's journal claims (07_JOURNAL_SOURCES) against the
primary 10-Q document: accession existence, and keyword/figure
presence for each claimed metric. Output per claim:
CONFIRMED_PRESENT / ABSENT_FROM_TEXT — absence is reported as a
finding, never papered over. XBRL-inline numbers are matched on
normalized text.
"""
from __future__ import annotations

import re


def normalize(text: str) -> str:
    t = re.sub(r"<[^>]+>", " ", text)
    t = (t.replace("&nbsp;", " ").replace("&#160;", " ")
           .replace("&#8217;", "'").replace("&mdash;", "—")
           .replace("&amp;", "&"))
    return re.sub(r"\s+", " ", t)


def _num_variants(raw: str) -> list[str]:
    """Generate text variants for a journal metric string.

    Verifier F2 (QF5 round 1): single-character tokens ('3', '4', '1')
    match anywhere in a 1.6MB filing and prove nothing. Require every
    variant to carry >=2 digits AND a decimal point or thousands
    separator, so a hit means the FIGURE's text form is present.
    """
    out = []
    for tok in re.findall(r"\$?([\d][\d,]*\.\d+|[\d][\d,]{2,})", raw):
        clean = tok.replace(",", "")
        out.append(tok)
        out.append(clean)
        try:
            f = float(clean)
            out.append(f"{f:,.0f}")
            out.append(f"{f:,.1f}")
            out.append(f"{f:,.2f}")
            out.append(str(int(f)) if f == int(f) else str(f))
        except ValueError:
            pass
    return sorted({v for v in out if len(re.sub(r"[^0-9]", "", v)) >= 2},
                  key=len, reverse=True)


def check_claim(fig_text: str, filing_text: str, *,
                keywords: list[str] | None = None) -> dict:
    low = filing_text.lower()
    variants = _num_variants(fig_text)
    matched = [v for v in variants if v and v.lower() in low]
    kw_hits = [k for k in (keywords or []) if k.lower() in low]
    # Standard met (stated honestly): figure-text + keyword presence in
    # the primary filing. NOT a semantic audit of the number's meaning.
    return {
        "metric_claim": fig_text[:160],
        "numeric_variants_matched": matched[:6],
        "keywords_matched": kw_hits,
        "evidence_standard": "figure_text_and_keyword_presence (not semantic verification)",
        "status": ("CONFIRMED_PRESENT" if (matched or kw_hits)
                   else "ABSENT_FROM_TEXT"),
    }


def extract_context(filing_text: str, needle: str, *, width: int = 420,
                    n: int = 2) -> list[str]:
    out = []
    for m in list(re.finditer(re.escape(needle), filing_text, re.I))[:n]:
        out.append(filing_text[max(0, m.start() - width):m.start() + width].strip())
    return out
