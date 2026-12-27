"""A2 — regulatory testimony semantics for GATE-02.

Replaces keyword-presence triggering with sentence-level adjudication.
A compound trigger ("pledge on transshipment crackdowns AND Taiwan
delivery subpoena review") requires affirmative evidence for EVERY
conjunct, in sentences that (a) are about the right subject, (b) are
not negated/denied, (c) are not hypothetical/alleged/quoted, and
(d) come from text provably extracted from the hashed primary PDF.

Every non-TRIGGERED outcome preserves UNKNOWN. TRIGGERED requires:
hash-verified extraction + affirmative, non-negated, non-hypothetical
sentences for each conjunct. Quotations are recorded verbatim.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

# ------------------------------------------------------------ extraction

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pdf_text(pdf_path: str | Path) -> tuple[str, int]:
    """(text, page_count) via pypdf. Raises on unreadable PDF."""
    from pypdf import PdfReader
    r = PdfReader(str(pdf_path))
    txt = "\n".join((p.extract_text() or "") for p in r.pages)
    return txt, len(r.pages)


def verify_extraction(pdf_path: str | Path, claimed_txt_path: str | Path) -> dict:
    """Bind extracted text to the hashed PDF (A2 fixture: mismatched
    text must fail closed). Re-extracts and compares normalized text."""
    pdf_bytes = Path(pdf_path).read_bytes()
    pdf_sha = sha256_bytes(pdf_bytes)
    fresh_text, pages = extract_pdf_text(pdf_path)
    claimed = Path(claimed_txt_path).read_text(errors="ignore") \
        if Path(claimed_txt_path).exists() else ""
    def norm(t: str) -> str:
        return re.sub(r"\s+", " ", t).strip().lower()
    match = bool(claimed) and norm(fresh_text) == norm(claimed)
    return {"pdf_sha256": pdf_sha, "pages": pages,
            "claimed_text_present": bool(claimed),
            "extraction_matches": match,
            "fresh_text_sha256": sha256_bytes(fresh_text.encode())}


# ------------------------------------------------------------ sentences

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
DENIAL_PATTERNS = [
    r"\bno\b[^.]{0,40}\b(transship|subpoena|pledge|commitment)\b",
    r"\bnot\b[^.]{0,30}\b(transship|pledge|commit)",
    r"\bnever\b[^.]{0,30}\b(transship|pledge|commit)",
    r"\bwill not\b[^.]{0,40}\b(transship|crack ?down|subpoena|pledge)",
    r"\bwon'?t\b[^.]{0,40}\b(transship|crack ?down|subpoena|pledge)",
    r"\bare not\b[^.]{0,40}\btransship",
    r"\bno evidence\b[^.]{0,40}\btransship",
    r"\bwithout\b[^.]{0,30}\b(transship|subpoena)",
    r"\bno plans? to\b[^.]{0,40}\b(transship|subpoena)",
]
HYPOTHETICAL_PATTERNS = [
    r"^if\b[^.]{0,80}\b(smuggle|transship|divert|crack)",  # conditional threat != pledge
    r"\bif\b[^.]{0,60}\b(were to|would|should)\b",
    r"\bif asked\b", r"\bhypothetical", r"\bsuppose\b", r"\bwould consider\b",
    r"\bmight\b[^.]{0,40}\b(transship|subpoena|pledge)",
    r"\bwhether\b[^.]{0,40}\b(transship|subpoena)\b[^.]{0,20}\b(would|should|must)\b",
    r"\bask(ed|s)? (me|us) (whether|about)\b",
    r"\bthe senator (asks|asked|wonders)\b",
    r"\bsome (report|allege|claim|say)",
    r"\baccusation", r"\ballegation",
]
ALLEGATION_ONLY = [
    r"\bthey (say|claim|allege)\b", r"\breportedly\b",
    r"\baccording to (reports|the article|sources)\b",
]

TRANSIT_SUBJECT = re.compile(
    r"transship|crack ?down|divert|smuggl|rerout|re-?export|through (a )?"
    r"(third country|third countr|intermediar|singapore|malaysia|uae|dubai)",
    re.I)
SUBPOENA_SUBJECT = re.compile(
    r"subpoena|compelled (testimony|production|disclosure)|"
    r"document (request|production) (for|from|to)|delivery records",
    re.I)
TAIWAN_SUBJECT = re.compile(r"taiwan", re.I)
AFFIRM_PATTERNS = [
    # NOTE (A2 tightening): bare "will" was removed — "X will bring you
    # to justice" is enforcement rhetoric, not an affirmed pledge about
    # transshipment. Affirmation needs a pledge/crackdown/directive verb
    # bound to the conjunct's subject (patterns below are subject-bound
    # or evaluated only inside subject sentences).
    r"\bpledge", r"\bcommit", r"\bdirect(ed|s)?\b",
    r"\bannounc", r"\bnew (rule|policy|action|measure)",
    r"\bcrack ?down\b", r"\bintensif", r"\bstrengthen",
    r"\breview(ing|ed)?\b[^.]{0,40}\bsubpoena",
    r"\bsubpoena\b[^.]{0,40}\b(review|issued|will|has been)\b",
    r"\bunder (review|investigation)\b[^.]{0,60}\b(taiwan|deliver)",
    r"\bdeliver(y|ies)\b[^.]{0,60}\b(review|audit|subpoena|investigat)",
    r"\b(HHS|BIS|Commerce) (will|has|is)\b[^.]{0,60}\b(transship|subpoena|taiwan|deliver|enforc)",
]
NEGATION_NEAR = re.compile(r"\b(no|not|never|n't|without|refuse[ds]?)\b[^.]{0,25}$", re.I)


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    return [s.strip() for s in SENT_SPLIT.split(flat) if s.strip()]


@dataclass
class ConjunctResult:
    conjunct: str
    status: str                    # affirmed | denied | absent | hypothetical_only
    quotations: list[str] = field(default_factory=list)
    sentences_examined: int = 0


@dataclass
class TestimonyAdjudication:
    trigger_supported: bool
    transit: ConjunctResult
    subpoena_taiwan: ConjunctResult
    extraction: dict
    sentences_total: int
    basis: str


def _classify_sentence(s: str, subject_re: re.Pattern,
                       affirm_res: list[str]) -> str:
    low = s.lower()
    if any(re.search(p, low) for p in DENIAL_PATTERNS):
        return "denied"
    if any(re.search(p, low) for p in HYPOTHETICAL_PATTERNS + ALLEGATION_ONLY):
        return "hypothetical_only"
    if any(re.search(p, low) for p in affirm_res):
        # negation immediately preceding the affirmation verb kills it
        m = next((re.search(p, low) for p in affirm_res if re.search(p, low)), None)
        if m and NEGATION_NEAR.search(low[:m.start()]):
            return "denied"
        return "affirmed"
    if subject_re.search(s):
        return "subject_only"
    return "irrelevant"


def _adjudicate_conjunct(name: str, sentences: list[str],
                         subject_re: re.Pattern,
                         affirm_res: list[str]) -> ConjunctResult:
    affirmed, denied, hypo, subject_only = [], [], [], []
    for s in sentences:
        if not subject_re.search(s):
            continue
        c = _classify_sentence(s, subject_re, affirm_res)
        if c == "affirmed":
            affirmed.append(s)
        elif c == "denied":
            denied.append(s)
        elif c == "hypothetical_only":
            hypo.append(s)
        elif c == "subject_only":
            subject_only.append(s)
    examined = len(affirmed) + len(denied) + len(hypo) + len(subject_only)
    if affirmed:
        return ConjunctResult(name, "affirmed", affirmed[:3], examined)
    if denied and not subject_only:
        return ConjunctResult(name, "denied", denied[:3], examined)
    if hypo and not subject_only:
        return ConjunctResult(name, "hypothetical_only", hypo[:3], examined)
    return ConjunctResult(name, "absent",
                          (subject_only + hypo + denied)[:3], examined)


def adjudicate_testimony(*, pdf_path: str | Path,
                         claimed_txt_path: str | Path | None = None) -> TestimonyAdjudication:
    """Full A2 adjudication. Fails closed (UNKNOWN-preserving) on any
    extraction mismatch, missing file, or insufficient affirmation."""
    ext = verify_extraction(pdf_path, claimed_txt_path) \
        if claimed_txt_path else {
            "pdf_sha256": sha256_bytes(Path(pdf_path).read_bytes()),
            "extraction_matches": True, "claimed_text_present": False}
    text, _pages = extract_pdf_text(pdf_path)
    sentences = split_sentences(text)

    transit = _adjudicate_conjunct(
        "transshipment_pledge", sentences, TRANSIT_SUBJECT, AFFIRM_PATTERNS)
    # subpoena conjunct requires BOTH subpoena-subject AND Taiwan subject
    # in an affirmed sentence (compound conjunct, A2 fixture 4).
    taiwan_sentences = [s for s in sentences
                        if SUBPOENA_SUBJECT.search(s) and TAIWAN_SUBJECT.search(s)]
    sub = _adjudicate_conjunct(
        "taiwan_delivery_subpoena_review", taiwan_sentences,
        re.compile(r".", re.I), AFFIRM_PATTERNS)

    extraction_ok = ext.get("extraction_matches", False)
    supported = bool(extraction_ok
                     and transit.status == "affirmed"
                     and sub.status == "affirmed")
    if not extraction_ok:
        basis = ("Extraction does NOT match claimed text (or claimed text "
                 "absent while required) — semantics computed on fresh "
                 "PDF extract but trigger cannot be supported; UNKNOWN.")
    elif supported:
        basis = ("Both conjuncts affirmed in non-negated, non-hypothetical "
                 "sentences from the hash-verified testimony.")
    else:
        basis = (f"Trigger NOT supported: transshipment={transit.status}, "
                 f"taiwan_subpoena={sub.status}. Compound trigger requires "
                 f"BOTH affirmed; UNKNOWN preserved.")
    return TestimonyAdjudication(
        trigger_supported=supported, transit=transit, subpoena_taiwan=sub,
        extraction=ext, sentences_total=len(sentences), basis=basis)
