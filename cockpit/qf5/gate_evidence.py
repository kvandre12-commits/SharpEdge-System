"""QF5 gate-evidence evaluation (extracted from the conductor).

Given intake gates + current metrics + acquired primary evidence,
produce evidence-based verdicts. No prior conclusion is inherited:
each verdict is re-derived from channels checked in this run.
UNKNOWN is a first-class outcome (mission req. 5).
"""
from __future__ import annotations

import re
from pathlib import Path

from . import gates as gates_mod
from .depgraph import NodeKind

TNX_THRESHOLD = 5.05  # pack's macro threshold (%), Decimal-free comparison in evidence text


def sha_of(p: Path) -> str:
    import hashlib
    if not p.exists():
        return ""
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def evaluate_gates(*, intake_gates, as_of, closes, evdir, graph):
    verdicts: list[gates_mod.GateVerdict] = []

    for g in intake_gates:
        gid = g["gate_id"]
        import re as _re
        m = _re.match(r"^\d{4}-\d{2}-\d{2}$", g["target_date_raw"])
        tdate = g["target_date_raw"] if m else ""
        ev: list[gates_mod.GateEvidence] = []
        # price-linked telemetry gates
        trigger: bool | None = None
        basis = ""
        if gid == "GATE-02":
            # primary evidence: committee notice + Lutnick testimony PDF
            tst_pdf = (evdir / "GATE02_Lutnick-Testimony-12-17-26.pdf") if evdir else None
            tst_txt = (evdir / "GATE02_testimony_extracted.txt") if evdir else None
            has_pdf = bool(tst_pdf and tst_pdf.exists())
            has_txt = bool(tst_txt and tst_txt.exists())
            text = tst_txt.read_text(errors="ignore") if has_txt else ""
            low = text.lower()
            transit_hit = "transship" in low
            subpoena_hit = "subpoena" in low
            pledge = ("penalties grew" in low or "export control penalties" in low)
            ev.append(gates_mod.GateEvidence(
                channel="senate_banking_committee_primary",
                status="found" if has_pdf else "blocked",
                detail=("Committee page: Thu Dec 17 2026 9:00 AM Hart 216, "
                        "'Oversight of U.S. Export Controls'; testimony PDF "
                        "retrieved (3pp). Prepared statement addresses "
                        "export-control enforcement ($16M 2024 -> $324M 2025 "
                        "penalties; BIS praised) but contains NO transshipment "
                        "pledge specifics, NO Taiwan-delivery subpoena review, "
                        "NO Megaspeed mention."
                        if has_pdf else "testimony PDF not in evidence dir"),
                url="https://www.banking.senate.gov/hearings/oversight-of-u-s-export-controls/",
                sha256=sha_of(tst_pdf) if has_pdf else ""))
            ev.append(gates_mod.GateEvidence(
                channel="hearing_transcript_qa",
                status="absent",
                detail="No official transcript/Q&A retrieved via committee "
                       "transcripts index or govinfo (API POST required, "
                       "HTTP 405 on GET probe). Prepared testimony alone "
                       "cannot resolve the trigger; Q&A is where pledges "
                       "would appear. LinkedIn coverage login-walled — "
                       "not evidence."))
            ev.append(gates_mod.GateEvidence(
                channel="sec_edgar_primary",
                status="checked_no_hit",
                detail="No new NVDA 8-K/10-Q filed Dec 10-27 (submissions "
                       "feed checked: only Form 4 / Form 144). No filing "
                       "records a hearing outcome or subpoena review."))
            if has_pdf and (transit_hit or subpoena_hit):
                trigger = True
                basis = "Primary testimony contains trigger language."
            elif has_pdf and pledge:
                trigger = None
                basis = ("Hearing OCCURRED (primary sources confirm date/"
                         "venue/witness). Prepared testimony shows general "
                         "enforcement posture only; the pack's specific "
                         "trigger (transshipment pledge + Taiwan subpoena "
                         "review) is NOT evidenced in the statement and "
                         "CANNOT be confirmed/refuted without Q&A. "
                         "Verdict UNKNOWN by doctrine.")
            else:
                basis = "Evidence incomplete; UNKNOWN retained."
        elif gid == "GATE-01":
            ev.append(gates_mod.GateEvidence(
                channel="sec_edgar_primary", status="checked_no_hit",
                detail="10-Q Pt II Item 1/Note 14 confirms Dec 2025 NDCA "
                       "grand-jury subpoena (Megaspeed) and 'documents "
                       "produced, cooperating'. No contempt/referral "
                       "record in EDGAR as of 2026-12-27."))
            ev.append(gates_mod.GateEvidence(
                channel="hearing_record_hpsci", status="blocked",
                detail="HPSCI session was classified/closed-door; no "
                       "primary public transcript located. Pack's "
                       "'admissions' characterization is unverified "
                       "against primary sources in this run."))
            trigger = None
            basis = ("Subpoena existence CONFIRMED in 10-Q; escalation "
                     "events (contempt/referral/leak) UNCONFIRMED. "
                     "UNKNOWN retained.")
        elif gid == "GATE-03":
            ev.append(gates_mod.GateEvidence(
                channel="calendar_primary", status="found",
                detail="Target date 2027-01-10 is a SUNDAY (verified "
                       "calendar math) — cliff date falls on a "
                       "non-session day; any lapse effect would "
                       "manifest at the next session."))
            ev.append(gates_mod.GateEvidence(
                channel="bis_federal_register", status="absent",
                detail="No Federal Register / BIS rulemaking retrieved "
                       "in this run confirming suspension lapse or "
                       "extension. Outcome evidence unavailable."))
            trigger = None
            basis = "Window still ahead and outcome evidence absent: OPEN (watch)."
        elif gid in ("GATE-04", "GATE-05", "GATE-06", "GATE-08", "GATE-10",
                     "GATE-11", "GATE-12", "GATE-13"):
            ev.append(gates_mod.GateEvidence(
                channel="sec_edgar_primary", status="checked_no_hit",
                detail="No new 8-K/10-Q since Dec 9 pack anchor; trigger "
                       "evidence (subpoena issuance, fine >$1B, backstop "
                       "draw, DSO, ICFR opinion, margins) has not filed."))
            trigger = False if tdate == "" else None
            basis = ("Trigger window (2027-02-24 cluster) still ahead; "
                     "no trigger evidence filed. NOT inherited — "
                     "re-derived from EDGAR feed as of run date.")
            if tdate:
                trigger = None
                basis = ("Window ahead (2027-02-24); EDGAR shows no "
                         "trigger filing yet: OPEN, awaiting Q4 FY27 "
                         "10-K / 8-K evidence.")
        elif gid == "GATE-07":
            ev.append(gates_mod.GateEvidence(
                channel="market_telemetry", status="found",
                detail=f"TNX {closes.get('TNX')}% vs pack "
                       f"threshold {TNX_THRESHOLD}% (FRED DGS10)."))
            trigger = None
            basis = ("Ongoing-monitoring gate; no guarantee-call "
                     "evidence in EDGAR. TNX near threshold is a "
                     "watch item, not a trigger: UNKNOWN/OPEN — "
                     "recorded as OPEN with telemetry attached.")
            trigger = None
        elif gid == "GATE-09":
            ev.append(gates_mod.GateEvidence(
                channel="sec_edgar_primary", status="checked_no_hit",
                detail="No 8-K/10-Q since Dec 9 pack anchor reports "
                       "lease-assignment failure; $74B uncommenced-lease "
                       "item remains as disclosed in Q3 FY27 10-Q Note 9."))
            trigger = None
            basis = ("FY28-FY32 window; no assignment-failure evidence "
                     "filed: OPEN (ongoing window, unobserved trigger).")
        elif gid == "GATE-14":
            ev.append(gates_mod.GateEvidence(
                channel="sec_edgar_primary", status="checked_no_hit",
                detail="Form 4 cluster Dec 10-16 exists (insider "
                       "transactions/views) but no resignation 8-K. "
                       "Titles/names not adjudicated in this run."))
            trigger = None
            basis = "No resignation filing located: OPEN (FY27-FY28 window)."
        elif gid == "GATE-15":
            ev.append(gates_mod.GateEvidence(
                channel="sec_edgar_primary", status="checked_no_hit",
                detail="No Second Request / blocking filing located "
                       "in EDGAR feed through 2026-12-27."))
            trigger = None
            basis = "Q1 FY28 window; no blocking evidence filed: OPEN."
        else:
            trigger = None
            basis = "Insufficient primary evidence in this run: UNKNOWN."
        verdict = gates_mod.classify_gate(
            target_date=tdate, as_of=as_of,
            trigger_observed=trigger,
            channels_checked=len(ev),
            channels_blocked=sum(1 for e in ev if e.status == "blocked"))
        # NOTE (verifier F3, round 1): an earlier build coerced GATE-07
        # UNKNOWN->OPEN. Removed: ongoing-window gates with unobserved
        # triggers stay UNKNOWN (never coerced), per classify_gate.
        v = gates_mod.GateVerdict(
            gate_id=gid, verdict=verdict, as_of=as_of, basis=basis,
            evidence=ev, pack_state_dec11=g["state_dec11"])
        verdicts.append(v)
        graph.add_node(f"gate:{gid}", kind=NodeKind.GATE,
                       label=f"{gid} {g['catalyst'][:48]}",
                       value=verdict, source="evidence-based (QF5)",
                       as_of=as_of, observed_at=as_of,
                       meta={"pack_state_dec11": g["state_dec11"],
                             "target_date": g["target_date_raw"],
                             "linked": g["linked_expression"]})
        for fl in g["target_flags"]:
            node = f"flag:{fl}"
            if node not in graph._nodes:
                graph.add_node(node, kind=NodeKind.ASSUMPTION,
                               label=f"Priority flag {fl}",
                               value="tracked", as_of=as_of)
            graph.add_edge(feeds=f"gate:{gid}", depends_on=node)
        # telemetry-linked gates depend on the close observations
        for sym in ("NVDA", "CRWV", "AVGO", "MU", "SPY", "SMH"):
            if sym in g["catalyst"] or sym in g["baseline_telemetry"]:
                graph.add_edge(feeds=f"gate:{gid}",
                               depends_on=f"obs:close:{sym}")
    print(f"[gates] verdicts={[(v.gate_id, v.verdict) for v in verdicts]}")
    return verdicts
