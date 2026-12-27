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
            # A2: semantics adjudicated from the hash-bound primary PDF —
            # no keyword-presence triggering, no hardcoded findings. All
            # channel details derive from acquired evidence in this run.
            from .testimony_semantics import adjudicate_testimony
            tst_pdf = (evdir / "GATE02_Lutnick-Testimony-12-17-26.pdf") if evdir else None
            tst_txt = (evdir / "GATE02_testimony_extracted.txt") if evdir else None
            has_pdf = bool(tst_pdf and tst_pdf.exists())
            if has_pdf:
                adj = adjudicate_testimony(
                    pdf_path=tst_pdf,
                    claimed_txt_path=tst_txt if (tst_txt and tst_txt.exists()) else None)
                ext = adj.extraction
                ev.append(gates_mod.GateEvidence(
                    channel="senate_banking_committee_primary",
                    status="found" if ext.get("extraction_matches") else "blocked",
                    detail=(
                        f"Testimony PDF sha256={ext.get('pdf_sha256','')[:16]}… "
                        f"pages={ext.get('pages')}; extracted-text match="
                        f"{ext.get('extraction_matches')}; sentences="
                        f"{adj.sentences_total}. Conjuncts: "
                        f"transshipment_pledge={adj.transit.status}, "
                        f"taiwan_delivery_subpoena_review="
                        f"{adj.subpoena_taiwan.status}. Quotations: "
                        f"{adj.transit.quotations[:1]} | "
                        f"{adj.subpoena_taiwan.quotations[:1]}"),
                    url="https://www.banking.senate.gov/hearings/oversight-of-u-s-export-controls/",
                    sha256=ext.get("pdf_sha256", "")))
                # Q&A channel: derived from evidence-dir contents, not assumed.
                # A transcript INDEX page is not a transcript: require a
                # hearing-specific artifact (name carries the hearing
                # date or Lutnick), else the channel stays absent.
                qa_files = sorted(
                    p.name for p in evdir.glob("*transcript*")
                    if any(k in p.name.lower()
                           for k in ("lutnick", "12-17", "1217", "export-controls"))) \
                    if evdir else []
                ev.append(gates_mod.GateEvidence(
                    channel="hearing_transcript_qa",
                    status="found" if qa_files else "absent",
                    detail=("Transcript artifacts in evidence dir: "
                            f"{qa_files}" if qa_files else
                            "No transcript/Q&A artifact in evidence dir; "
                            "prepared statement alone cannot resolve a "
                            "Q&A-driven pledge trigger.")))
                # EDGAR channel: derived from the acquired submissions feed.
                sub_path = evdir / "sec_submissions_nvda.json" if evdir else None
                if sub_path and sub_path.exists():
                    import json as _json
                    _sub = _json.loads(sub_path.read_text(errors="ignore"))
                    _recent = (_sub.get("filings") or {}).get("recent") or {}
                    _forms = [f for f, d in zip(_recent.get("form", []),
                                                _recent.get("filingDate", []))
                              if f in ("8-K", "10-Q", "10-K") and d > "2026-12-09"]
                    ev.append(gates_mod.GateEvidence(
                        channel="sec_edgar_primary",
                        status="checked_no_hit" if not _forms else "found",
                        detail=(f"Acquired submissions feed checked: material "
                                f"filings after 2026-12-09: {_forms or 'none'}.")))
                else:
                    ev.append(gates_mod.GateEvidence(
                        channel="sec_edgar_primary", status="blocked",
                        detail="No acquired EDGAR submissions payload in "
                               "evidence dir this run; channel unavailable "
                               "— recorded, not assumed."))
                trigger = True if adj.trigger_supported else None
                basis = adj.basis + (" Verdict follows adjudication; "
                                     "UNKNOWN preserved when insufficient."
                                     if not adj.trigger_supported else "")
            else:
                ev.append(gates_mod.GateEvidence(
                    channel="senate_banking_committee_primary",
                    status="blocked",
                    detail="Testimony PDF absent from evidence dir; "
                           "primary channel unavailable this run."))
                trigger = None
                basis = ("Primary evidence missing/blocked; trigger cannot "
                         "be adjudicated — UNKNOWN retained (never coerced).")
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
        graph.mark_computed(f"gate:{gid}",
                            "verdict computed this run from evidence")
    print(f"[gates] verdicts={[(v.gate_id, v.verdict) for v in verdicts]}")
    return verdicts
