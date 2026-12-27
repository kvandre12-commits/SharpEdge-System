"""A2 adversarial fixtures for GATE-02 testimony semantics.

Each fixture is a REAL PDF generated in-test (pypdf), so extraction,
hashing and adjudication run end-to-end. None of the denial /
hypothetical / unrelated / partial / mismatched-text / missing-evidence
fixtures may produce TRIGGERED. Only the genuine compound affirmation
control may.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.qf5.testimony_semantics import adjudicate_testimony  # noqa: E402


def _make_pdf(tmp_path, name, sentences):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject
    w = PdfWriter()
    page = w.add_blank_page(612, 792)
    text = " ".join(sentences)
    # minimal uncompressed content stream with Tj text
    esc = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    stream = DecodedStreamObject()
    stream.set_data(
        f"BT /F1 11 Tf 50 700 Td ({esc}) Tj ET".encode())
    page[NameObject("/Contents")] = w._add_object(stream)
    font = DictionaryObject()
    font.update({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    fonts = DictionaryObject()
    fonts[NameObject("/F1")] = w._add_object(font)
    resources = DictionaryObject()
    resources[NameObject("/Font")] = fonts
    page[NameObject("/Resources")] = resources
    p = tmp_path / name
    with open(p, "wb") as fh:
        w.write(fh)
    return p


def _txt(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


BASE = "Chairman Scott, Ranking Member Warren, thank you for the opportunity to address the committee today."


def test_fixture_explicit_denial_not_triggered(tmp_path):
    pdf = _make_pdf(tmp_path, "denial.pdf", [
        BASE,
        "We will not pursue new transshipment crackdowns at this time.",
        "There is no transshipment pledge in this proposal.",
        "We have no plans to issue any subpoena regarding Taiwan deliveries.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert not adj.trigger_supported
    assert adj.transit.status == "denied"


def test_fixture_unrelated_subpoena_not_triggered(tmp_path):
    pdf = _make_pdf(tmp_path, "unrelated.pdf", [
        BASE,
        "The committee's subpoena for bank records in the housing inquiry will proceed on schedule.",
        "Our export control penalties grew from sixteen million to three hundred twenty four million dollars.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert not adj.trigger_supported
    assert adj.subpoena_taiwan.status == "absent"  # no Taiwan subject


def test_fixture_hypothetical_not_triggered(tmp_path):
    pdf = _make_pdf(tmp_path, "hypo.pdf", [
        BASE,
        "If asked whether we would crack down on transshipment, I would consider the question carefully.",
        "Some reports allege diversion through Singapore, but we have made no pledge on transshipment.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert not adj.trigger_supported
    assert adj.transit.status in ("hypothetical_only", "denied", "absent")


def test_fixture_partial_compound_not_triggered(tmp_path):
    # transshipment affirmed, taiwan-subpoena absent -> compound fails
    pdf = _make_pdf(tmp_path, "partial.pdf", [
        BASE,
        "We will crack down on transshipment through third countries starting next month.",
        "Our enforcement of export controls is stronger than ever before.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert adj.transit.status == "affirmed"
    assert adj.subpoena_taiwan.status == "absent"
    assert not adj.trigger_supported


def test_fixture_genuine_compound_triggers(tmp_path):
    pdf = _make_pdf(tmp_path, "genuine.pdf", [
        BASE,
        "We will crack down on transshipment through third countries starting next month.",
        "The subpoena for Taiwan delivery records will be reviewed by this committee this week.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert adj.transit.status == "affirmed"
    assert adj.subpoena_taiwan.status == "affirmed"
    assert adj.trigger_supported
    assert adj.transit.quotations and adj.subpoena_taiwan.quotations


def test_fixture_extraction_mismatch_fails_closed(tmp_path):
    pdf = _make_pdf(tmp_path, "real.pdf", [
        BASE,
        "We will crack down on transshipment through third countries starting next month.",
        "The subpoena for Taiwan delivery records will be reviewed by this committee this week.",
    ])
    other = _txt(tmp_path, "claimed.txt",
                 "We will crack down on transshipment and review the Taiwan "
                 "subpoena. This sentence is not in the PDF at all.")
    adj = adjudicate_testimony(pdf_path=pdf, claimed_txt_path=other)
    assert not adj.extraction["extraction_matches"]
    assert not adj.trigger_supported  # matched-looking handled text rejected


def test_fixture_missing_evidence_fails_closed(tmp_path):
    pdf = _make_pdf(tmp_path, "empty.pdf", [BASE,
                                            "Thank you for your time today."])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert not adj.trigger_supported
    assert adj.transit.status == "absent"
    assert adj.subpoena_taiwan.status == "absent"


def test_beta_counterexample_predicate_must_bind_subject(tmp_path):
    """Round-3 Beta counterexample, verbatim: pledges about office
    efficiency/paperwork with trigger subjects merely discussed."""
    pdf = _make_pdf(tmp_path, "beta.pdf", [
        BASE,
        "We pledge to improve office efficiency while discussing transshipment.",
        "We commit to reducing paperwork while discussing a Taiwan subpoena.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert not adj.trigger_supported
    assert adj.transit.status != "affirmed"
    assert adj.subpoena_taiwan.status != "affirmed"


def test_beta_retraction_overrides_affirmation(tmp_path):
    pdf = _make_pdf(tmp_path, "retract.pdf", [
        BASE,
        "We will crack down on transshipment through third countries starting next month.",
        "Let me be clear on transshipment: we will not crack down on transshipment this year.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert not adj.trigger_supported
    assert adj.transit.status == "denied"


def test_beta_reported_speech_not_witness_pledge(tmp_path):
    pdf = _make_pdf(tmp_path, "reported.pdf", [
        BASE,
        "The senator says we will crack down on transshipment through third countries.",
    ])
    adj = adjudicate_testimony(pdf_path=pdf)
    assert adj.transit.status != "affirmed"
    assert not adj.trigger_supported
