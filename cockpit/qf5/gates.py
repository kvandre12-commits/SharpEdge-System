"""QF5 gate re-underwriting — evidence-based verdicts, no inheritance.

Every gate gets a verdict drawn ONLY from current evidence:
  TRIGGERED    trigger condition observed in primary evidence
  NOT_TRIGGERED trigger condition observably false / window passed clean
  OPEN         window still ahead, no trigger evidence yet
  UNKNOWN      evidence unavailable or channel blocked — retained
               verbatim (mission req. 5). Never coerced to False.
  SUPERSEDED   gate premise contradicted by primary evidence

A gate whose target date has passed with no primary-source outcome
record is UNKNOWN, not "not triggered". Absence of evidence is
recorded as absence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TRIGGERED = "triggered"
NOT_TRIGGERED = "not_triggered"
OPEN = "open"
UNKNOWN = "unknown"
SUPERSEDED = "superseded"

# pack state vocabulary -> neutral predecessor label
PACK_STATES = ("ACTIVE / ESCALATED", "PENDING")


@dataclass
class GateEvidence:
    channel: str                  # e.g. "senate_banking_committee_primary"
    status: str                   # found | blocked | absent | checked_no_hit
    detail: str = ""
    url: str = ""
    sha256: str = ""


@dataclass
class GateVerdict:
    gate_id: str
    verdict: str                  # one of the constants above
    as_of: str
    basis: str = ""
    evidence: list[GateEvidence] = field(default_factory=list)
    pack_state_dec11: str = ""
    inherited: bool = False       # ALWAYS False by construction

    def to_dict(self) -> dict:
        return {
            "gate_id": self.gate_id, "verdict": self.verdict,
            "as_of": self.as_of, "basis": self.basis,
            "pack_state_dec11": self.pack_state_dec11,
            "inherited": self.inherited,
            "evidence": [vars(e) for e in self.evidence],
        }


def classify_gate(*, target_date: str, as_of: str,
                  trigger_observed: bool | None,
                  premise_contradicted: bool = False,
                  channels_checked: int = 0,
                  channels_blocked: int = 0) -> str:
    """Pure verdict rule. trigger_observed: True/False/None(unknown)."""
    if premise_contradicted:
        return SUPERSEDED
    if trigger_observed is True:
        return TRIGGERED
    if trigger_observed is False:
        return NOT_TRIGGERED
    # unknown evidence:
    past = bool(target_date) and target_date < as_of
    if past:
        # window passed, outcome unobserved -> UNKNOWN (never NOT_TRIGGERED)
        return UNKNOWN
    if channels_blocked and channels_checked == 0:
        return UNKNOWN
    return OPEN
