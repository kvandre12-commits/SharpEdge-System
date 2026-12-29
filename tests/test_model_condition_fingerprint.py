from pathlib import Path

from scripts.model_condition_fingerprint import (
    compare,
    fingerprint,
    semantic_records,
)


def digest(source: str) -> str:
    return fingerprint(semantic_records(source, "fixture.py"))


def test_comments_formatting_and_imports_do_not_change_semantic_fingerprint():
    left = "import old_provider\n# note\nif confidence >= 0.55:\n    allowed = True\n"
    right = "import new_provider\n\nif confidence>=.55:\n    allowed=True  # same gate\n"
    assert digest(left) == digest(right)


def test_threshold_mutation_changes_fingerprint():
    before = "if trade_edge_confidence >= 0.55:\n    trade_allowed = True\n"
    after = "if trade_edge_confidence >= 0.65:\n    trade_allowed = True\n"
    assert digest(before) != digest(after)


def test_sensitive_weight_assignment_changes_fingerprint():
    assert digest("risk_weight = 0.20\n") != digest("risk_weight = 0.25\n")


def test_current_agent_conditions_match_committed_baseline():
    result = compare()
    assert result["conditions_unchanged"], result["changed_files"]
    assert result["file_count"] >= 25
    assert result["semantic_record_count"] >= 200
