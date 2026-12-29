from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.probability_airlock import (
    brier_score,
    calibration_table,
    drawer_hash,
    evaluate,
    expected_calibration_error,
    load_forecasts,
    log_loss,
    split_by_date,
)


def forecast(date: str, probability: float, outcome: int) -> dict:
    return {"date": date, "probability": probability, "outcome": outcome}


def powered_forecasts(*, useful: bool = True) -> list[dict]:
    rows = [
        forecast(f"2025-12-{day:02d}", 0.5, day % 2)
        for day in range(1, 21)
    ]
    for index in range(100):
        outcome = index % 2
        probability = (0.9 if outcome else 0.1) if useful else 0.5
        rows.append(forecast(f"2026-01-{(index % 28) + 1:02d}", probability, outcome))
    return rows


def test_split_is_strictly_time_based() -> None:
    rows = [
        forecast("2025-12-31", 0.2, 0),
        forecast("2026-01-01", 0.8, 1),
    ]
    train, test = split_by_date(rows, "2026-01-01")
    assert [row["date"] for row in train] == ["2025-12-31"]
    assert [row["date"] for row in test] == ["2026-01-01"]


def test_proper_scores_reward_better_forecasts() -> None:
    good = [forecast("2026-01-01", 0.9, 1), forecast("2026-01-02", 0.1, 0)]
    poor = [forecast("2026-01-01", 0.1, 1), forecast("2026-01-02", 0.9, 0)]
    assert brier_score(good) < brier_score(poor)
    assert log_loss(good) < log_loss(poor)


def test_calibration_table_includes_probability_one() -> None:
    table = calibration_table([forecast("2026-01-01", 1.0, 1)], bins=5)
    assert table[-1]["n"] == 1
    assert expected_calibration_error(table) == 0.0


def test_power_gate_refuses_small_test_drawer() -> None:
    result = evaluate(
        powered_forecasts()[:25],
        boundary="2026-01-01",
        min_test_n=10,
        candidate_id="small",
        trial_count=1,
    )
    assert result["verdict"] == "INSUFFICIENT_TEST_DATA"


def test_useful_forecast_passes_both_proper_scores() -> None:
    result = evaluate(
        powered_forecasts(useful=True),
        boundary="2026-01-01",
        min_test_n=100,
        max_ece=0.11,
        candidate_id="useful",
        trial_count=3,
    )
    assert result["verdict"] == "PASS_PROPER_SCORING_GATE"
    assert result["brier_skill_score"] > 0
    assert result["trial_count_declared"] == 3


def test_uninformative_forecast_does_not_beat_baseline() -> None:
    result = evaluate(
        powered_forecasts(useful=False),
        boundary="2026-01-01",
        min_test_n=100,
        candidate_id="uninformative",
        trial_count=1,
    )
    assert result["verdict"] == "REJECT_BASELINE_NOT_BEATEN"


def test_hash_changes_when_forecast_changes() -> None:
    rows = powered_forecasts()
    changed = [dict(row) for row in rows]
    changed[-1]["probability"] = 0.8
    assert drawer_hash(rows) != drawer_hash(changed)


def test_csv_loader_rejects_probability_outside_unit_interval(tmp_path: Path) -> None:
    path = tmp_path / "forecasts.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "probability", "outcome"])
        writer.writeheader()
        writer.writerow({"date": "2026-01-01", "probability": 1.2, "outcome": 1})

    with pytest.raises(ValueError, match="outside"):
        load_forecasts(path)
