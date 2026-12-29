#!/usr/bin/env python3
"""Fail-closed out-of-sample gate for binary probability forecasts.

This is a Zone-B falsification primitive: it scores already-produced forecasts.
It does not tune models, choose thresholds, place orders, or infer causality.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_MIN_TEST_N = 100
DEFAULT_BINS = 10
_EPSILON = 1e-15

Forecast = dict[str, Any]


def load_forecasts(
    path: Path,
    *,
    date_column: str = "date",
    probability_column: str = "probability",
    outcome_column: str = "outcome",
) -> list[Forecast]:
    """Load and validate binary forecasts from CSV."""
    rows: list[Forecast] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {date_column, probability_column, outcome_column}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")

        for line_number, raw in enumerate(reader, start=2):
            try:
                date = dt.date.fromisoformat(raw[date_column].strip()).isoformat()
                probability = float(raw[probability_column])
                outcome = int(raw[outcome_column])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid forecast at CSV line {line_number}") from exc
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(f"probability outside [0, 1] at CSV line {line_number}")
            if outcome not in (0, 1):
                raise ValueError(f"outcome must be 0 or 1 at CSV line {line_number}")
            rows.append({"date": date, "probability": probability, "outcome": outcome})
    return rows


def split_by_date(
    forecasts: list[Forecast], boundary: str
) -> tuple[list[Forecast], list[Forecast]]:
    """Split chronologically; the boundary belongs to the untouched test set."""
    dt.date.fromisoformat(boundary)
    train = [row for row in forecasts if row["date"] < boundary]
    test = [row for row in forecasts if row["date"] >= boundary]
    return train, test


def brier_score(forecasts: list[Forecast]) -> float:
    return sum(
        (row["probability"] - row["outcome"]) ** 2 for row in forecasts
    ) / len(forecasts)


def log_loss(forecasts: list[Forecast]) -> float:
    total = 0.0
    for row in forecasts:
        probability = min(1.0 - _EPSILON, max(_EPSILON, row["probability"]))
        outcome = row["outcome"]
        total -= outcome * math.log(probability) + (1 - outcome) * math.log(
            1.0 - probability
        )
    return total / len(forecasts)


def calibration_table(
    forecasts: list[Forecast], bins: int = DEFAULT_BINS
) -> list[dict[str, Any]]:
    """Return equal-width reliability bins, including empty bins explicitly."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    grouped: list[list[Forecast]] = [[] for _ in range(bins)]
    for row in forecasts:
        index = min(bins - 1, int(row["probability"] * bins))
        grouped[index].append(row)

    table: list[dict[str, Any]] = []
    for index, rows in enumerate(grouped):
        count = len(rows)
        mean_probability = (
            sum(row["probability"] for row in rows) / count if count else None
        )
        observed_rate = sum(row["outcome"] for row in rows) / count if count else None
        table.append(
            {
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "n": count,
                "mean_probability": mean_probability,
                "observed_rate": observed_rate,
                "absolute_gap": (
                    abs(mean_probability - observed_rate) if count else None
                ),
            }
        )
    return table


def expected_calibration_error(table: list[dict[str, Any]]) -> float:
    total = sum(row["n"] for row in table)
    if not total:
        raise ValueError("cannot score an empty calibration table")
    return sum(
        row["n"] * row["absolute_gap"] for row in table if row["n"]
    ) / total


def drawer_hash(forecasts: list[Forecast]) -> str:
    payload = sorted(
        (row["date"], f"{row['probability']:.15g}", row["outcome"])
        for row in forecasts
    )
    blob = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def evaluate(
    forecasts: list[Forecast],
    *,
    boundary: str,
    min_test_n: int = DEFAULT_MIN_TEST_N,
    bins: int = DEFAULT_BINS,
    max_ece: float | None = None,
    candidate_id: str = "unspecified",
    trial_count: int = 1,
) -> dict[str, Any]:
    """Evaluate only the time-locked test drawer against train climatology."""
    if min_test_n < 1:
        raise ValueError("min_test_n must be positive")
    if trial_count < 1:
        raise ValueError("trial_count must be positive")
    if max_ece is not None and not 0.0 <= max_ece <= 1.0:
        raise ValueError("max_ece must be inside [0, 1]")

    train, test = split_by_date(forecasts, boundary)
    result: dict[str, Any] = {
        "schema": "sharpedge.probability_airlock.v1",
        "candidate_id": candidate_id,
        "trial_count_declared": trial_count,
        "boundary": boundary,
        "min_test_n": min_test_n,
        "train_n": len(train),
        "test_n": len(test),
        "test_hash_sha256": drawer_hash(test),
    }
    if not train:
        result["verdict"] = "INSUFFICIENT_TRAIN_DATA"
        return result
    if len(test) < min_test_n:
        result["verdict"] = "INSUFFICIENT_TEST_DATA"
        result["needed_more_forecasts"] = min_test_n - len(test)
        return result

    climatology = sum(row["outcome"] for row in train) / len(train)
    baseline = [dict(row, probability=climatology) for row in test]
    model_brier = brier_score(test)
    baseline_brier = brier_score(baseline)
    model_log_loss = log_loss(test)
    baseline_log_loss = log_loss(baseline)
    table = calibration_table(test, bins)
    ece = expected_calibration_error(table)

    result.update(
        {
            "train_climatology": climatology,
            "brier_score": model_brier,
            "baseline_brier_score": baseline_brier,
            "brier_skill_score": (
                1.0 - model_brier / baseline_brier
                if baseline_brier > 0.0
                else None
            ),
            "log_loss": model_log_loss,
            "baseline_log_loss": baseline_log_loss,
            "expected_calibration_error": ece,
            "max_ece": max_ece,
            "calibration_bins": table,
        }
    )
    beats_baseline = (
        model_brier < baseline_brier and model_log_loss < baseline_log_loss
    )
    calibration_passes = max_ece is None or ece <= max_ece
    if not beats_baseline:
        result["verdict"] = "REJECT_BASELINE_NOT_BEATEN"
    elif not calibration_passes:
        result["verdict"] = "REJECT_CALIBRATION_GAP"
    else:
        result["verdict"] = "PASS_PROPER_SCORING_GATE"
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--trial-count", type=int, required=True)
    parser.add_argument("--min-test-n", type=int, default=DEFAULT_MIN_TEST_N)
    parser.add_argument("--bins", type=int, default=DEFAULT_BINS)
    parser.add_argument("--max-ece", type=float)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    forecasts = load_forecasts(args.forecasts)
    result = evaluate(
        forecasts,
        boundary=args.boundary,
        min_test_n=args.min_test_n,
        bins=args.bins,
        max_ece=args.max_ece,
        candidate_id=args.candidate_id,
        trial_count=args.trial_count,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["verdict"] == "PASS_PROPER_SCORING_GATE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
