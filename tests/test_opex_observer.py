from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from opex_observer.model import (
    CANONICAL_WINDOW_SECONDS,
    ESTIMATOR_VERSION,
    ObservationClock,
    ObservationError,
    build_observation,
    canonical_eligibility,
    grade_primary_outcome,
    next_monthly_opex,
)
from opex_observer.storage import (
    atomic_write_json,
    render_card,
    write_immutable_json,
    write_immutable_raw,
)

UTC = dt.UTC


def clock(source_session: dt.date = dt.date(2026, 12, 15)) -> ObservationClock:
    return ObservationClock(
        observed_at=dt.datetime(2026, 12, 16, 9, 45, tzinfo=dt.timezone(dt.timedelta(hours=-5))),
        oi_source_session=source_session,
        received_at=dt.datetime(2026, 12, 16, 14, 44, tzinfo=UTC),
    )


def sample_book() -> dict:
    return {
        dt.date(2026, 12, 18): {
            600.0: {
                "C": {"gamma": 0.02, "open_interest": 100},
                "P": {"gamma": 0.03, "open_interest": 50},
            },
            605.0: {
                "C": {"gamma": 0.04, "open_interest": 200},
                "P": {"gamma": 0.02, "open_interest": 100},
            },
        },
        dt.date(2026, 12, 24): {
            605.0: {
                "C": {"gamma": 0.01, "open_interest": 100},
                "P": {"gamma": 0.01, "open_interest": 100},
            }
        },
    }


def observation() -> dict:
    return build_observation(
        symbol="SPY",
        spot=603.0,
        book=sample_book(),
        clock=clock(),
        source={"provider": "fixture"},
        raw_sha256="a" * 64,
    )


def test_rejects_same_session_oi_instead_of_merely_warning():
    invalid = clock(dt.date(2026, 12, 16))
    with pytest.raises(ObservationError, match="same-session OI"):
        invalid.validate()


def test_monthly_opex_is_third_friday_for_2026():
    assert next_monthly_opex(dt.date(2026, 12, 16)) == dt.date(2026, 12, 18)
    assert next_monthly_opex(dt.date(2026, 12, 19)) == dt.date(2027, 1, 15)


def test_builds_frozen_proxy_without_claiming_dealer_direction():
    result = observation()
    expiring = result["exposure"]["expiring"]

    assert result["authority"] == "none"
    assert result["research_only"] is True
    assert result["can_activate_trade"] is False
    assert result["estimator"]["version"] == ESTIMATOR_VERSION
    assert result["estimator"]["sign_interpretation"] == "proxy_only_not_observed_dealer_direction"
    assert expiring["signed_gamma_oi_proxy"] == pytest.approx(6.5)
    assert expiring["gross_gamma_oi_proxy"] == pytest.approx(13.5)
    assert result["exposure"]["candidate_pin"] == 605.0
    assert result["exposure"]["expiring_share_of_window_gross"] == pytest.approx(13.5 / 15.5)


def test_grades_only_frozen_pin_primary_outcome():
    result = grade_primary_outcome(observation(), 604.0)
    assert result["observation"]["primary_study_eligible"] is True
    assert result["primary_outcome"]["status"] == "graded"
    assert result["primary_outcome"]["value_bps"] == pytest.approx(10_000 / 603)


def test_canonical_window_tolerates_scheduler_jitter():
    # The 2026-12-16 scheduler woke at 09:44:59; the exact-minute check wrongly
    # rejected it. A bounded window must accept small jitter around 09:45:00.
    et = dt.timezone(dt.timedelta(hours=-5))
    near = dt.datetime(2026, 12, 16, 9, 44, 59, tzinfo=et)
    eligible, seconds = canonical_eligibility(near)
    assert eligible is True
    assert seconds == 1.0
    assert CANONICAL_WINDOW_SECONDS >= 1

    far = dt.datetime(2026, 12, 16, 9, 43, 0, tzinfo=et)
    eligible_far, seconds_far = canonical_eligibility(far)
    assert eligible_far is False
    assert seconds_far == 120.0


def test_jittered_observation_is_primary_study_eligible():
    et = dt.timezone(dt.timedelta(hours=-5))
    jittered = ObservationClock(
        observed_at=dt.datetime(2026, 12, 16, 9, 44, 59, tzinfo=et),
        oi_source_session=dt.date(2026, 12, 15),
        received_at=dt.datetime(2026, 12, 16, 14, 44, 59, tzinfo=UTC),
    )
    obs = build_observation(
        symbol="SPY",
        spot=603.0,
        book=sample_book(),
        clock=jittered,
        source={"provider": "fixture"},
        raw_sha256="c" * 64,
    )
    assert obs["observation"]["primary_study_eligible"] is True
    assert obs["observation"]["seconds_from_canonical"] == 1.0
    assert obs["observation"]["eligibility_reason"].startswith("within_canonical_window")


def test_noncanonical_snapshot_cannot_enter_primary_study():
    early_clock = ObservationClock(
        observed_at=dt.datetime(2026, 12, 16, 9, 14, tzinfo=dt.timezone(dt.timedelta(hours=-5))),
        oi_source_session=dt.date(2026, 12, 15),
        received_at=dt.datetime(2026, 12, 16, 14, 14, tzinfo=UTC),
    )
    early = build_observation(
        symbol="SPY",
        spot=603.0,
        book=sample_book(),
        clock=early_clock,
        source={"provider": "fixture"},
        raw_sha256="b" * 64,
    )
    assert early["observation"]["primary_study_eligible"] is False
    with pytest.raises(ObservationError, match="noncanonical observation"):
        grade_primary_outcome(early, 604.0)


def test_storage_is_immutable_and_cannot_target_signal_json(tmp_path: Path):
    signal = tmp_path / "outputs" / "signal.json"
    signal.parent.mkdir()
    signal.write_text('{"sentinel": true}\n', encoding="utf-8")

    raw_path, digest = write_immutable_raw(tmp_path / "data", "2026-12-16T14:45:00+00:00", {"raw": 1})
    archive = write_immutable_json(tmp_path / "data", "observations", observation())
    latest = tmp_path / "outputs" / "opex_observer" / "card_latest.json"
    atomic_write_json(latest, observation())

    assert raw_path.exists() and len(digest) == 64
    assert archive.exists() and latest.exists()
    assert json.loads(signal.read_text())["sentinel"] is True
    with pytest.raises(ValueError, match="authority artifact"):
        atomic_write_json(tmp_path / "opex_observer" / "signal.json", observation())


def test_card_labels_itself_research_only():
    text = render_card(observation())
    assert "RESEARCH ONLY" in text
    assert "Authority: NONE" in text
    assert "Cannot activate" in text
