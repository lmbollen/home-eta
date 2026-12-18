"""Live accuracy scoring at arrival."""

from __future__ import annotations

import pytest

from custom_components.home_eta.core.accuracy import Reported, TripScore, score_trip, summarise

ARRIVAL = 10_000.0


def test_scores_reports_in_the_last_hour():
    reports = [
        Reported(ARRIVAL - 2 * 3600, None, False, "heuristic"),  # long before: not scored, no alarm
        Reported(ARRIVAL - 1800, 25.0, True, "model"),  # predicted 5 min early
        Reported(ARRIVAL - 600, 12.0, True, "model"),  # predicted 2 min late
        Reported(ARRIVAL - 300, None, False, "heuristic"),  # missed: no ETA, not heading home
    ]
    s = score_trip(reports, ARRIVAL)
    assert s.reports == 3
    assert s.eta_error_min == pytest.approx((5 + 2) / 2)
    assert s.hit_rate == pytest.approx(2 / 3)
    assert s.false_alarms == 0
    assert s.model_share == pytest.approx(2 / 3)


def test_false_alarm_is_heading_home_far_too_early():
    s = score_trip([Reported(ARRIVAL - 3 * 3600, 10.0, True, "heuristic")], ARRIVAL)
    assert s.false_alarms == 1 and s.reports == 0 and s.eta_error_min is None


def test_nothing_to_score():
    assert score_trip([Reported(ARRIVAL - 3 * 3600, None, False, "model")], ARRIVAL) is None


def test_summary_and_roundtrip():
    scores = [score_trip([Reported(ARRIVAL - 600, m, True, "model")], ARRIVAL) for m in (10.0, 14.0, 7.0)]
    assert [TripScore.from_dict(s.to_dict()) for s in scores] == scores
    s = summarise(scores, last=2)
    assert s.trips == 2 and s.eta_error_min == pytest.approx((4 + 3) / 2) and s.last_trip_error_min == 3
