"""Travel time home if setting off now."""

from __future__ import annotations

from datetime import datetime

import pytest

from custom_components.home_eta.core.features import feature_vector
from custom_components.home_eta.core.points import Point
from custom_components.home_eta.core.travel import DEFAULT_SPEED_MS, TravelModel
from custom_components.home_eta.core.trips import build_samples
from custom_components.home_eta.core.zones import ZoneTracker

from .sim import HOME, TZ, WORK_BEARING, WORK_DIST, history, offset, zones

CAP = 180


def test_untrained_uses_default_speed():
    m = TravelModel(CAP)
    f = feature_vector([Point(0, *offset(HOME.lat, HOME.lon, 0, 2700))], HOME, TZ)
    assert m.predict(f) == pytest.approx(2.7 * 1000 * 1.3 / DEFAULT_SPEED_MS / 60)


def test_learns_the_commute_while_still_at_work():
    m = TravelModel(CAP)
    r = m.fit(build_samples(history(days=40), HOME, cap_min=CAP, tz=TZ, zones=zones()))
    assert r.trips >= 30 and 13 < r.speed_kmh < 25, r  # the commuter rides at 4-5 m/s, straight
    # Sitting at work mid-afternoon: not heading home, but the ride itself is ~15 minutes.
    work = offset(HOME.lat, HOME.lon, WORK_BEARING, WORK_DIST)
    t = datetime(2026, 12, 1, 15, 0, tzinfo=TZ).timestamp()
    pts = [Point(t - 300, *work, 0.0), Point(t, *work, 0.0)]
    tracker = ZoneTracker(zones())
    for p in pts:
        tracker.update(p)
    minutes = m.predict(feature_vector(pts, HOME, TZ, tracker.features(t)))
    assert minutes == pytest.approx(WORK_DIST / 4.5 / 60, abs=4)
    assert type(minutes) is float and type(r.uses_model) is bool
