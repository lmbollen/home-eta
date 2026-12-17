from __future__ import annotations

from datetime import datetime
from math import isnan

import pytest

from custom_components.home_eta.core.features import FEATURE_NAMES, IDX, feature_vector
from custom_components.home_eta.core.geo import bearing_deg, haversine_m
from custom_components.home_eta.core.model import HORIZON_MIN, MIN_TRIPS, EtaModel, heuristic
from custom_components.home_eta.core.points import Point
from custom_components.home_eta.core.trips import build_samples
from custom_components.home_eta.core.zones import ZoneTracker

from .sim import HOME, TZ, history, offset, ride, zones

CAP = 180


def test_geo():
    # One degree of latitude is about 111.2 km
    assert haversine_m(52, 5, 53, 5) == pytest.approx(111_195, rel=1e-3)
    assert bearing_deg(52, 5, 53, 5) == pytest.approx(0, abs=1e-6)
    assert bearing_deg(52, 5, 52, 6) == pytest.approx(90, abs=1)


def test_point_row_roundtrip():
    p = Point(1.0, 52.1234567, 5.7654321, 4.123, 271.25, 12.4)
    q = Point.from_row(p.to_row())
    assert q.ts == 1.0 and q.lat == pytest.approx(p.lat, abs=1e-6) and q.speed == pytest.approx(4.12)


def test_features_heading_home():
    frm = offset(HOME.lat, HOME.lon, 90, 3000)
    pts, _ = ride(0, frm, (HOME.lat, HOME.lon), 5.0)
    f = feature_vector(pts[:10], HOME, TZ)
    assert f[IDX["approach_pos_ms"]] == pytest.approx(5.0, rel=0.05)
    assert f[IDX["approach_course_ms"]] == pytest.approx(5.0, rel=0.05)
    assert f[IDX["bearing_sin"]] == pytest.approx(1, abs=0.01)  # east of home


def test_features_single_point_has_no_approach_rate():
    f = feature_vector([Point(0, 52.01, 5.0)], HOME, TZ)
    assert isnan(f[IDX["approach_pos_ms"]]) and isnan(f[IDX["speed_ms"]])


def test_labels_count_down_to_arrival():
    frm = offset(HOME.lat, HOME.lon, 0, 3000)
    pts, arrival = ride(1000, frm, (HOME.lat, HOME.lon), 5.0)
    s = build_samples([*pts, Point(arrival, HOME.lat, HOME.lon)], HOME, cap_min=CAP)
    assert len(s) == len(pts) and s.n_trips == 1
    assert s.y[0] == pytest.approx((arrival - 1000) / 60)
    assert s.y == sorted(s.y, reverse=True)


def test_unfinished_trip_is_left_out_until_capped():
    far = offset(HOME.lat, HOME.lon, 0, 3000)
    pts = [Point(0, *far), Point(600, *far)]
    assert len(build_samples(pts, HOME, cap_min=CAP)) == 0
    s = build_samples(pts, HOME, cap_min=CAP, now=CAP * 60 + 1)
    assert s.y == [CAP]


def test_heuristic():
    frm = offset(HOME.lat, HOME.lon, 90, 3000)
    pts, _ = ride(0, frm, (HOME.lat, HOME.lon), 5.0)
    early, mid, late = heuristic(feature_vector(pts[:10], HOME, TZ), CAP)
    assert early < mid < late < CAP
    still = [Point(0, *frm, 0.0), Point(300, *frm, 0.0)]
    assert heuristic(feature_vector(still, HOME, TZ), CAP) == (CAP, CAP, CAP)


def test_model_too_little_data_uses_heuristic():
    m = EtaModel(CAP)
    r = m.fit(build_samples(history(days=3), HOME, cap_min=CAP, tz=TZ))
    assert r.trips < MIN_TRIPS and not r.uses_model
    assert m.predict([0.0] * len(FEATURE_NAMES)).method == "heuristic"


def test_model_learns_commute():
    pts = history(days=40)
    m = EtaModel(CAP)
    r = m.fit(build_samples(pts, HOME, cap_min=CAP, tz=TZ))
    assert r.trips >= 30 and r.uses_model, r
    # Everything in the report ends up in entity attributes: plain Python types only, no numpy.
    for name in r.__slots__:
        value = getattr(r, name)
        assert value is None or type(value) in (bool, int, float, str), (name, type(value))
    assert r.model_mae < r.heuristic_mae

    # Cycling home from work, halfway: about 7.8 minutes to go. At the usual time the model is close; at an
    # hour it never saw a ride home, the movement still caps it at the heuristic's late estimate.
    work = offset(HOME.lat, HOME.lon, 60, 4000)
    for hour, tolerance in ((17, 1.5), (22, 6)):
        t0 = datetime(2026, 12, 1, hour, 5, tzinfo=TZ).timestamp()
        ride_pts, arrival = ride(t0, work, (HOME.lat, HOME.lon), 4.5)
        i = len(ride_pts) // 2
        p = m.predict(feature_vector(ride_pts[: i + 1], HOME, TZ))
        truth = (arrival - ride_pts[i].ts) / 60
        assert p.method == "model"
        assert p.early <= p.minutes <= p.late
        for name in p.__slots__:
            value = getattr(p, name)
            assert value is None or type(value) in (bool, float, str), (name, type(value))
        assert p.minutes == pytest.approx(truth, abs=tolerance), hour


def test_model_knows_when_not_heading_home():
    m = EtaModel(CAP)
    m.fit(build_samples(history(days=40), HOME, cap_min=CAP, tz=TZ))
    work = offset(HOME.lat, HOME.lon, 60, 4000)
    t = datetime(2026, 12, 1, 10, 0, tzinfo=TZ).timestamp()  # mid-morning at work
    p = m.predict(feature_vector([Point(t - 300, *work, 0.0), Point(t, *work, 0.0)], HOME, TZ))
    assert p.minutes > 120


def test_rotated_velocity_is_relative_to_home():
    for bearing in (0, 90, 200, 300):  # the side of home the person is on must not matter
        frm = offset(HOME.lat, HOME.lon, bearing, 3000)
        to_home, _ = ride(0, frm, (HOME.lat, HOME.lon), 5.0)
        f = feature_vector(to_home[:10], HOME, TZ)
        assert f[IDX["heading_cos"]] == pytest.approx(1, abs=0.01)
        assert f[IDX["sideways_ms"]] == pytest.approx(0, abs=0.1)
        away, _ = ride(0, frm, offset(HOME.lat, HOME.lon, bearing, 6000), 5.0)
        f = feature_vector(away[:10], HOME, TZ)
        assert f[IDX["heading_cos"]] == pytest.approx(-1, abs=0.01)
        assert f[IDX["approach_course_ms"]] == pytest.approx(-5, abs=0.1)


def test_direction_from_positions_when_phone_gives_no_course():
    frm = offset(HOME.lat, HOME.lon, 90, 3000)
    pts, _ = ride(0, frm, (HOME.lat, HOME.lon), 5.0)
    bare = [Point(p.ts, p.lat, p.lon) for p in pts[:10]]
    f = feature_vector(bare, HOME, TZ)
    assert f[IDX["heading_cos"]] == pytest.approx(1, abs=0.01)
    assert f[IDX["approach_course_ms"]] == pytest.approx(5, rel=0.05)


def test_zone_tracker():
    z = zones()
    work = (z[1].lat, z[1].lon)
    tracker = ZoneTracker(z)
    tracker.update(Point(0, HOME.lat, HOME.lon))
    assert tracker.features(0)[0] == 0  # in zone.home
    tracker.update(Point(60, *offset(HOME.lat, HOME.lon, 0, 1000)))
    zone, last, since = tracker.features(120)
    assert isnan(zone) and last == 0 and since == pytest.approx(1)
    tracker.update(Point(600, *work))
    tracker.update(Point(900, *offset(*work, 0, 1000)))
    zone, last, since = tracker.features(960)
    assert isnan(zone) and last == 1 and since == pytest.approx(1)


def test_confidence():
    m = EtaModel(CAP, zones())
    r = m.fit(build_samples(history(days=40), HOME, cap_min=CAP, tz=TZ, zones=m.zones))
    assert r.uses_classifier, r
    assert r.classifier_error_rate < r.heuristic_error_rate

    work = offset(HOME.lat, HOME.lon, 60, 4000)
    tracker = ZoneTracker(m.zones)
    t = datetime(2026, 12, 1, 10, 0, tzinfo=TZ).timestamp()
    at_work = [Point(t - 300, *work, 0.0), Point(t, *work, 0.0)]
    for p in at_work:
        tracker.update(p)
    p = m.predict(feature_vector(at_work, HOME, TZ, tracker.features(t)))
    assert p.confidence < 0.2 and not p.heading_home

    t0 = datetime(2026, 12, 1, 17, 5, tzinfo=TZ).timestamp()
    ride_pts, _ = ride(t0, work, (HOME.lat, HOME.lon), 4.5)
    tracker = ZoneTracker(m.zones)
    for q in [Point(t0 - 600, *work, 0.0), *ride_pts[:6]]:
        tracker.update(q)
    p = m.predict(feature_vector(ride_pts[:6], HOME, TZ, tracker.features(ride_pts[5].ts)))
    assert p.confidence > 0.8 and p.heading_home
    assert p.minutes < HORIZON_MIN


def test_gps_jitter_is_not_movement():
    near = offset(HOME.lat, HOME.lon, 0, 2000)
    jump = offset(HOME.lat, HOME.lon, 0, 1940)  # 60 m closer, within the 60 m accuracy
    pts = [Point(0, *near, 0.0, None, 60), Point(40, *jump, 0.0, None, 60)]
    f = feature_vector(pts, HOME, TZ)
    assert f[IDX["approach_pos_ms"]] == 0
    assert heuristic(f, CAP) == (CAP, CAP, CAP)
    # The same jump without a reported speed, but with poor accuracy, is still noise.
    pts = [Point(0, *near, None, None, 60), Point(40, *jump, None, None, 60)]
    assert feature_vector(pts, HOME, TZ)[IDX["approach_pos_ms"]] == 0


def test_home_uses_gps_accuracy():
    p = Point(0, *offset(HOME.lat, HOME.lon, 0, 150), accuracy=80)
    assert HOME.contains(p)
    assert not HOME.contains(Point(0, *offset(HOME.lat, HOME.lon, 0, 150), accuracy=20))


def test_first_point_after_leaving_home_ignores_home_points():
    from custom_components.home_eta.core.features import recent_away

    pts = [Point(0, HOME.lat, HOME.lon), Point(120, *offset(HOME.lat, HOME.lon, 0, 500), 4.0, 0.0, 10)]
    assert recent_away(pts, HOME) == pts[1:]
    s = build_samples([*pts, Point(600, HOME.lat, HOME.lon)], HOME, cap_min=CAP)
    assert isnan(s.X[0][IDX["approach_pos_ms"]])


def test_arrival_after_a_long_gap_gives_no_labels():
    far = offset(HOME.lat, HOME.lon, 0, 3000)
    pts = [Point(0, *far, 0.0), Point(300, *far, 0.0), Point(300 + 3 * 3600, HOME.lat, HOME.lon)]
    assert len(build_samples(pts, HOME, cap_min=CAP)) == 0


def test_sparse_reports_without_speed_or_course():
    """Real phones report every few minutes, often without speed or course."""
    pts = [p for i, p in enumerate(history(days=40)) if i % 10 == 0 or p.speed == 0.0]
    bare = [Point(p.ts, p.lat, p.lon, accuracy=p.accuracy) for p in pts]
    m = EtaModel(CAP, zones())
    r = m.fit(build_samples(bare, HOME, cap_min=CAP, tz=TZ, zones=m.zones))
    assert r.trips >= 30
    assert r.model_mae is not None and r.heuristic_mae is not None
