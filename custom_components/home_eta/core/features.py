"""Feature vector for one moment: where someone is relative to home and how they are moving.

The features are computed from the most recent point plus the points of the WINDOW_S seconds
before it. Missing values are NaN; the gradient-boosted model handles those natively.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, tzinfo
from math import cos, isnan, nan, pi, radians, sin
from statistics import median

from .geo import bearing_deg, haversine_m
from .points import Home, Point

WINDOW_S = 600
"""How far back to look when estimating speed and approach rate."""

MAX_LOOKBACK_S = 1800
"""How far back window() may reach for a second point when the window itself has only one."""

MIN_SPAN_S = 30
"""Shortest time span over which the position-based approach rate is computed."""

MAX_ACCURACY_M = 250
"""Points with a worse reported GPS accuracy are ignored."""

MIN_NOISE_M = 10
"""Smallest GPS error assumed when a point reports no (or a better) accuracy."""

MIN_MOVE_M = 20
"""A position change smaller than this gives no usable direction."""

STILL_MS = 0.5
"""Below this speed the reported course is noise; the point counts as not moving."""

FEATURE_NAMES: tuple[str, ...] = (
    "distance_km",  # straight-line distance to home
    "bearing_sin",  # which side of home, as sin/cos of the bearing from home
    "bearing_cos",
    "speed_ms",  # median reported speed over the window
    "approach_pos_ms",  # how fast the distance to home shrank over the window (from positions)
    "prev_distance_km",  # distance to home at the oldest point of the window; NaN with a single point
    "span_min",  # minutes from the oldest point of the window to now: how reliable the rates above are
    # The velocity, rotated so that "straight home" is always the same direction wherever the person is:
    # relative heading = course - bearing to home.
    "approach_course_ms",  # velocity component towards home (negative: away from home)
    "sideways_ms",  # velocity component across the line to home (sign: to the right of it)
    "heading_cos",  # cos(relative heading): 1 = straight home, -1 = straight away; NaN when still
    "heading_sin",  # sin(relative heading): which side of the line to home the person moves to
    "hour_sin",  # local time of day
    "hour_cos",
    "weekend",
    "weekday",  # 0 = Monday .. 6 = Sunday; trees can split out single days
    "zone",  # category: the Home Assistant zone the person is in (see zones.py)
    "last_zone",  # category: the zone the person left last
    "min_since_left",  # minutes since leaving that zone
)
CATEGORICAL = ("zone", "last_zone")
IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def usable(p: Point) -> bool:
    return p.accuracy is None or p.accuracy <= MAX_ACCURACY_M


def window(points: Sequence[Point]) -> list[Point]:
    """The points within WINDOW_S of the last one, oldest first.

    Phones often report only every few minutes, so when that leaves a single point the window reaches
    back to the previous one, up to MAX_LOOKBACK_S, to still get a direction of travel.
    """
    if not points:
        return []
    end = points[-1].ts
    out = [p for p in points[-64:] if end - p.ts <= WINDOW_S]
    if len(out) == 1 and len(points) > 1 and end - points[-2].ts <= MAX_LOOKBACK_S:
        out.insert(0, points[-2])
    return out


def feature_vector(
    recent: Sequence[Point],
    home: Home,
    tz: tzinfo | None = None,
    zone_features: tuple[float, float, float] = (nan, nan, nan),
) -> list[float]:
    """Features for the moment of the last point in recent (oldest first, at least one point).

    zone_features comes from ZoneTracker.features() at that moment.
    """
    pts = window(recent)
    p = pts[-1]
    dist_m = home.distance_m(p)
    b = radians(bearing_deg(home.lat, home.lon, p.lat, p.lon))

    speeds = [q.speed for q in pts if q.speed is not None and q.speed >= 0]
    speed = median(speeds) if speeds else nan

    first = pts[0]
    span = p.ts - first.ts
    if span < MIN_SPAN_S:
        approach_pos = nan
    elif _within_noise(first, p):
        # A position change that GPS jitter alone can explain. (A reported speed of 0 does not count as
        # standing still here: phones often report 0 while moving, e.g. for network-based fixes.)
        approach_pos = 0.0
    else:
        approach_pos = (home.distance_m(first) - dist_m) / span

    radial, sideways, h_cos, h_sin = [], [], [], []
    for prev, q in zip([None, *pts[:-1]], pts, strict=True):
        course, v = _course_and_speed(prev, q)
        if v is None:
            continue
        if v < STILL_MS:
            radial.append(0.0)
            sideways.append(0.0)
        elif course is not None:
            rel = radians(course - bearing_deg(q.lat, q.lon, home.lat, home.lon))
            radial.append(v * cos(rel))
            sideways.append(v * sin(rel))
            h_cos.append(cos(rel))
            h_sin.append(sin(rel))

    t = datetime.fromtimestamp(p.ts, tz)
    hour = t.hour + t.minute / 60
    return [
        dist_m / 1000,
        sin(b),
        cos(b),
        speed,
        approach_pos,
        home.distance_m(first) / 1000 if len(pts) > 1 else nan,
        span / 60 if len(pts) > 1 else nan,
        _median(radial),
        _median(sideways),
        _median(h_cos),
        _median(h_sin),
        sin(2 * pi * hour / 24),
        cos(2 * pi * hour / 24),
        1.0 if t.weekday() >= 5 else 0.0,
        float(t.weekday()),
        *zone_features,
    ]


def _within_noise(a: Point, b: Point) -> bool:
    """Whether the move from a to b is within twice the reported GPS accuracy."""
    noise = 2 * max(a.accuracy or MIN_NOISE_M, b.accuracy or MIN_NOISE_M, MIN_NOISE_M)
    return haversine_m(a.lat, a.lon, b.lat, b.lon) < noise


def recent_away(points: Sequence[Point], home: Home) -> list[Point]:
    """The usable points since the last one at home, within MAX_LOOKBACK_S of the last point.

    This is the window that feature_vector() gets, both in training (trips.py) and live.
    """
    out: list[Point] = []
    if not points:
        return out
    end = points[-1].ts
    for p in reversed(points):
        if end - p.ts > MAX_LOOKBACK_S:
            break
        if not usable(p):
            continue
        if home.contains(p):
            break
        out.append(p)
    out.reverse()
    return out


def _median(xs: list[float]) -> float:
    return median(xs) if xs else nan


def _course_and_speed(prev: Point | None, q: Point) -> tuple[float | None, float | None]:
    """Course and speed at q: as the phone reported them, else from the move since prev."""
    course = q.course if q.course is not None and q.course >= 0 else None
    speed = q.speed if q.speed is not None and q.speed >= 0 else None
    if prev is not None and (course is None or speed is None):
        dt = q.ts - prev.ts
        moved = haversine_m(prev.lat, prev.lon, q.lat, q.lon)
        if dt >= MIN_SPAN_S:
            if speed is None:
                speed = moved / dt
            if course is None and moved >= MIN_MOVE_M:
                course = bearing_deg(prev.lat, prev.lon, q.lat, q.lon)
    return course, speed


def approach_ms(f: Sequence[float]) -> float:
    """Best available estimate of how fast someone is closing in on home (NaN if unknown)."""
    pos = f[IDX["approach_pos_ms"]]
    return pos if not isnan(pos) else f[IDX["approach_course_ms"]]
