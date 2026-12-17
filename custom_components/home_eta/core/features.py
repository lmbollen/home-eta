"""Feature vector for one moment: where someone is relative to home and how they are moving.

The features are computed from the most recent point plus the points of the WINDOW_S seconds
before it. Missing values are NaN; the gradient-boosted model handles those natively.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, tzinfo
from math import cos, isnan, nan, pi, radians, sin
from statistics import median

from .geo import bearing_deg
from .points import Home, Point

WINDOW_S = 600
"""How far back to look when estimating speed and approach rate."""

MAX_LOOKBACK_S = 1800
"""How far back window() may reach for a second point when the window itself has only one."""

MIN_SPAN_S = 30
"""Shortest time span over which the position-based approach rate is computed."""

MAX_ACCURACY_M = 250
"""Points with a worse reported GPS accuracy are ignored."""

STILL_MS = 0.5
"""Below this speed the reported course is noise; the point counts as not moving."""

FEATURE_NAMES: tuple[str, ...] = (
    "distance_km",  # straight-line distance to home
    "bearing_sin",  # which side of home, as sin/cos of the bearing from home
    "bearing_cos",
    "speed_ms",  # median reported speed over the window
    "approach_pos_ms",  # how fast the distance to home shrank over the window (from positions)
    "approach_course_ms",  # median of speed * cos(course - direction to home) over the window
    "hour_sin",  # local time of day
    "hour_cos",
    "weekend",
    "weekday",  # 0 = Monday .. 6 = Sunday; trees can split out single days
)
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


def feature_vector(recent: Sequence[Point], home: Home, tz: tzinfo | None = None) -> list[float]:
    """Features for the moment of the last point in recent (oldest first, at least one point)."""
    pts = window(recent)
    p = pts[-1]
    dist_m = home.distance_m(p)
    b = radians(bearing_deg(home.lat, home.lon, p.lat, p.lon))

    speeds = [q.speed for q in pts if q.speed is not None and q.speed >= 0]
    speed = median(speeds) if speeds else nan

    first = pts[0]
    span = p.ts - first.ts
    approach_pos = (home.distance_m(first) - dist_m) / span if span >= MIN_SPAN_S else nan

    closing = []
    for q in pts:
        if q.speed is None or q.speed < 0:
            continue
        if q.speed < STILL_MS:
            closing.append(0.0)
        elif q.course is not None and q.course >= 0:
            to_home = bearing_deg(q.lat, q.lon, home.lat, home.lon)
            closing.append(q.speed * cos(radians(q.course - to_home)))
    approach_course = median(closing) if closing else nan

    t = datetime.fromtimestamp(p.ts, tz)
    hour = t.hour + t.minute / 60
    return [
        dist_m / 1000,
        sin(b),
        cos(b),
        speed,
        approach_pos,
        approach_course,
        sin(2 * pi * hour / 24),
        cos(2 * pi * hour / 24),
        1.0 if t.weekday() >= 5 else 0.0,
        float(t.weekday()),
    ]


def approach_ms(f: Sequence[float]) -> float:
    """Best available estimate of how fast someone is closing in on home (NaN if unknown)."""
    pos = f[IDX["approach_pos_ms"]]
    return pos if not isnan(pos) else f[IDX["approach_course_ms"]]
