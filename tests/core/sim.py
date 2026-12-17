"""Synthetic location history: a commuter who cycles to work and back, plus weekend outings."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from math import cos, radians, sin

from custom_components.home_eta.core.geo import bearing_deg
from custom_components.home_eta.core.points import Home, Point, Zone

HOME = Home(52.0, 5.0, 100)
TZ = UTC
M_PER_DEG_LAT = 111_195.0
WORK_BEARING, WORK_DIST = 60, 4000


def offset(lat: float, lon: float, bearing: float, dist_m: float) -> tuple[float, float]:
    dlat = dist_m * cos(radians(bearing)) / M_PER_DEG_LAT
    dlon = dist_m * sin(radians(bearing)) / (M_PER_DEG_LAT * cos(radians(lat)))
    return lat + dlat, lon + dlon


def ride(t: float, frm: tuple[float, float], to: tuple[float, float], speed: float, step_s: float = 30):
    """Points every step_s seconds along a straight line; returns (points, arrival time)."""
    from custom_components.home_eta.core.geo import haversine_m

    dist = haversine_m(*frm, *to)
    course = bearing_deg(*frm, *to)
    n = max(1, int(dist / speed / step_s))
    pts = []
    for i in range(n):
        f = i / n
        lat = frm[0] + (to[0] - frm[0]) * f
        lon = frm[1] + (to[1] - frm[1]) * f
        pts.append(Point(t + i * step_s, lat, lon, speed, course, 10))
    return pts, t + dist / speed


def stay(t: float, at: tuple[float, float], until: float, step_s: float = 1800):
    pts = []
    while t < until:
        pts.append(Point(t, at[0], at[1], 0.0, None, 15))
        t += step_s
    return pts


def history(days: int = 30, seed: int = 1) -> list[Point]:
    rng = random.Random(seed)
    home = (HOME.lat, HOME.lon)
    work = offset(*home, WORK_BEARING, WORK_DIST)
    start = datetime(2026, 11, 2, tzinfo=TZ)  # a Monday
    pts: list[Point] = []
    for d in range(days):
        day = start + timedelta(days=d)
        t0 = day.timestamp()
        if day.weekday() < 5:
            dest, leave, back = work, 8 * 3600, 17 * 3600 + rng.uniform(-1800, 1800)
        else:
            dest = offset(*home, rng.uniform(0, 360), rng.uniform(1500, 8000))
            leave, back = 11 * 3600, 15 * 3600 + rng.uniform(-3600, 3600)
        speed = rng.uniform(4.0, 5.0)
        out, t = ride(t0 + leave, home, dest, speed)
        pts += out
        pts += stay(t, dest, t0 + back)
        ret, t = ride(t0 + back, dest, home, speed)
        pts += ret
        pts.append(Point(t, *home, 0.0, None, 10))
    return pts


def zones() -> list[Zone]:
    work = offset(HOME.lat, HOME.lon, WORK_BEARING, WORK_DIST)
    return [Zone("zone.home", HOME.lat, HOME.lon, HOME.radius_m), Zone("zone.work", *work, 150)]
