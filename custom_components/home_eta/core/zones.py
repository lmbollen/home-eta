"""Which Home Assistant zone someone is in, and which zone they left last.

Zones are model inputs: "left work 3 minutes ago" says much more about going home than the position
alone. Each zone is a category, numbered by its position in the zone list the model was trained with.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import nan

from .points import Point, Zone

MAX_SINCE_LEFT_MIN = 24 * 60
"""Longer ago than this, the zone someone left no longer counts."""


class ZoneTracker:
    """Follows one person's points in time order and remembers their zone transitions."""

    def __init__(self, zones: Sequence[Zone]) -> None:
        self.zones = list(zones)
        self.current: int | None = None
        self.last_left: int | None = None
        self.left_ts: float | None = None

    def zone_index(self, p: Point) -> int | None:
        """The smallest zone that contains p (zones can overlap), or None."""
        best: int | None = None
        for i, z in enumerate(self.zones):
            if z.contains(p) and (best is None or z.radius_m < self.zones[best].radius_m):
                best = i
        return best

    def update(self, p: Point) -> None:
        idx = self.zone_index(p)
        if self.current is not None and idx != self.current:
            self.last_left = self.current
            self.left_ts = p.ts
        self.current = idx

    def features(self, ts: float) -> tuple[float, float, float]:
        """(current zone, zone left last, minutes since leaving it); NaN where unknown."""
        zone = nan if self.current is None else float(self.current)
        if self.last_left is None or self.left_ts is None:
            return zone, nan, nan
        since = (ts - self.left_ts) / 60
        if since > MAX_SINCE_LEFT_MIN:
            return zone, nan, nan
        return zone, float(self.last_left), since
