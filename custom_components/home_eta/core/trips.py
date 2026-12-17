"""Turn a point history into training samples labelled with the minutes until the next arrival home.

Every point recorded while away becomes one sample. Its label is the time until the person next
entered the home zone, capped at cap_min: "not home within cap_min" is one class of answer, so
that time spent at work or on an outing teaches the model what "not on the way home" looks like.
Points whose outcome is not known yet (less than cap_min ago and no arrival since) are left out.
Samples are grouped by trip (one stretch of time away) so that evaluation can hold out whole trips.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import tzinfo

from .features import feature_vector, recent_away, usable
from .points import Home, Point, Zone
from .zones import ZoneTracker

MAX_GAP_S = 30 * 60
"""A first report at home after a silence longer than this does not give a usable arrival time."""


@dataclass(slots=True)
class Samples:
    X: list[list[float]] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    groups: list[int] = field(default_factory=list)

    def add(self, x: list[float], label: float, group: int) -> None:
        self.X.append(x)
        self.y.append(label)
        self.groups.append(group)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_trips(self) -> int:
        return len(set(self.groups))


def build_samples(
    points: Iterable[Point],
    home: Home,
    *,
    cap_min: float,
    now: float | None = None,
    tz: tzinfo | None = None,
    zones: Sequence[Zone] = (),
) -> Samples:
    """Labelled samples from points sorted by time. now defaults to the last point's time.

    zones are the zone inputs, in the order the model numbers them.
    """
    cap_s = cap_min * 60
    out = Samples()
    pending: list[tuple[float, list[float]]] = []
    recent: list[Point] = []
    trip = 0
    away = False
    last_ts: float | None = None
    tracker = ZoneTracker(zones)

    for p in points:
        if not usable(p):
            continue
        gap = None if last_ts is None else p.ts - last_ts
        last_ts = p.ts
        tracker.update(p)
        if home.contains(p):
            # After a long silence the arrival happened somewhere in the gap: the labels would be too
            # long, so those samples are dropped.
            if gap is None or gap <= MAX_GAP_S:
                for ts, x in pending:
                    out.add(x, min((p.ts - ts) / 60, cap_min), trip)
            pending.clear()
            recent.clear()
            away = False
            continue
        if not away:
            trip += 1
            away = True
        recent.append(p)
        del recent[:-64]
        while pending and p.ts - pending[0][0] >= cap_s:
            _, x = pending.pop(0)
            out.add(x, cap_min, trip)
        # The same window as live prediction (manager.py) uses.
        pending.append((p.ts, feature_vector(recent_away(recent, home), home, tz, tracker.features(p.ts))))

    end = now if now is not None else last_ts
    if end is not None:
        for ts, x in pending:
            if end - ts >= cap_s:
                out.add(x, cap_min, trip)
    return out
