"""Location points and the home zone."""

from __future__ import annotations

from dataclasses import dataclass

from .geo import haversine_m


@dataclass(frozen=True, slots=True)
class Point:
    """One location report from a phone.

    ts is a Unix timestamp in seconds, speed is in m/s and course in degrees (as the Home Assistant
    companion app reports them); either may be missing.
    """

    ts: float
    lat: float
    lon: float
    speed: float | None = None
    course: float | None = None
    accuracy: float | None = None

    def to_row(self) -> list[float | None]:
        """Compact form for storage."""
        return [
            round(self.ts, 1),
            round(self.lat, 6),
            round(self.lon, 6),
            None if self.speed is None else round(self.speed, 2),
            None if self.course is None else round(self.course, 1),
            None if self.accuracy is None else round(self.accuracy),
        ]

    @classmethod
    def from_row(cls, row: list[float | None]) -> Point:
        ts, lat, lon, speed, course, accuracy = row
        return cls(float(ts), float(lat), float(lon), speed, course, accuracy)


@dataclass(frozen=True, slots=True)
class Home:
    """The zone people come home to."""

    lat: float
    lon: float
    radius_m: float

    def distance_m(self, p: Point) -> float:
        return haversine_m(self.lat, self.lon, p.lat, p.lon)

    def contains(self, p: Point) -> bool:
        """In the zone, allowing for the reported GPS accuracy (as Home Assistant's zones do)."""
        return self.distance_m(p) - (p.accuracy or 0.0) <= self.radius_m


@dataclass(frozen=True, slots=True)
class Zone:
    """A Home Assistant zone (home, work, school, ...)."""

    entity_id: str
    lat: float
    lon: float
    radius_m: float

    def contains(self, p: Point) -> bool:
        """In the zone, allowing for the reported GPS accuracy (as Home Assistant's zones do)."""
        return haversine_m(self.lat, self.lon, p.lat, p.lon) - (p.accuracy or 0.0) <= self.radius_m
