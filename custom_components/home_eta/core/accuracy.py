"""Live accuracy: how good the ETAs were that the sensors actually reported, measured at each arrival.

Cross-validation at training time estimates the error; this measures it. Every reported prediction while
away is kept until the person arrives home. At the arrival, the predictions made in the HORIZON_MIN before
it are scored:

- ETA error: |reported arrival time - actual arrival time| for each report that gave an ETA.
- Hit rate: the part of those reports that said "heading home" (the arrival was within the horizon, so
  every one of them should have).
- False alarms: reports that said "heading home" while the arrival was still more than the horizon away.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .model import HORIZON_MIN


@dataclass(frozen=True, slots=True)
class Reported:
    """One prediction as the sensors reported it."""

    ts: float
    minutes: float | None  # the ETA; None when not heading home
    heading_home: bool
    method: str


@dataclass(frozen=True, slots=True)
class TripScore:
    arrival_ts: float
    reports: int  # reports in the horizon before the arrival
    eta_error_min: float | None  # mean over the reports in the horizon that gave an ETA
    hit_rate: float | None  # part of the reports in the horizon that said "heading home"
    false_alarms: int  # "heading home" reports more than the horizon before the arrival
    model_share: float  # part of the scored reports that came from the model (not the fallback)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TripScore:
        return cls(**{k: d.get(k) for k in cls.__slots__})


def score_trip(reports: Sequence[Reported], arrival_ts: float) -> TripScore | None:
    """Score the reports of one trip at its arrival; None if there was nothing to score."""
    horizon_s = HORIZON_MIN * 60
    inside = [r for r in reports if 0 <= arrival_ts - r.ts <= horizon_s]
    false_alarms = sum(1 for r in reports if r.heading_home and arrival_ts - r.ts > horizon_s)
    if not inside and not false_alarms:
        return None
    errors = [abs(r.ts + r.minutes * 60 - arrival_ts) / 60 for r in inside if r.minutes is not None]
    return TripScore(
        arrival_ts=arrival_ts,
        reports=len(inside),
        eta_error_min=sum(errors) / len(errors) if errors else None,
        hit_rate=sum(r.heading_home for r in inside) / len(inside) if inside else None,
        false_alarms=false_alarms,
        model_share=sum(r.method == "model" for r in inside) / len(inside) if inside else 0.0,
    )


@dataclass(frozen=True, slots=True)
class Summary:
    trips: int
    eta_error_min: float | None
    hit_rate: float | None
    false_alarms: int
    last_trip_error_min: float | None


def summarise(scores: Sequence[TripScore], last: int) -> Summary:
    """Averages over the last `last` scored trips."""
    recent = list(scores)[-last:]
    errors = [s.eta_error_min for s in recent if s.eta_error_min is not None]
    hits = [s.hit_rate for s in recent if s.hit_rate is not None]
    return Summary(
        trips=len(recent),
        eta_error_min=sum(errors) / len(errors) if errors else None,
        hit_rate=sum(hits) / len(hits) if hits else None,
        false_alarms=sum(s.false_alarms for s in recent),
        last_trip_error_min=recent[-1].eta_error_min if recent else None,
    )
