"""Collects location points per person, keeps them, trains the ETA model and predicts."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_LATITUDE, ATTR_LONGITUDE
from homeassistant.core import CALLBACK_TYPE, Event, EventStateChangedData, HomeAssistant, State, callback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_change,
)
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import (
    BACKFILL_DAYS,
    CAP_MIN,
    CONF_PERSONS,
    CONF_ZONE,
    DOMAIN,
    KEEP_DAYS,
    KEEP_SCORES,
    SAVE_DELAY_S,
    STALE_S,
    STORAGE_VERSION,
    THIN_M,
    THIN_S,
    signal_trained,
    signal_update,
)
from .core.accuracy import Reported, TripScore, score_trip
from .core.features import feature_vector, recent_away, usable
from .core.geo import haversine_m
from .core.model import EtaModel, Prediction, TrainReport
from .core.points import Home, Point, Zone
from .core.travel import TravelModel, TravelReport
from .core.trips import build_samples
from .core.zones import MAX_SINCE_LEFT_MIN, ZoneTracker

_LOGGER = logging.getLogger(__name__)


def storage_key(entry_id: str) -> str:
    return f"{DOMAIN}.{entry_id}"


@dataclass
class PersonData:
    person_id: str
    points: list[Point] = field(default_factory=list)
    backfilled: bool = False
    model: EtaModel = field(default_factory=lambda: EtaModel(CAP_MIN))
    travel: TravelModel = field(default_factory=lambda: TravelModel(CAP_MIN))
    prediction: Prediction | None = None
    travel_min: float | None = None  # minutes home if setting off at the last report; 0 at home
    reported: list[Reported] = field(default_factory=list)  # predictions reported since leaving home
    scores: list[TripScore] = field(default_factory=list)  # live accuracy, one per arrival
    predicted_at: float | None = None  # timestamp of the point the prediction was made from
    distance_km: float | None = None
    trained_at: datetime | None = None

    @property
    def report(self) -> TrainReport:
        return self.model.report


def point_from_tracker(state: State) -> Point | None:
    """A point from a device tracker state; None for trackers without a position (e.g. router-based)."""
    a = state.attributes
    if a.get(ATTR_LATITUDE) is None or a.get(ATTR_LONGITUDE) is None:
        return None
    return Point(
        state.last_updated.timestamp(),
        float(a[ATTR_LATITUDE]),
        float(a[ATTR_LONGITUDE]),
        _num(a.get("speed")),
        _num(a.get("course")),
        _num(a.get("gps_accuracy")),
    )


def _num(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _decode(stored: dict[str, Any]) -> tuple[dict[str, list[Point]], set[str], dict[str, list[TripScore]]]:
    """Stored data to points and trip scores per person (runs in the executor)."""
    rows = stored.get("points", {})
    points = {pid: [Point.from_row(r) for r in rs] for pid, rs in rows.items()}
    scores = {pid: [TripScore.from_dict(d) for d in ds] for pid, ds in stored.get("scores", {}).items()}
    return points, set(stored.get("backfilled", [])), scores


def _encode(
    points: dict[str, list[Point]], backfilled: list[str], scores: dict[str, list[TripScore]]
) -> dict[str, Any]:
    """Points and trip scores per person to storable data (runs in the executor)."""
    return {
        "points": {pid: [p.to_row() for p in pts] for pid, pts in points.items()},
        "backfilled": backfilled,
        "scores": {pid: [s.to_dict() for s in ss] for pid, ss in scores.items()},
    }


class EtaManager:
    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.zone_id: str = entry.data[CONF_ZONE]
        persons = entry.options.get(CONF_PERSONS, entry.data[CONF_PERSONS])
        self.people: dict[str, PersonData] = {pid: PersonData(pid) for pid in persons}
        self._store: Store[dict[str, Any]] = Store(hass, STORAGE_VERSION, storage_key(entry.entry_id))
        self._unsubs: list[CALLBACK_TYPE] = []
        self._save_unsub: CALLBACK_TYPE | None = None
        self._expiry: dict[str, CALLBACK_TYPE] = {}
        # Location reports come straight from each person's GPS device trackers. The person entity only
        # tells which trackers those are: it copies just position and accuracy, so a tracker update with
        # the same position (a "still here" report) never changes it.
        self._tracker_owner: dict[str, str] = {}
        self._tracker_unsub: CALLBACK_TYPE | None = None
        # Start-up and nightly training can overlap; without the lock an older, slower run could replace a
        # newer model.
        self._train_lock = asyncio.Lock()

    # --- lifecycle -------------------------------------------------------------------------------

    async def async_start(self) -> None:
        stored = await self._store.async_load() or {}
        points, backfilled, scores = await self.hass.async_add_executor_job(_decode, stored)
        for pid, person in self.people.items():
            person.points = points.get(pid, [])
            person.backfilled = pid in backfilled
            person.scores = scores.get(pid, [])
        self._subscribe_trackers()
        self._unsubs += [
            async_track_state_change_event(self.hass, list(self.people), self._async_on_person_change),
            async_track_time_change(self.hass, self._async_nightly, hour=3, minute=30, second=0),
            # Person and tracker entities are only restored once Home Assistant has started.
            async_at_started(self.hass, self._async_started),
        ]

    async def async_stop(self) -> None:
        for unsub in [*self._unsubs, *self._expiry.values()]:
            unsub()
        self._unsubs.clear()
        self._expiry.clear()
        if self._tracker_unsub is not None:
            self._tracker_unsub()
            self._tracker_unsub = None
        if self._save_unsub is not None:
            self._save_unsub()
            self._save_unsub = None
        await self._async_save()

    async def _async_started(self, _hass: HomeAssistant) -> None:
        self._subscribe_trackers()  # person entities now list their trackers
        self.entry.async_create_background_task(
            self.hass, self._async_initial(), f"{DOMAIN} initial training"
        )

    async def _async_initial(self) -> None:
        for person in self.people.values():
            if not person.backfilled:
                await self._async_backfill(person)
        self._schedule_save()
        await self.async_retrain()

    async def _async_nightly(self, _now: datetime) -> None:
        self._prune()
        await self.async_retrain()

    # --- data ------------------------------------------------------------------------------------

    def home(self) -> Home | None:
        z = self.hass.states.get(self.zone_id)
        if z is None or z.attributes.get(ATTR_LATITUDE) is None:
            return None
        return Home(
            float(z.attributes[ATTR_LATITUDE]),
            float(z.attributes[ATTR_LONGITUDE]),
            float(z.attributes.get("radius", 100)),
        )

    def zones(self) -> list[Zone]:
        """All Home Assistant zones with a location, the home zone first, then by entity id."""
        out = []
        for state in self.hass.states.async_all("zone"):
            a = state.attributes
            if a.get(ATTR_LATITUDE) is None or a.get(ATTR_LONGITUDE) is None:
                continue
            out.append(
                Zone(
                    state.entity_id,
                    float(a[ATTR_LATITUDE]),
                    float(a[ATTR_LONGITUDE]),
                    float(a.get("radius", 100)),
                )
            )
        home = [z for z in out if z.entity_id == self.zone_id]
        return home + sorted((z for z in out if z.entity_id != self.zone_id), key=lambda z: z.entity_id)

    def trackers_of(self, person_id: str) -> list[str]:
        """The person's device trackers that report a position (GPS)."""
        state = self.hass.states.get(person_id)
        if state is None:
            return []
        ids = list(state.attributes.get("device_trackers") or [])
        if not ids and state.attributes.get("source"):
            ids = [state.attributes["source"]]
        out = []
        for tracker_id in ids:
            tracker = self.hass.states.get(tracker_id)
            # Router or Bluetooth trackers only say home/away; skip them once their type is known.
            if tracker is None or tracker.attributes.get("source_type") in (None, "gps"):
                out.append(tracker_id)
        return out

    @callback
    def _subscribe_trackers(self) -> None:
        owner = {t: pid for pid in self.people for t in self.trackers_of(pid)}
        if owner == self._tracker_owner and self._tracker_unsub is not None:
            return
        if self._tracker_unsub is not None:
            self._tracker_unsub()
            self._tracker_unsub = None
        self._tracker_owner = owner
        if owner:
            self._tracker_unsub = async_track_state_change_event(
                self.hass, list(owner), self._async_on_tracker_change
            )

    async def _async_backfill(self, person: PersonData) -> None:
        """Seed the point log from the recorder's history of the person's device tracker.

        Only marked as done when it ran; otherwise it is tried again at the next start.
        """
        trackers = self.trackers_of(person.person_id)
        if not trackers:
            _LOGGER.debug("No device tracker for %s yet; backfill postponed", person.person_id)
            return
        if "recorder" not in self.hass.config.components:
            person.backfilled = True
            return
        from homeassistant.components.recorder import get_instance, history

        start = dt_util.utcnow() - timedelta(days=BACKFILL_DAYS)
        try:
            result = await get_instance(self.hass).async_add_executor_job(
                partial(
                    history.get_significant_states,
                    self.hass,
                    start,
                    None,
                    trackers,
                    significant_changes_only=False,
                    minimal_response=False,
                    no_attributes=False,
                )
            )
        except Exception:
            _LOGGER.exception("Reading the history of %s failed", trackers)
            return
        points = [p for t in trackers for s in result.get(t, []) if (p := point_from_tracker(s)) is not None]
        # Live points may have arrived while the recorder was being read: merge, then thin again.
        merged = sorted([*points, *person.points], key=lambda p: p.ts)
        person.points = []
        for p in merged:
            self._append(person, p)
        person.backfilled = True
        _LOGGER.debug("Backfilled %d points for %s from %s", len(points), person.person_id, trackers)

    def _append(self, person: PersonData, p: Point) -> bool:
        pts = person.points
        if pts:
            last = pts[-1]
            if p.ts <= last.ts:
                return False
            if p.ts - last.ts < THIN_S and haversine_m(last.lat, last.lon, p.lat, p.lon) < THIN_M:
                return False
        pts.append(p)
        return True

    @callback
    def _async_on_person_change(self, _event: Event[EventStateChangedData]) -> None:
        """A person's trackers may have changed (the positions themselves come from the trackers)."""
        self._subscribe_trackers()

    @callback
    def _async_on_tracker_change(self, event: Event[EventStateChangedData]) -> None:
        person = self.people.get(self._tracker_owner.get(event.data["entity_id"], ""))
        new = event.data["new_state"]
        if person is None or new is None:
            return
        p = point_from_tracker(new)
        if p is None or not self._append(person, p):
            return
        self._update_prediction(person)
        self._track_accuracy(person)
        self._schedule_save()
        async_dispatcher_send(self.hass, signal_update(self.entry.entry_id, person.person_id))

    def _prune(self) -> None:
        cutoff = dt_util.utcnow().timestamp() - KEEP_DAYS * 86400
        for person in self.people.values():
            if person.points and person.points[0].ts < cutoff:
                person.points = [p for p in person.points if p.ts >= cutoff]

    @callback
    def _schedule_save(self) -> None:
        if self._save_unsub is None:
            self._save_unsub = async_call_later(self.hass, SAVE_DELAY_S, self._async_delayed_save)

    async def _async_delayed_save(self, _now: datetime) -> None:
        self._save_unsub = None
        await self._async_save()

    async def _async_save(self) -> None:
        # A shallow copy is cheap here; turning up to a year of points into rows happens in the executor.
        snapshot = {pid: list(person.points) for pid, person in self.people.items()}
        backfilled = [pid for pid, person in self.people.items() if person.backfilled]
        scores = {pid: list(person.scores) for pid, person in self.people.items()}
        data = await self.hass.async_add_executor_job(_encode, snapshot, backfilled, scores)
        await self._store.async_save(data)

    # --- model -----------------------------------------------------------------------------------

    async def async_retrain(self) -> None:
        """Train new models. They are used from the next location report on: retraining alone does not
        change a reported ETA (except right after start-up, when there is none yet)."""
        async with self._train_lock:
            await self._async_retrain()

    async def _async_retrain(self) -> None:
        home = self.home()
        if home is None:
            _LOGGER.warning("Zone %s has no location; cannot train", self.zone_id)
            return
        tz = dt_util.get_default_time_zone()
        now = dt_util.utcnow().timestamp()
        zones = self.zones()
        for person in self.people.values():
            model = EtaModel(CAP_MIN, zones)
            travel = TravelModel(CAP_MIN)
            try:
                report, travel_report = await self.hass.async_add_executor_job(
                    _train, model, travel, list(person.points), home, now, tz
                )
            except Exception:
                _LOGGER.exception("Training the ETA model for %s failed", person.person_id)
                continue
            person.model = model
            person.travel = travel
            person.trained_at = dt_util.utcnow()
            _LOGGER.info("Trained ETA for %s: %s; travel time: %s", person.person_id, report, travel_report)
            async_dispatcher_send(self.hass, signal_trained(self.entry.entry_id, person.person_id))
            if person.prediction is None:
                self._update_prediction(person)
                if person.prediction is not None:  # nothing to report without a location yet
                    async_dispatcher_send(self.hass, signal_update(self.entry.entry_id, person.person_id))

    def _update_prediction(self, person: PersonData) -> None:
        self._compute_prediction(person)
        self._schedule_expiry(person)

    def _compute_prediction(self, person: PersonData) -> None:
        home = self.home()
        if home is None or not person.points:
            return
        last = person.points[-1]
        person.distance_km = home.distance_m(last) / 1000
        person.predicted_at = last.ts
        if home.contains(last):
            person.prediction = Prediction(0.0, 0.0, 0.0, "home", 1.0, True)
            person.travel_min = 0.0
            return
        recent = recent_away(person.points[-64:], home)
        if not recent:
            person.prediction = None
            person.travel_min = None
            return
        # Replay the last day through the zones the model was trained with, to find the zone left last.
        zones = ZoneTracker(person.model.zones)
        for p in person.points[-2000:]:
            if last.ts - p.ts <= MAX_SINCE_LEFT_MIN * 60 and usable(p):
                zones.update(p)
        f = feature_vector(recent, home, dt_util.get_default_time_zone(), zones.features(last.ts))
        person.prediction = person.model.predict(f)
        person.travel_min = person.travel.predict(f)

    def current(self, person: PersonData) -> Prediction | None:
        """The prediction from the last location report; None once that report is STALE_S old.

        The ETA is not counted down between reports: without a new report there is no new information.
        """
        p = person.prediction
        if p is None or p.method == "home" or person.predicted_at is None:
            return p
        if dt_util.utcnow().timestamp() - person.predicted_at >= STALE_S:
            return None
        return p

    def _track_accuracy(self, person: PersonData) -> None:
        """Keep what was reported while away; score it when the person arrives home."""
        pred, ts = person.prediction, person.predicted_at
        if pred is None or ts is None:
            return
        if pred.method == "home":
            if person.reported and (score := score_trip(person.reported, ts)) is not None:
                person.scores = [*person.scores, score][-KEEP_SCORES:]
                _LOGGER.debug("Live ETA accuracy for %s: %s", person.person_id, score)
            person.reported = []
            return
        minutes = pred.minutes if pred.heading_home else None
        person.reported.append(Reported(ts, minutes, pred.heading_home, pred.method))
        # Reports older than the cap can no longer be scored usefully.
        person.reported = [r for r in person.reported if ts - r.ts <= CAP_MIN * 60]

    def current_travel(self, person: PersonData) -> float | None:
        """Travel time from the last location report; None once that report is STALE_S old."""
        if person.travel_min is None or person.travel_min == 0.0 or person.predicted_at is None:
            return person.travel_min
        if dt_util.utcnow().timestamp() - person.predicted_at >= STALE_S:
            return None
        return person.travel_min

    @callback
    def _schedule_expiry(self, person: PersonData) -> None:
        """One state update when the current prediction goes stale (no periodic polling)."""
        if (unsub := self._expiry.pop(person.person_id, None)) is not None:
            unsub()
        if person.predicted_at is None or person.prediction is None or person.prediction.method == "home":
            return
        delay = max(0.0, person.predicted_at + STALE_S - dt_util.utcnow().timestamp())

        @callback
        def _expired(_now: datetime) -> None:
            self._expiry.pop(person.person_id, None)
            async_dispatcher_send(self.hass, signal_update(self.entry.entry_id, person.person_id))

        self._expiry[person.person_id] = async_call_later(self.hass, delay, _expired)


def _train(
    model: EtaModel, travel: TravelModel, points: list[Point], home: Home, now: float, tz
) -> tuple[TrainReport, TravelReport]:
    samples = build_samples(points, home, cap_min=CAP_MIN, now=now, tz=tz, zones=model.zones)
    return model.fit(samples), travel.fit(samples)
