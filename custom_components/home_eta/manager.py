"""Collects location points per person, keeps them, trains the ETA model and predicts."""

from __future__ import annotations

import asyncio
import dataclasses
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
    async_track_time_interval,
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
    REFRESH_S,
    SAVE_DELAY_S,
    STALE_S,
    STORAGE_VERSION,
    THIN_M,
    THIN_S,
    signal_update,
)
from .core.features import feature_vector, recent_away, usable
from .core.geo import haversine_m
from .core.model import EtaModel, Prediction, TrainReport
from .core.points import Home, Point, Zone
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
    prediction: Prediction | None = None
    predicted_at: float | None = None  # timestamp of the point the prediction was made from
    distance_km: float | None = None
    trained_at: datetime | None = None

    @property
    def report(self) -> TrainReport:
        return self.model.report


def point_from_states(person: State, tracker: State | None) -> Point | None:
    """A point from a person's state, with speed and course from the device tracker behind it."""
    lat = person.attributes.get(ATTR_LATITUDE)
    lon = person.attributes.get(ATTR_LONGITUDE)
    if lat is None or lon is None:
        return None
    attrs: dict[str, Any] = {}
    ts = person.last_updated.timestamp()
    if (
        tracker is not None
        and tracker.attributes.get(ATTR_LATITUDE) == lat
        and tracker.attributes.get(ATTR_LONGITUDE) == lon
    ):
        attrs = dict(tracker.attributes)
        # The person entity is rewritten at start-up with the tracker's (possibly old) position; the
        # tracker knows when that position was actually reported.
        ts = tracker.last_updated.timestamp()
    return Point(
        ts,
        float(lat),
        float(lon),
        _num(attrs.get("speed")),
        _num(attrs.get("course")),
        _num(person.attributes.get("gps_accuracy")),
    )


def point_from_tracker(state: State) -> Point | None:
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


def _decode(stored: dict[str, Any]) -> tuple[dict[str, list[Point]], set[str]]:
    """Stored data to points per person (runs in the executor)."""
    rows = stored.get("points", {})
    return {pid: [Point.from_row(r) for r in rs] for pid, rs in rows.items()}, set(
        stored.get("backfilled", [])
    )


def _encode(points: dict[str, list[Point]], backfilled: list[str]) -> dict[str, Any]:
    """Points per person to storable data (runs in the executor)."""
    return {
        "points": {pid: [p.to_row() for p in pts] for pid, pts in points.items()},
        "backfilled": backfilled,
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
        # Start-up and nightly training can overlap; without the lock an older, slower run could replace a
        # newer model.
        self._train_lock = asyncio.Lock()

    # --- lifecycle -------------------------------------------------------------------------------

    async def async_start(self) -> None:
        stored = await self._store.async_load() or {}
        points, backfilled = await self.hass.async_add_executor_job(_decode, stored)
        for pid, person in self.people.items():
            person.points = points.get(pid, [])
            person.backfilled = pid in backfilled
        self._unsubs += [
            async_track_state_change_event(self.hass, list(self.people), self._async_on_person_change),
            async_track_time_change(self.hass, self._async_nightly, hour=3, minute=30, second=0),
            # Predictions age: the ETA counts down between location reports and expires without them.
            async_track_time_interval(self.hass, self._async_tick, timedelta(seconds=REFRESH_S)),
            # Person and tracker entities are only restored once Home Assistant has started.
            async_at_started(self.hass, self._async_started),
        ]

    async def async_stop(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        if self._save_unsub is not None:
            self._save_unsub()
            self._save_unsub = None
        await self._async_save()

    async def _async_started(self, _hass: HomeAssistant) -> None:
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

    @callback
    def _async_tick(self, _now: datetime) -> None:
        async_dispatcher_send(self.hass, signal_update(self.entry.entry_id))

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

    def _tracker_for(self, person_state: State | None) -> State | None:
        source = person_state.attributes.get("source") if person_state else None
        return self.hass.states.get(source) if source else None

    async def _async_backfill(self, person: PersonData) -> None:
        """Seed the point log from the recorder's history of the person's device tracker.

        Only marked as done when it ran; otherwise it is tried again at the next start.
        """
        tracker = self._tracker_for(self.hass.states.get(person.person_id))
        if tracker is None:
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
                    [tracker.entity_id],
                    significant_changes_only=False,
                    minimal_response=False,
                    no_attributes=False,
                )
            )
        except Exception:
            _LOGGER.exception("Reading the history of %s failed", tracker.entity_id)
            return
        points = [p for s in result.get(tracker.entity_id, []) if (p := point_from_tracker(s)) is not None]
        # Live points may have arrived while the recorder was being read: merge, then thin again.
        merged = sorted([*points, *person.points], key=lambda p: p.ts)
        person.points = []
        for p in merged:
            self._append(person, p)
        person.backfilled = True
        _LOGGER.debug("Backfilled %d points for %s from %s", len(points), person.person_id, tracker.entity_id)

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
    def _async_on_person_change(self, event: Event[EventStateChangedData]) -> None:
        person = self.people.get(event.data["entity_id"])
        new = event.data["new_state"]
        if person is None or new is None:
            return
        p = point_from_states(new, self._tracker_for(new))
        if p is None or not self._append(person, p):
            return
        self._update_prediction(person)
        self._schedule_save()
        async_dispatcher_send(self.hass, signal_update(self.entry.entry_id))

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
        data = await self.hass.async_add_executor_job(_encode, snapshot, backfilled)
        await self._store.async_save(data)

    # --- model -----------------------------------------------------------------------------------

    async def async_retrain(self) -> None:
        async with self._train_lock:
            await self._async_retrain()
        async_dispatcher_send(self.hass, signal_update(self.entry.entry_id))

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
            try:
                report = await self.hass.async_add_executor_job(
                    _train, model, list(person.points), home, now, tz
                )
            except Exception:
                _LOGGER.exception("Training the ETA model for %s failed", person.person_id)
                continue
            person.model = model
            person.trained_at = dt_util.utcnow()
            _LOGGER.info("Trained ETA for %s: %s", person.person_id, report)
            self._update_prediction(person)

    def _update_prediction(self, person: PersonData) -> None:
        home = self.home()
        if home is None or not person.points:
            return
        last = person.points[-1]
        person.distance_km = home.distance_m(last) / 1000
        person.predicted_at = last.ts
        if home.contains(last):
            person.prediction = Prediction(0.0, 0.0, 0.0, "home", 1.0, True)
            return
        recent = recent_away(person.points[-64:], home)
        if not recent:
            person.prediction = None
            return
        # Replay the last day through the zones the model was trained with, to find the zone left last.
        zones = ZoneTracker(person.model.zones)
        for p in person.points[-2000:]:
            if last.ts - p.ts <= MAX_SINCE_LEFT_MIN * 60 and usable(p):
                zones.update(p)
        f = feature_vector(recent, home, dt_util.get_default_time_zone(), zones.features(last.ts))
        person.prediction = person.model.predict(f)

    def current(self, person: PersonData) -> Prediction | None:
        """The prediction as of now: counted down since the last location report, None once stale."""
        p = person.prediction
        if p is None or p.method == "home" or person.predicted_at is None:
            return p
        age_s = dt_util.utcnow().timestamp() - person.predicted_at
        if age_s > STALE_S:
            return None
        age_min = max(0.0, age_s / 60)
        return dataclasses.replace(
            p,
            early=max(0.0, p.early - age_min),
            minutes=max(0.0, p.minutes - age_min),
            late=max(0.0, p.late - age_min),
        )


def _train(model: EtaModel, points: list[Point], home: Home, now: float, tz) -> TrainReport:
    return model.fit(build_samples(points, home, cap_min=CAP_MIN, now=now, tz=tz, zones=model.zones))
