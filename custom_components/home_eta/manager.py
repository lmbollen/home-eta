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
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, State, callback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_state_change_event, async_track_time_change
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import (
    BACKFILL_DAYS,
    CAP_MIN,
    CONF_PERSONS,
    CONF_ZONE,
    DOMAIN,
    KEEP_DAYS,
    SAVE_DELAY_S,
    STORAGE_VERSION,
    THIN_M,
    THIN_S,
    signal_update,
)
from .core.features import MAX_LOOKBACK_S, feature_vector, usable
from .core.geo import haversine_m
from .core.model import EtaModel, Prediction, TrainReport
from .core.points import Home, Point, Zone
from .core.trips import build_samples
from .core.zones import MAX_SINCE_LEFT_MIN, ZoneTracker

_LOGGER = logging.getLogger(__name__)


@dataclass
class PersonData:
    person_id: str
    points: list[Point] = field(default_factory=list)
    model: EtaModel = field(default_factory=lambda: EtaModel(CAP_MIN))
    prediction: Prediction | None = None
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
    attrs = tracker.attributes if tracker is not None else {}
    return Point(
        person.last_updated.timestamp(),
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


class EtaManager:
    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.zone_id: str = entry.data[CONF_ZONE]
        persons = entry.options.get(CONF_PERSONS, entry.data[CONF_PERSONS])
        self.people: dict[str, PersonData] = {pid: PersonData(pid) for pid in persons}
        self._store: Store[dict[str, list]] = Store(hass, STORAGE_VERSION, f"{DOMAIN}.{entry.entry_id}")
        self._unsubs: list = []
        # Start-up and nightly training can overlap; without the lock an older, slower run could replace a
        # newer model.
        self._train_lock = asyncio.Lock()

    # --- lifecycle -------------------------------------------------------------------------------

    async def async_start(self) -> None:
        stored = await self._store.async_load() or {}
        for pid, person in self.people.items():
            person.points = [Point.from_row(r) for r in stored.get(pid, [])]
        self._unsubs.append(
            async_track_state_change_event(self.hass, list(self.people), self._async_on_person_change)
        )
        self._unsubs.append(
            async_track_time_change(self.hass, self._async_nightly, hour=3, minute=30, second=0)
        )
        self.entry.async_create_background_task(
            self.hass, self._async_initial(), f"{DOMAIN} initial training"
        )

    async def async_stop(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs.clear()
        await self._store.async_save(self._data_to_save())

    async def _async_initial(self) -> None:
        for person in self.people.values():
            if not person.points:
                await self._async_backfill(person)
        self._schedule_save()
        await self.async_retrain()
        for person in self.people.values():
            self._update_prediction(person)
        async_dispatcher_send(self.hass, signal_update(self.entry.entry_id))

    async def _async_nightly(self, _now: datetime) -> None:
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

    def _tracker_for(self, person_state: State | None) -> State | None:
        source = person_state.attributes.get("source") if person_state else None
        return self.hass.states.get(source) if source else None

    async def _async_backfill(self, person: PersonData) -> None:
        """Seed the point log from the recorder's history of the person's device tracker."""
        tracker = self._tracker_for(self.hass.states.get(person.person_id))
        if tracker is None or "recorder" not in self.hass.config.components:
            return
        from homeassistant.components.recorder import get_instance, history

        start = dt_util.utcnow() - timedelta(days=BACKFILL_DAYS)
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
        points = [p for s in result.get(tracker.entity_id, []) if (p := point_from_tracker(s)) is not None]
        # Live points may have arrived while the recorder was being read: merge, then thin again.
        merged = sorted([*points, *person.points], key=lambda p: p.ts)
        person.points = []
        for p in merged:
            self._append(person, p)
        _LOGGER.debug(
            "Backfilled %d points for %s from %s", len(person.points), person.person_id, tracker.entity_id
        )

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

    def _schedule_save(self) -> None:
        self._store.async_delay_save(self._data_to_save, SAVE_DELAY_S)

    @callback
    def _data_to_save(self) -> dict[str, list]:
        cutoff = dt_util.utcnow().timestamp() - KEEP_DAYS * 86400
        for person in self.people.values():
            if person.points and person.points[0].ts < cutoff:
                person.points = [p for p in person.points if p.ts >= cutoff]
        return {pid: [p.to_row() for p in person.points] for pid, person in self.people.items()}

    # --- model -----------------------------------------------------------------------------------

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

    async def async_retrain(self) -> None:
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
            points = list(person.points)
            model = EtaModel(CAP_MIN, zones)
            report = await self.hass.async_add_executor_job(_train, model, points, home, now, tz)
            person.model = model
            person.trained_at = dt_util.utcnow()
            _LOGGER.info("Trained ETA for %s: %s", person.person_id, report)
            self._update_prediction(person)
        async_dispatcher_send(self.hass, signal_update(self.entry.entry_id))

    def _update_prediction(self, person: PersonData) -> None:
        home = self.home()
        if home is None or not person.points:
            return
        last = person.points[-1]
        person.distance_km = home.distance_m(last) / 1000
        if home.contains(last):
            person.prediction = Prediction(0.0, 0.0, 0.0, "home", 1.0, True)
            return
        recent = [p for p in person.points[-64:] if last.ts - p.ts <= MAX_LOOKBACK_S and usable(p)]
        if not recent:
            return
        # Replay the last day through the zones the model was trained with, to find the zone left last.
        zones = ZoneTracker(person.model.zones)
        for p in person.points[-2000:]:
            if last.ts - p.ts <= MAX_SINCE_LEFT_MIN * 60 and usable(p):
                zones.update(p)
        f = feature_vector(recent, home, dt_util.get_default_time_zone(), zones.features(last.ts))
        person.prediction = person.model.predict(f)


def _train(model: EtaModel, points: list[Point], home: Home, now: float, tz) -> TrainReport:
    return model.fit(build_samples(points, home, cap_min=CAP_MIN, now=now, tz=tz, zones=model.zones))
