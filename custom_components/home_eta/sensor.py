"""Per person: the ETA in minutes, and a status that extends the person's presence with the ETA."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity, SensorStateClass
from homeassistant.const import (
    STATE_HOME,
    STATE_NOT_HOME,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    EntityCategory,
    UnitOfTime,
)
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.util import dt as dt_util

from . import HomeEtaConfigEntry
from .const import ACCURACY_TRIPS
from .core.accuracy import Summary, summarise
from .core.model import HORIZON_MIN
from .entity import PersonEntity


async def async_setup_entry(
    hass: HomeAssistant, entry: HomeEtaConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    manager = entry.runtime_data
    async_add_entities(
        entity
        for person in manager.people.values()
        for entity in (
            EtaSensor(manager, person),
            StatusSensor(manager, person),
            TravelTimeSensor(manager, person),
            AccuracySensor(manager, person),
        )
    )


class EtaSensor(PersonEntity, SensorEntity):
    """Minutes until the person is expected home: 0 when home, unknown when not heading home."""

    _key = ""  # keeps the unique_id of the first release
    _attr_name = "ETA"
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.MINUTES
    _attr_suggested_display_precision = 0
    _attr_icon = "mdi:home-clock"
    # Training statistics change once a day; keep them out of every recorded state.
    _unrecorded_attributes = frozenset(
        {
            "trips_learned",
            "samples",
            "uses_model",
            "uses_classifier",
            "training_note",
            "model_mae_min",
            "heuristic_mae_min",
            "classifier_error_rate",
            "classifier_brier",
            "heuristic_error_rate",
            "last_trained",
        }
    )

    @property
    def native_value(self) -> float | None:
        p = self._manager.current(self._person)
        if p is None or not p.heading_home:
            return None
        return round(p.minutes, 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._manager.current(self._person)
        r = self._person.report
        attrs: dict[str, Any] = {
            "trips_learned": r.trips,
            "samples": r.samples,
            "uses_model": r.uses_model,
            "uses_classifier": r.uses_classifier,
            "training_note": r.reason,
            "model_mae_min": _round(r.model_mae, 1),
            "heuristic_mae_min": _round(r.heuristic_mae, 1),
            "classifier_error_rate": _round(r.classifier_error_rate, 3),
            "classifier_brier": _round(r.classifier_brier, 3),
            "heuristic_error_rate": _round(r.heuristic_error_rate, 3),
            "last_trained": self._person.trained_at,
            "distance_km": _round(self._person.distance_km, 1),
            "method": None if p is None else p.method,
            "heading_home": None if p is None else p.heading_home,
            "confidence": None if p is None else _round(p.confidence, 2),
            "early_min": round(p.early) if p is not None and p.heading_home else None,
            "late_min": round(p.late) if p is not None and p.heading_home else None,
        }
        if p is not None and p.heading_home:
            # From the time of the location report the estimate is based on, so it only changes with a
            # new report.
            made_at = self._person.predicted_at
            base = dt_util.utc_from_timestamp(made_at) if made_at is not None else dt_util.utcnow()
            attrs["arrival"] = dt_util.as_local(base + timedelta(minutes=p.minutes)).replace(
                second=0, microsecond=0
            )
        return attrs


class StatusSensor(PersonEntity, SensorEntity):
    """The person's presence, extended with the ETA: "Home", "Away", a zone name, or "Heading home (12 min)".

    It follows the person entity and replaces "away" (and other zones) with "Heading home" while the model
    expects the person home within the heading-home horizon.
    """

    _key = "status"
    _attr_name = "Status"
    _attr_icon = "mdi:home-account"

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(
            async_track_state_change_event(self.hass, [self._person.person_id], self._on_person_change)
        )

    @callback
    def _on_person_change(self, _event: Event[EventStateChangedData]) -> None:
        self.async_write_ha_state()

    @property
    def native_value(self) -> str | None:
        person = self.hass.states.get(self._person.person_id)
        if person is None or person.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
            return None
        if person.state == STATE_HOME:
            return "Home"
        p = self._manager.current(self._person)
        if p is not None and p.heading_home and p.method != "home":
            return f"Heading home ({max(1, round(p.minutes))} min)"
        return "Away" if person.state == STATE_NOT_HOME else person.state

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._manager.current(self._person)
        person = self.hass.states.get(self._person.person_id)
        return {
            "presence": None if person is None else person.state,
            "heading_home": None if p is None else p.heading_home,
            "eta_min": None if p is None or not p.heading_home else round(p.minutes),
            "confidence": None if p is None else _round(p.confidence, 2),
        }


class TravelTimeSensor(PersonEntity, SensorEntity):
    """Minutes the trip home would take if the person set off now (0 when home)."""

    _key = "travel_time"
    _attr_name = "Travel time home"
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.MINUTES
    _attr_suggested_display_precision = 0
    _attr_icon = "mdi:map-clock"
    _unrecorded_attributes = frozenset(
        {"trips_learned", "samples", "uses_model", "model_mae_min", "baseline_mae_min"}
    )

    @property
    def native_value(self) -> float | None:
        v = self._manager.current_travel(self._person)
        return None if v is None else round(v, 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        r = self._person.travel.report
        return {
            "speed_kmh": r.speed_kmh,
            "trips_learned": r.trips,
            "samples": r.samples,
            "uses_model": r.uses_model,
            "model_mae_min": _round(r.model_mae, 1),
            "baseline_mae_min": _round(r.baseline_mae, 1),
        }


class AccuracySensor(PersonEntity, SensorEntity):
    """Live accuracy: mean error of the reported ETAs in the hour before each arrival, last trips.

    Changes only at an arrival home, so its history shows whether the model gets better over time.
    """

    _key = "eta_accuracy"
    _attr_name = "ETA error"
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.MINUTES
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1
    _attr_icon = "mdi:target"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def _summary(self) -> Summary:
        return summarise(self._person.scores, ACCURACY_TRIPS)

    @property
    def native_value(self) -> float | None:
        return _round(self._summary().eta_error_min, 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        s = self._summary()
        return {
            "trips_scored": s.trips,
            "last_trip_error_min": _round(s.last_trip_error_min, 1),
            "heading_home_hit_rate": _round(s.hit_rate, 2),
            "false_alarms": s.false_alarms,
            "horizon_min": HORIZON_MIN,
        }


def _round(v: float | None, digits: int) -> float | None:
    return None if v is None else round(v, digits)
