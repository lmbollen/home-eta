"""Per person: the ETA in minutes, and a status that extends the person's presence with the ETA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity, SensorStateClass
from homeassistant.const import (
    PERCENTAGE,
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
from .const import ACCURACY_TRIPS, signal_trained
from .core.accuracy import Summary, summarise
from .core.model import HORIZON_MIN
from .entity import PersonEntity
from .manager import EtaManager, PersonData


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
            *(TrainingSensor(manager, person, d) for d in TRAINING_SENSORS),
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

    @property
    def native_value(self) -> float | None:
        p = self._manager.current(self._person)
        if p is None or not p.heading_home:
            return None
        return round(p.minutes, 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._manager.current(self._person)
        attrs: dict[str, Any] = {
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

    @property
    def native_value(self) -> float | None:
        v = self._manager.current_travel(self._person)
        return None if v is None else round(v, 1)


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


@dataclass(frozen=True, kw_only=True)
class TrainingDescription:
    key: str
    name: str
    icon: str
    value: Callable[[PersonData], Any]
    attributes: Callable[[PersonData], dict[str, Any]]
    unit: str | None = None
    device_class: SensorDeviceClass | None = None
    state_class: SensorStateClass | None = SensorStateClass.MEASUREMENT


def _pct(v: float | None) -> float | None:
    return None if v is None else round(100 * v, 1)


TRAINING_SENSORS: tuple[TrainingDescription, ...] = (
    TrainingDescription(
        key="training_eta_error",
        name="Model ETA error",
        icon="mdi:chart-bell-curve",
        unit=UnitOfTime.MINUTES,
        device_class=SensorDeviceClass.DURATION,
        value=lambda p: _round(p.report.model_mae, 1),
        attributes=lambda p: {
            "fallback_error_min": _round(p.report.heuristic_mae, 1),
            "uses_model": p.report.uses_model,
        },
    ),
    TrainingDescription(
        key="training_heading_home_error",
        name="Model heading home error",
        icon="mdi:home-alert-outline",
        unit=PERCENTAGE,
        value=lambda p: _pct(p.report.classifier_error_rate),
        attributes=lambda p: {
            "fallback_error_pct": _pct(p.report.heuristic_error_rate),
            "brier_score": _round(p.report.classifier_brier, 3),
            "uses_model": p.report.uses_classifier,
        },
    ),
    TrainingDescription(
        key="training_travel_error",
        name="Model travel time error",
        icon="mdi:map-clock-outline",
        unit=UnitOfTime.MINUTES,
        device_class=SensorDeviceClass.DURATION,
        value=lambda p: _round(p.travel.report.model_mae, 1),
        attributes=lambda p: {
            "fallback_error_min": _round(p.travel.report.baseline_mae, 1),
            "uses_model": p.travel.report.uses_model,
            "speed_home_kmh": p.travel.report.speed_kmh,
            "trips": p.travel.report.trips,
        },
    ),
    TrainingDescription(
        key="trips_learned",
        name="Trips learned",
        icon="mdi:counter",
        value=lambda p: p.report.trips,
        attributes=lambda p: {"samples": p.report.samples, "locations_stored": len(p.points)},
    ),
    TrainingDescription(
        key="last_trained",
        name="Last trained",
        icon="mdi:school-outline",
        device_class=SensorDeviceClass.TIMESTAMP,
        state_class=None,
        value=lambda p: p.trained_at,
        attributes=lambda p: {"note": p.report.reason},
    ),
)


class TrainingSensor(PersonEntity, SensorEntity):
    """How the last training went, on the device page; updated after each training."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, manager: EtaManager, person: PersonData, description: TrainingDescription) -> None:
        self._key = description.key
        super().__init__(manager, person)
        self._description = description
        self._attr_name = description.name
        self._attr_icon = description.icon
        self._attr_native_unit_of_measurement = description.unit
        self._attr_device_class = description.device_class
        self._attr_state_class = description.state_class
        if description.unit == UnitOfTime.MINUTES:
            self._attr_suggested_display_precision = 1

    def _signal(self) -> str:
        return signal_trained(self._manager.entry.entry_id, self._person.person_id)

    @property
    def native_value(self) -> Any:
        return self._description.value(self._person)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        return self._description.attributes(self._person)


def _round(v: float | None, digits: int) -> float | None:
    return None if v is None else round(v, digits)
