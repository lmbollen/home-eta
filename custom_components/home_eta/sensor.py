"""One ETA sensor per tracked person."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity, SensorStateClass
from homeassistant.const import STATE_HOME, STATE_NOT_HOME, STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTime
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.util import dt as dt_util

from . import HomeEtaConfigEntry
from .const import signal_update
from .manager import EtaManager, PersonData


async def async_setup_entry(
    hass: HomeAssistant, entry: HomeEtaConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    manager = entry.runtime_data
    async_add_entities(
        entity
        for person in manager.people.values()
        for entity in (EtaSensor(manager, person), StatusSensor(manager, person))
    )


class EtaSensor(SensorEntity):
    """Minutes until the person is expected home (CAP_MIN at most)."""

    _attr_should_poll = False
    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.MINUTES
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 0
    _attr_icon = "mdi:home-clock"

    def __init__(self, manager: EtaManager, person: PersonData) -> None:
        self._manager = manager
        self._person = person
        self._attr_unique_id = f"{manager.entry.entry_id}_{person.person_id}"
        state = manager.hass.states.get(person.person_id)
        name = state.name if state else person.person_id.split(".", 1)[1]
        self._attr_name = f"{name} ETA"

    async def async_added_to_hass(self) -> None:
        self.async_on_remove(
            async_dispatcher_connect(self.hass, signal_update(self._manager.entry.entry_id), self._refresh)
        )

    @callback
    def _refresh(self) -> None:
        self.async_write_ha_state()

    @property
    def native_value(self) -> float | None:
        p = self._person.prediction
        return None if p is None else round(p.minutes, 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._person.prediction
        r = self._person.report
        attrs: dict[str, Any] = {
            "trips_learned": r.trips,
            "samples": r.samples,
            "uses_model": r.uses_model,
            "uses_classifier": r.uses_classifier,
            "training_note": r.reason,
            "model_mae_min": None if r.model_mae is None else round(r.model_mae, 1),
            "heuristic_mae_min": None if r.heuristic_mae is None else round(r.heuristic_mae, 1),
            "classifier_brier": None if r.classifier_brier is None else round(r.classifier_brier, 3),
            "heuristic_error_rate": None
            if r.heuristic_error_rate is None
            else round(r.heuristic_error_rate, 3),
            "last_trained": self._person.trained_at,
            "distance_km": None if self._person.distance_km is None else round(self._person.distance_km, 2),
        }
        if p is not None:
            attrs |= {
                "method": p.method,
                "heading_home": p.heading_home,
                "confidence": None if p.confidence is None else round(p.confidence, 2),
                "early_min": round(p.early, 1),
                "late_min": round(p.late, 1),
                "arrival": dt_util.now() + timedelta(minutes=p.minutes) if p.heading_home else None,
            }
        return attrs


class StatusSensor(SensorEntity):
    """The person's presence, extended with the ETA: "Home", "Away", a zone name, or "Heading home (12 min)".

    It follows the person entity, and replaces "away" (and other zones) with "Heading home" while the
    model expects the person home within the heading-home horizon.
    """

    _attr_should_poll = False
    _attr_icon = "mdi:home-account"

    def __init__(self, manager: EtaManager, person: PersonData) -> None:
        self._manager = manager
        self._person = person
        self._attr_unique_id = f"{manager.entry.entry_id}_{person.person_id}_status"
        state = manager.hass.states.get(person.person_id)
        name = state.name if state else person.person_id.split(".", 1)[1]
        self._attr_name = f"{name} status"

    async def async_added_to_hass(self) -> None:
        self.async_on_remove(
            async_dispatcher_connect(self.hass, signal_update(self._manager.entry.entry_id), self._refresh)
        )
        self.async_on_remove(
            async_track_state_change_event(self.hass, [self._person.person_id], self._on_person_change)
        )

    @callback
    def _on_person_change(self, _event: Event[EventStateChangedData]) -> None:
        self.async_write_ha_state()

    @callback
    def _refresh(self) -> None:
        self.async_write_ha_state()

    @property
    def native_value(self) -> str | None:
        person = self.hass.states.get(self._person.person_id)
        if person is None or person.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
            return None
        if person.state == STATE_HOME:
            return "Home"
        p = self._person.prediction
        if p is not None and p.heading_home and p.method != "home":
            return f"Heading home ({max(1, round(p.minutes))} min)"
        return "Away" if person.state == STATE_NOT_HOME else person.state

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._person.prediction
        person = self.hass.states.get(self._person.person_id)
        return {
            "presence": None if person is None else person.state,
            "heading_home": None if p is None else p.heading_home,
            "eta_min": None if p is None else round(p.minutes),
            "confidence": None if p is None or p.confidence is None else round(p.confidence, 2),
        }
