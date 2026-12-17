"""One ETA sensor per tracked person."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity, SensorStateClass
from homeassistant.const import UnitOfTime
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from . import HomeEtaConfigEntry
from .const import CAP_MIN, signal_update
from .manager import EtaManager, PersonData


async def async_setup_entry(
    hass: HomeAssistant, entry: HomeEtaConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    manager = entry.runtime_data
    async_add_entities(EtaSensor(manager, person) for person in manager.people.values())


class EtaSensor(SensorEntity):
    """Minutes until the person is expected home; CAP_MIN when they are not heading home."""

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
            "training_note": r.reason,
            "model_mae_min": None if r.model_mae is None else round(r.model_mae, 1),
            "heuristic_mae_min": None if r.heuristic_mae is None else round(r.heuristic_mae, 1),
            "last_trained": self._person.trained_at,
            "distance_km": None if self._person.distance_km is None else round(self._person.distance_km, 2),
        }
        if p is not None:
            heading = p.heading_home(CAP_MIN)
            attrs |= {
                "method": p.method,
                "heading_home": heading,
                "early_min": round(p.early, 1),
                "late_min": round(p.late, 1),
                "arrival": dt_util.now() + timedelta(minutes=p.minutes) if heading else None,
            }
        return attrs
