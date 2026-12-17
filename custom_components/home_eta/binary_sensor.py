"""One "heading home" binary sensor per tracked person."""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import HomeEtaConfigEntry
from .const import signal_update
from .core.model import HEADING_THRESHOLD, HORIZON_MIN
from .manager import EtaManager, PersonData


async def async_setup_entry(
    hass: HomeAssistant, entry: HomeEtaConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    manager = entry.runtime_data
    async_add_entities(HeadingHomeSensor(manager, person) for person in manager.people.values())


class HeadingHomeSensor(BinarySensorEntity):
    """On when the person is expected home within HORIZON_MIN minutes (or is home)."""

    _attr_should_poll = False
    _attr_icon = "mdi:home-import-outline"

    def __init__(self, manager: EtaManager, person: PersonData) -> None:
        self._manager = manager
        self._person = person
        self._attr_unique_id = f"{manager.entry.entry_id}_{person.person_id}_heading_home"
        state = manager.hass.states.get(person.person_id)
        name = state.name if state else person.person_id.split(".", 1)[1]
        self._attr_name = f"{name} heading home"

    async def async_added_to_hass(self) -> None:
        self.async_on_remove(
            async_dispatcher_connect(self.hass, signal_update(self._manager.entry.entry_id), self._refresh)
        )

    @callback
    def _refresh(self) -> None:
        self.async_write_ha_state()

    @property
    def is_on(self) -> bool | None:
        p = self._person.prediction
        return None if p is None else p.heading_home

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._person.prediction
        return {
            "confidence": None if p is None or p.confidence is None else round(p.confidence, 2),
            "method": None if p is None else p.method,
            "eta_min": None if p is None else round(p.minutes, 1),
            "horizon_min": HORIZON_MIN,
            "threshold": HEADING_THRESHOLD,
        }
