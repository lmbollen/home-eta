"""Shared base for the per-person entities: one device per person, updated by the manager."""

from __future__ import annotations

from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity import Entity

from .const import DOMAIN, signal_update
from .manager import EtaManager, PersonData


def device_id(entry_id: str, person_id: str) -> str:
    return f"{entry_id}_{person_id}"


class PersonEntity(Entity):
    _attr_should_poll = False
    _attr_has_entity_name = True
    _key = ""

    def __init__(self, manager: EtaManager, person: PersonData) -> None:
        self._manager = manager
        self._person = person
        dev = device_id(manager.entry.entry_id, person.person_id)
        self._attr_unique_id = f"{dev}_{self._key}" if self._key else dev
        state = manager.hass.states.get(person.person_id)
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, dev)},
            name=state.name if state else person.person_id.split(".", 1)[1].replace("_", " ").title(),
            entry_type=DeviceEntryType.SERVICE,
            manufacturer="Home ETA",
        )

    def _signal(self) -> str:
        """The dispatcher signal this entity updates on: by default a new location report of its person."""
        return signal_update(self._manager.entry.entry_id, self._person.person_id)

    async def async_added_to_hass(self) -> None:
        self.async_on_remove(async_dispatcher_connect(self.hass, self._signal(), self.async_write_ha_state))
