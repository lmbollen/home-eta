"""One "heading home" binary sensor per tracked person."""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import HomeEtaConfigEntry
from .core.model import HEADING_THRESHOLD, HORIZON_MIN
from .entity import PersonEntity


async def async_setup_entry(
    hass: HomeAssistant, entry: HomeEtaConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    manager = entry.runtime_data
    async_add_entities(HeadingHomeSensor(manager, person) for person in manager.people.values())


class HeadingHomeSensor(PersonEntity, BinarySensorEntity):
    """On when the person is expected home within HORIZON_MIN minutes (or is home); unknown when stale."""

    _key = "heading_home"
    _attr_name = "Heading home"
    _attr_icon = "mdi:home-import-outline"
    _unrecorded_attributes = frozenset({"horizon_min", "threshold"})

    @property
    def is_on(self) -> bool | None:
        p = self._manager.current(self._person)
        return None if p is None else p.heading_home

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        p = self._manager.current(self._person)
        return {
            "confidence": None if p is None or p.confidence is None else round(p.confidence, 2),
            "method": None if p is None else p.method,
            "eta_min": None if p is None or not p.heading_home else round(p.minutes),
            "horizon_min": HORIZON_MIN,
            "threshold": HEADING_THRESHOLD,
        }
