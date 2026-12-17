"""Home ETA: learns from your own location history how long it takes you to get home."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store

from .const import CONF_PERSONS, DOMAIN, STORAGE_VERSION
from .entity import device_id
from .manager import EtaManager, storage_key

PLATFORMS = [Platform.BINARY_SENSOR, Platform.SENSOR]

type HomeEtaConfigEntry = ConfigEntry[EtaManager]


async def async_setup_entry(hass: HomeAssistant, entry: HomeEtaConfigEntry) -> bool:
    _remove_people_no_longer_tracked(hass, entry)
    manager = EtaManager(hass, entry)
    entry.runtime_data = manager
    await manager.async_start()
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: HomeEtaConfigEntry) -> bool:
    ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if ok:
        await entry.runtime_data.async_stop()
    return ok


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Delete the stored location history together with the entry."""
    await Store(hass, STORAGE_VERSION, storage_key(entry.entry_id)).async_remove()


async def _async_reload(hass: HomeAssistant, entry: HomeEtaConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)


def _remove_people_no_longer_tracked(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Remove the devices (and so the entities) of people taken out in the options."""
    persons = entry.options.get(CONF_PERSONS, entry.data[CONF_PERSONS])
    wanted = {(DOMAIN, device_id(entry.entry_id, pid)) for pid in persons}
    devices = dr.async_get(hass)
    entities = er.async_get(hass)
    for device in dr.async_entries_for_config_entry(devices, entry.entry_id):
        if not device.identifiers & wanted:
            for entity in er.async_entries_for_device(entities, device.id, include_disabled_entities=True):
                entities.async_remove(entity.entity_id)
            devices.async_update_device(device.id, remove_config_entry_id=entry.entry_id)
