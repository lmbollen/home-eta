"""Home ETA: learns from your own location history how long it takes you to get home."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

from .manager import EtaManager

PLATFORMS = [Platform.BINARY_SENSOR, Platform.SENSOR]

type HomeEtaConfigEntry = ConfigEntry[EtaManager]


async def async_setup_entry(hass: HomeAssistant, entry: HomeEtaConfigEntry) -> bool:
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


async def _async_reload(hass: HomeAssistant, entry: HomeEtaConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)
