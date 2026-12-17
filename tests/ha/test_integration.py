from __future__ import annotations

from datetime import timedelta

import pytest
from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_fire_time_changed

from custom_components.home_eta.const import DOMAIN
from tests.core.sim import offset

PERSON = "person.alex"
TRACKER = "device_tracker.phone"


@pytest.fixture
async def zone(hass: HomeAssistant):
    assert await async_setup_component(hass, "zone", {})
    await hass.async_block_till_done()
    return hass.states.get("zone.home")


async def test_config_flow(hass: HomeAssistant, zone) -> None:
    hass.states.async_set(PERSON, "home", {"friendly_name": "Alex"})
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    assert result["type"] is FlowResultType.FORM
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"zone": "zone.home", "persons": [PERSON]}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {"zone": "zone.home", "persons": [PERSON]}

    again = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    again = await hass.config_entries.flow.async_configure(
        again["flow_id"], {"zone": "zone.home", "persons": [PERSON]}
    )
    assert again["type"] is FlowResultType.ABORT


async def test_sensor_follows_person(hass: HomeAssistant, zone, freezer) -> None:
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    hass.states.async_set(
        PERSON,
        "home",
        {
            "friendly_name": "Alex",
            "latitude": home[0],
            "longitude": home[1],
            "source": TRACKER,
            "gps_accuracy": 10,
        },
    )
    entry = MockConfigEntry(domain=DOMAIN, data={"zone": "zone.home", "persons": [PERSON]})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    sensor = "sensor.alex_eta"
    assert hass.states.get(sensor) is not None

    # Cycle towards home from 3 km east at 5 m/s; one report a minute.
    for dist in (3000, 2700, 2400):
        freezer.tick(timedelta(seconds=60))
        lat, lon = offset(*home, 90, dist)
        hass.states.async_set(
            TRACKER,
            "not_home",
            {"latitude": lat, "longitude": lon, "speed": 5.0, "course": 270.0, "gps_accuracy": 10},
        )
        hass.states.async_set(
            PERSON,
            "not_home",
            {
                "friendly_name": "Alex",
                "latitude": lat,
                "longitude": lon,
                "source": TRACKER,
                "gps_accuracy": 10,
            },
        )
        await hass.async_block_till_done()

    state = hass.states.get(sensor)
    minutes = float(state.state)
    assert 5 < minutes < 15  # 2.4 km at 5 m/s is 8 minutes, plus the heuristic's detour allowance
    assert state.attributes["method"] == "heuristic"
    assert state.attributes["heading_home"] is True
    assert state.attributes["distance_km"] == pytest.approx(2.4, abs=0.05)

    # Arriving home: ETA 0.
    freezer.tick(timedelta(seconds=60))
    hass.states.async_set(
        PERSON,
        "home",
        {
            "friendly_name": "Alex",
            "latitude": home[0],
            "longitude": home[1],
            "source": TRACKER,
            "gps_accuracy": 10,
        },
    )
    await hass.async_block_till_done()
    assert float(hass.states.get(sensor).state) == 0

    # Nightly retraining runs and keeps working with too little data.
    async_fire_time_changed(hass, dt_util.now().replace(hour=3, minute=30, second=0) + timedelta(days=1))
    await hass.async_block_till_done()
    assert hass.states.get(sensor).attributes["trips_learned"] == 1
    assert hass.states.get(sensor).attributes["uses_model"] is False

    assert await hass.config_entries.async_unload(entry.entry_id)
