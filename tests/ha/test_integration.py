from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, patch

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
    assert state.attributes["confidence"] is None  # no classifier without enough trips
    assert hass.states.get("binary_sensor.alex_heading_home").state == "on"
    assert hass.states.get("sensor.alex_status").state == f"Heading home ({round(minutes)} min)"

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
    assert hass.states.get("sensor.alex_status").state == "Home"

    # Retraining keeps working with too little data.
    await entry.runtime_data.async_retrain()
    await hass.async_block_till_done()
    assert hass.states.get(sensor).attributes["trips_learned"] == 1
    assert hass.states.get(sensor).attributes["uses_model"] is False

    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_status_follows_person_when_not_heading_home(hass: HomeAssistant, zone, freezer) -> None:
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    hass.states.async_set(
        PERSON, "home", {"friendly_name": "Alex", "latitude": home[0], "longitude": home[1]}
    )
    entry = MockConfigEntry(domain=DOMAIN, data={"zone": "zone.home", "persons": [PERSON]})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get("sensor.alex_status").state == "Home"

    # Standing still 5 km away: away, not heading home.
    lat, lon = offset(*home, 0, 5000)
    for _ in range(2):
        freezer.tick(timedelta(seconds=120))
        hass.states.async_set(
            PERSON, "not_home", {"friendly_name": "Alex", "latitude": lat, "longitude": lon}
        )
        await hass.async_block_till_done()
    assert hass.states.get("sensor.alex_status").state == "Away"

    hass.states.async_set(PERSON, "Work", {"friendly_name": "Alex", "latitude": lat, "longitude": lon})
    await hass.async_block_till_done()
    assert hass.states.get("sensor.alex_status").state == "Work"


async def test_nightly_retrain_is_scheduled(hass: HomeAssistant, zone, freezer) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = MockConfigEntry(domain=DOMAIN, data={"zone": "zone.home", "persons": [PERSON]})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    with patch.object(entry.runtime_data, "async_retrain", new=AsyncMock()) as retrain:
        night = (dt_util.now() + timedelta(days=1)).replace(hour=3, minute=30, second=0, microsecond=0)
        freezer.move_to(night)
        async_fire_time_changed(hass, night)
        await hass.async_block_till_done()
    assert retrain.await_count == 1
