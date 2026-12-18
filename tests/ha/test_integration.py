from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.json import json_bytes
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
    # 2.4 km, untrained: route 1.3 x 2.4 km at the default 4.5 m/s
    assert float(hass.states.get("sensor.alex_travel_time_home").state) == pytest.approx(11.6, abs=0.2)

    # Arriving home: ETA 0.
    freezer.tick(timedelta(seconds=60))
    _report(hass, *home, state="home")
    await hass.async_block_till_done()
    assert float(hass.states.get(sensor).state) == 0
    assert hass.states.get("sensor.alex_status").state == "Home"
    assert hass.states.get("binary_sensor.alex_heading_home").state == "on"
    assert float(hass.states.get("sensor.alex_travel_time_home").state) == 0

    # Retraining keeps working with too little data, and does not rewrite the reported ETA: the new model
    # is used from the next location report on.
    before = hass.states.get(sensor)
    await entry.runtime_data.async_retrain()
    await hass.async_block_till_done()
    assert hass.states.get(sensor).last_updated == before.last_updated
    # The diagnostic sensors on the device page do update right after training.
    assert hass.states.get("sensor.alex_trips_learned").state == "1"
    assert hass.states.get("sensor.alex_model_eta_error").attributes["uses_model"] is False
    assert hass.states.get("sensor.alex_last_trained").state not in ("unknown", "unavailable")
    # Every state must serialise, or the whole REST API and the frontend's event stream break.
    for state in hass.states.async_all():
        json_bytes(state.as_dict())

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


def _report(hass: HomeAssistant, lat: float, lon: float, state: str = "not_home", speed: float = 5.0) -> None:
    hass.states.async_set(
        TRACKER,
        state,
        {"latitude": lat, "longitude": lon, "speed": speed, "course": 270.0, "gps_accuracy": 10},
    )
    hass.states.async_set(
        PERSON,
        state,
        {"friendly_name": "Alex", "latitude": lat, "longitude": lon, "source": TRACKER, "gps_accuracy": 10},
    )


async def _setup(hass: HomeAssistant, persons=(PERSON,)) -> MockConfigEntry:
    entry = MockConfigEntry(domain=DOMAIN, data={"zone": "zone.home", "persons": list(persons)})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _ride_home(hass: HomeAssistant, freezer, home) -> None:
    for dist in (3000, 2700, 2400):
        freezer.tick(timedelta(seconds=60))
        _report(hass, *offset(*home, 90, dist))
        await hass.async_block_till_done()


async def test_eta_holds_between_reports_and_expires(hass: HomeAssistant, zone, freezer) -> None:
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    await _setup(hass)
    await _ride_home(hass, freezer, home)
    state = hass.states.get("sensor.alex_eta")
    first, changed = float(state.state), state.last_updated

    # No new report for two minutes: no new information, so no new state.
    freezer.tick(timedelta(minutes=2))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    state = hass.states.get("sensor.alex_eta")
    assert float(state.state) == first and state.last_updated == changed

    # The phone goes quiet for half an hour: one update, to unknown.
    freezer.tick(timedelta(minutes=29))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert hass.states.get("sensor.alex_eta").state == "unknown"
    assert hass.states.get("binary_sensor.alex_heading_home").state == "unknown"
    assert hass.states.get("sensor.alex_status").state == "Away"


async def test_eta_unknown_when_not_heading_home(hass: HomeAssistant, zone, freezer) -> None:
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    await _setup(hass)
    for _ in range(2):
        freezer.tick(timedelta(seconds=120))
        _report(hass, *offset(*home, 0, 5000), speed=0.0)
        await hass.async_block_till_done()
    assert hass.states.get("sensor.alex_eta").state == "unknown"
    assert hass.states.get("binary_sensor.alex_heading_home").state == "off"


async def test_points_survive_a_reload_and_removal_deletes_them(
    hass: HomeAssistant, zone, freezer, hass_storage
) -> None:
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    entry = await _setup(hass)
    await _ride_home(hass, freezer, home)
    count = len(entry.runtime_data.people[PERSON].points)
    assert count >= 3

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert len(entry.runtime_data.people[PERSON].points) == count
    key = f"{DOMAIN}.{entry.entry_id}"
    assert key in hass_storage
    assert hass_storage[key]["data"]["backfilled"] == [PERSON]

    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert key not in hass_storage


async def test_options_flow_changes_people(hass: HomeAssistant, zone) -> None:
    other = "person.sam"
    hass.states.async_set(PERSON, "home", {"friendly_name": "Alex"})
    hass.states.async_set(other, "home", {"friendly_name": "Sam"})
    entry = await _setup(hass, persons=(PERSON, other))
    assert hass.states.get("sensor.sam_eta") is not None

    flow = await hass.config_entries.options.async_init(entry.entry_id)
    flow = await hass.config_entries.options.async_configure(flow["flow_id"], {"persons": []})
    assert flow["errors"] == {"persons": "no_persons"}
    flow = await hass.config_entries.options.async_configure(flow["flow_id"], {"persons": [PERSON]})
    assert flow["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    assert list(entry.runtime_data.people) == [PERSON]
    registry = er.async_get(hass)
    assert registry.async_get("sensor.sam_eta") is None
    assert registry.async_get("sensor.alex_eta") is not None


async def test_one_persons_report_does_not_touch_the_other(hass: HomeAssistant, zone, freezer) -> None:
    other = "person.sam"
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    hass.states.async_set(other, "home", {"friendly_name": "Sam", "latitude": home[0], "longitude": home[1]})
    await _setup(hass, persons=(PERSON, other))
    before = {e: hass.states.get(e).last_updated for e in ("sensor.sam_eta", "sensor.sam_status")}
    await _ride_home(hass, freezer, home)
    assert {e: hass.states.get(e).last_updated for e in before} == before


async def test_still_here_reports_count(hass: HomeAssistant, zone, freezer) -> None:
    """A tracker update with the same position (only speed changed) does not change the person entity,
    but it is a location report: it is stored and keeps the prediction from expiring."""
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    entry = await _setup(hass)
    far = offset(*home, 0, 5000)
    freezer.tick(timedelta(minutes=1))
    _report(hass, *far, speed=0.0)
    await hass.async_block_till_done()
    person_before = hass.states.get(PERSON).last_updated
    points = len(entry.runtime_data.people[PERSON].points)

    for speed in (0.2, 0.4):  # every 20 minutes: 40 minutes in all, never 30 without a report
        freezer.tick(timedelta(minutes=20))
        hass.states.async_set(
            TRACKER,
            "not_home",
            {
                "latitude": far[0],
                "longitude": far[1],
                "speed": speed,
                "course": 270.0,
                "gps_accuracy": 10,
            },
        )
        async_fire_time_changed(hass)
        await hass.async_block_till_done()

    assert hass.states.get(PERSON).last_updated == person_before
    assert len(entry.runtime_data.people[PERSON].points) == points + 2
    assert hass.states.get("binary_sensor.alex_heading_home").state == "off"  # known, not expired


async def test_router_trackers_are_ignored(hass: HomeAssistant, zone) -> None:
    hass.states.async_set("device_tracker.router", "home", {"source_type": "router"})
    hass.states.async_set(TRACKER, "home", {"source_type": "gps", "latitude": 1.0, "longitude": 1.0})
    hass.states.async_set(
        PERSON, "home", {"friendly_name": "Alex", "device_trackers": ["device_tracker.router", TRACKER]}
    )
    entry = await _setup(hass)
    assert entry.runtime_data.trackers_of(PERSON) == [TRACKER]


async def test_live_accuracy_is_scored_at_arrival(hass: HomeAssistant, zone, freezer) -> None:
    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    entry = await _setup(hass)
    sensor = "sensor.alex_eta_error"
    assert hass.states.get(sensor).state == "unknown"

    await _ride_home(hass, freezer, home)  # reports at 3.0, 2.7 and 2.4 km, one minute apart
    eta = float(hass.states.get("sensor.alex_eta").state)
    freezer.tick(timedelta(minutes=8))
    _report(hass, *home, state="home")
    await hass.async_block_till_done()

    state = hass.states.get(sensor)
    assert state.attributes["trips_scored"] == 1
    assert state.attributes["heading_home_hit_rate"] == 1.0
    # The last report said `eta` minutes and the arrival came 8 minutes later.
    assert float(state.state) >= abs(eta - 8) / 3
    assert hass.states.get(sensor).attributes["last_trip_error_min"] == float(state.state)

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(sensor).attributes["trips_scored"] == 1


async def test_diagnostics_download_has_no_locations(hass: HomeAssistant, zone, freezer) -> None:
    from custom_components.home_eta.diagnostics import async_get_config_entry_diagnostics

    home = (zone.attributes["latitude"], zone.attributes["longitude"])
    _report(hass, *home, state="home")
    entry = await _setup(hass)
    await _ride_home(hass, freezer, home)
    freezer.tick(timedelta(minutes=8))
    _report(hass, *home, state="home")
    await hass.async_block_till_done()

    diag = await async_get_config_entry_diagnostics(hass, entry)
    person = diag["people"][PERSON]
    assert person["locations_stored"] >= 4 and person["trackers"] == [TRACKER]
    assert len(person["live_accuracy"]["all_trips"]) == 1
    text = json_bytes(diag).decode()
    for coordinate in (home[0], home[1]):
        assert f"{coordinate:.3f}"[:-1] not in text  # no latitudes or longitudes, not even rounded
