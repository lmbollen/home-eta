"""Backfill from the recorder's history on first start.

The recorder test fixture of pytest-homeassistant-custom-component does not work under Python 3.14 yet
(its autospec mocks trip over deferred annotations), so the history call is mocked: the test checks how
it is called and what the integration does with the states it returns.
"""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant, State
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_eta.const import DOMAIN
from tests.core.sim import offset

PERSON = "person.alex"
TRACKER = "device_tracker.phone"


async def test_backfill_reads_tracker_history(hass: HomeAssistant) -> None:
    assert await async_setup_component(hass, "zone", {})
    await hass.async_block_till_done()
    z = hass.states.get("zone.home").attributes
    home = (z["latitude"], z["longitude"])

    # A ride home recorded before the integration existed.
    t0 = dt_util.utcnow() - timedelta(hours=2)
    history = []
    for i, dist in enumerate((3000, 2500, 2000, 1500, 1000, 0)):
        lat, lon = offset(*home, 0, dist)
        when = t0 + timedelta(seconds=90 * i)
        attrs = {"latitude": lat, "longitude": lon, "speed": 5.5, "course": 180.0, "gps_accuracy": 8}
        history.append(State(TRACKER, "home" if dist == 0 else "not_home", attrs, when, when, when))
    hass.states.async_set(TRACKER, "home", dict(history[-1].attributes))
    hass.states.async_set(
        PERSON,
        "home",
        {"friendly_name": "Alex", "latitude": home[0], "longitude": home[1], "source": TRACKER},
    )

    calls = []

    def fake_history(hass_, start, end, entity_ids, **kwargs):
        calls.append((entity_ids, kwargs))
        return {TRACKER: history}

    hass.config.components.add("recorder")
    recorder = SimpleNamespace(async_add_executor_job=hass.async_add_executor_job)
    with (
        patch("homeassistant.components.recorder.get_instance", return_value=recorder),
        patch("homeassistant.components.recorder.history.get_significant_states", side_effect=fake_history),
    ):
        entry = MockConfigEntry(domain=DOMAIN, data={"zone": "zone.home", "persons": [PERSON]})
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    assert calls == [
        ([TRACKER], {"significant_changes_only": False, "minimal_response": False, "no_attributes": False})
    ]
    person = entry.runtime_data.people[PERSON]
    assert person.backfilled
    assert len(person.points) == 6
    assert person.points[0].speed == pytest.approx(5.5) and person.points[0].course == pytest.approx(180)
    assert person.report.trips == 1


async def test_backfill_waits_for_the_tracker(hass: HomeAssistant) -> None:
    """Without a device tracker yet, backfill is not marked done, so the next start tries again."""
    assert await async_setup_component(hass, "zone", {})
    hass.states.async_set(PERSON, "home", {"friendly_name": "Alex"})
    entry = MockConfigEntry(domain=DOMAIN, data={"zone": "zone.home", "persons": [PERSON]})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert not entry.runtime_data.people[PERSON].backfilled
