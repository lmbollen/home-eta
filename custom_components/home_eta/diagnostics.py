"""Download diagnostics: training results and live accuracy per person, without any locations."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from homeassistant.core import HomeAssistant

from . import HomeEtaConfigEntry
from .const import ACCURACY_TRIPS, CAP_MIN
from .core.accuracy import summarise
from .core.features import FEATURE_NAMES
from .core.model import HORIZON_MIN


def _iso(ts: float | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts, UTC).isoformat()


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: HomeEtaConfigEntry
) -> dict[str, Any]:
    manager = entry.runtime_data
    people = {}
    for pid, person in manager.people.items():
        points = person.points
        prediction = manager.current(person)
        people[pid] = {
            "trackers": manager.trackers_of(pid),
            "locations_stored": len(points),
            "first_location": _iso(points[0].ts) if points else None,
            "last_location": _iso(points[-1].ts) if points else None,
            "backfilled": person.backfilled,
            "last_trained": person.trained_at.isoformat() if person.trained_at else None,
            "eta_training": asdict(person.report),
            "travel_time_training": asdict(person.travel.report),
            "current_prediction": None if prediction is None else asdict(prediction),
            "live_accuracy": {
                "last_20_trips": asdict(summarise(person.scores, ACCURACY_TRIPS)),
                "all_trips": [{**s.to_dict(), "arrival": _iso(s.arrival_ts)} for s in person.scores],
                "reports_waiting_for_arrival": len(person.reported),
            },
        }
    return {
        "settings": {
            "zone": manager.zone_id,
            "persons": list(manager.people),
            "cap_min": CAP_MIN,
            "heading_home_horizon_min": HORIZON_MIN,
            "zones_used_by_model": [z.entity_id for z in next(iter(manager.people.values())).model.zones]
            if manager.people
            else [],
            "features": list(FEATURE_NAMES),
        },
        "people": people,
    }
