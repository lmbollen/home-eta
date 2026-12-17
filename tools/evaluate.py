"""Train and test the ETA model with the recorded location history of a Home Assistant instance.

    HA_URL=http://homeassistant.local:8123 HA_TOKEN=... uv run python tools/evaluate.py device_tracker.phone [...]

The tool shows only totals: the number of trips, the number of samples and the cross-validated errors.
It does not show locations.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from custom_components.home_eta.core.model import EtaModel  # noqa: E402
from custom_components.home_eta.core.points import Home, Point  # noqa: E402
from custom_components.home_eta.core.trips import build_samples  # noqa: E402

CAP_MIN = 180


def get(path: str):
    req = urllib.request.Request(
        os.environ["HA_URL"].rstrip("/") + path, headers={"Authorization": f"Bearer {os.environ['HA_TOKEN']}"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def num(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def main(trackers: list[str], days: int = 30) -> None:
    tz = ZoneInfo(get("/api/config")["time_zone"])
    z = get("/api/states/zone.home")["attributes"]
    home = Home(z["latitude"], z["longitude"], z.get("radius", 100))
    start = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")  # without it the API returns one day
    for tracker in trackers:
        hist = get(
            f"/api/history/period/{start}?filter_entity_id={tracker}&end_time={end}&significant_changes_only=0"
        )
        points = []
        for s in hist[0] if hist else []:
            a = s.get("attributes", {})
            if a.get("latitude") is None:
                continue
            ts = datetime.fromisoformat(s["last_updated"]).timestamp()
            points.append(
                Point(
                    ts,
                    a["latitude"],
                    a["longitude"],
                    num(a.get("speed")),
                    num(a.get("course")),
                    num(a.get("gps_accuracy")),
                )
            )
        points.sort(key=lambda p: p.ts)
        samples = build_samples(points, home, cap_min=CAP_MIN, now=datetime.now(UTC).timestamp(), tz=tz)
        inbound = sum(1 for y in samples.y if y < 60)
        speeds = [p.speed for p in points if p.speed is not None]
        print(
            f"{tracker}: {len(points)} points over {(points[-1].ts - points[0].ts) / 86400:.1f} days, "
            f"{len(speeds)} with speed (max {max(speeds, default=0):.1f})"
        )
        print(f"  {samples.n_trips} trips, {len(samples)} samples ({inbound} within an hour of arriving)")
        print(f"  {EtaModel(CAP_MIN).fit(samples)}")


if __name__ == "__main__":
    main(sys.argv[1:])
