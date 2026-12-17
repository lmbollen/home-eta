"""Train and test the ETA model with the recorded location history of a Home Assistant instance.

    HA_URL=http://homeassistant.local:8123 HA_TOKEN=... uv run python tools/evaluate.py device_tracker.phone [...]

The tool compares feature sets with leave-trips-out cross-validation. It shows only totals: the
number of trips, the number of samples and the errors. It does not show locations.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from custom_components.home_eta.core.features import IDX  # noqa: E402
from custom_components.home_eta.core.gbdt import group_folds  # noqa: E402
from custom_components.home_eta.core.model import HORIZON_MIN, _classifier, _regressor, heuristic  # noqa: E402
from custom_components.home_eta.core.points import Home, Point, Zone  # noqa: E402
from custom_components.home_eta.core.trips import build_samples  # noqa: E402

CAP_MIN = 180
DAYS = 30

GROUPS = {
    "rotated velocity": ("sideways_ms", "heading_cos", "heading_sin"),
    "zones": ("zone", "last_zone", "min_since_left"),
    "last two locations": ("prev_distance_km", "span_min"),
}
VARIANTS = {
    "all features": (),
    "without last two locations": ("last two locations",),
    "without rotated velocity": ("rotated velocity",),
    "without zones": ("zones",),
    "without both": ("rotated velocity", "zones"),
}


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


def load_zones() -> list[Zone]:
    zones = []
    for s in get("/api/states"):
        a = s["attributes"]
        if s["entity_id"].startswith("zone.") and a.get("latitude") is not None:
            zones.append(Zone(s["entity_id"], a["latitude"], a["longitude"], a.get("radius", 100)))
    return sorted(zones, key=lambda z: (z.entity_id != "zone.home", z.entity_id))


def load_points(tracker: str) -> list[Point]:
    now = datetime.now(UTC)
    start = (now - timedelta(days=DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = now.strftime("%Y-%m-%dT%H:%M:%SZ")  # without it the API returns one day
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
    return sorted(points, key=lambda p: p.ts)


def cross_validate(X, y, groups, drop: tuple[str, ...]):
    X = X.copy()
    for g in drop:
        for name in GROUPS[g]:
            X[:, IDX[name]] = np.nan
    t = (y < HORIZON_MIN).astype(int)
    pred = np.empty(len(y))
    proba = np.empty(len(y))
    for train, test in group_folds(groups, min(5, len(set(groups)))):
        pred[test] = np.clip(_regressor(0.5).fit(X[train], y[train]).predict(X[test]), 0, CAP_MIN)
        late = np.array([heuristic(x, CAP_MIN)[2] for x in X[test]])
        pred[test] = np.minimum(pred[test], late)
        if len(set(t[train])) == 2:
            proba[test] = _classifier().fit(X[train], t[train]).predict_proba(X[test])
        else:
            proba[test] = t[train][0]
    return pred, proba


def report(name: str, y, pred, proba) -> None:
    t = (y < HORIZON_MIN).astype(int)
    near = y < 15
    mid = (y >= 15) & (y < HORIZON_MIN)

    def band(mask):
        return float(np.abs(pred - y)[mask].mean()) if mask.any() else float("nan")

    print(
        f"  {name:26s} MAE all {np.abs(pred - y).mean():5.1f}  <15 min {band(near):5.1f}"
        f"  15-{HORIZON_MIN} min {band(mid):5.1f}"
        f"  | heading home: Brier {((proba - t) ** 2).mean():.3f}  accuracy {((proba >= 0.5) == t).mean():.0%}"
    )


def main(trackers: list[str]) -> None:
    tz = ZoneInfo(get("/api/config")["time_zone"])
    zones = load_zones()
    z = zones[0]
    home = Home(z.lat, z.lon, z.radius_m)
    print(f"{len(zones)} zones; 'heading home' means home within {HORIZON_MIN} min")
    for tracker in trackers:
        points = load_points(tracker)
        s = build_samples(
            points, home, cap_min=CAP_MIN, now=datetime.now(UTC).timestamp(), tz=tz, zones=zones
        )
        X, y, groups = np.asarray(s.X, dtype=float), np.asarray(s.y), np.asarray(s.groups)
        print(f"{tracker}: {len(points)} points, {s.n_trips} trips, {len(s)} samples")
        h = np.array([heuristic(x, CAP_MIN) for x in X])
        report("heuristic", y, h[:, 1], (h[:, 1] < HORIZON_MIN).astype(float))
        for name, drop in VARIANTS.items():
            report(name, y, *cross_validate(X, y, groups, drop))


if __name__ == "__main__":
    main(sys.argv[1:])
