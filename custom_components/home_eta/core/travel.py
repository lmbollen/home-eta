"""Travel time: how long the trip home would take if the person set off now.

The ETA (model.py) answers "when will they be home", which includes how long they stay where they are.
This answers a different question: the duration of the trip itself, from the current position.

Training data: the samples where the person was already on the way home (closing in on home, and home
within the cap), labelled with the minutes they then still needed. Its inputs are only what is known before
setting off: distance and direction from home, time of day and weekday. Speed and heading are left out,
as someone who has not left yet has none.

Before the gradient-boosted model is used it must beat a baseline in leave-trips-out cross-validation.
The baseline is personal too: the route distance (straight line times DETOUR) divided by the person's own
median speed on the way home.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isnan

import numpy as np

from .features import IDX, approach_ms
from .gbdt import QuantileRegressor, group_folds
from .model import DETOUR, MIN_APPROACH_MS
from .trips import Samples

INPUTS = ("distance_km", "bearing_sin", "bearing_cos", "hour_sin", "hour_cos", "weekend")
_COLS = [IDX[name] for name in INPUTS]

DEFAULT_SPEED_MS = 4.5
"""Speed assumed before any trip home is known (about 16 km/h, a cyclist)."""

MIN_SPEED_TRIPS = 3
"""Trips needed before the person's own speed replaces DEFAULT_SPEED_MS."""

SPEED_RANGE_MS = (1.0, 40.0)
"""Learned speeds are clipped to walking pace .. motorway."""

MIN_TRIPS = 5
MIN_SAMPLES = 40
MIN_DISTANCE_KM = 0.3
"""Samples closer to home than this say little about travel speed."""


@dataclass(frozen=True, slots=True)
class TravelReport:
    trips: int = 0
    samples: int = 0
    speed_kmh: float = DEFAULT_SPEED_MS * 3.6
    model_mae: float | None = None
    baseline_mae: float | None = None
    uses_model: bool = False


def _on_the_way(f: Sequence[float], y: float, cap_min: float) -> bool:
    a = approach_ms(f)
    return y < cap_min and not isnan(a) and a >= MIN_APPROACH_MS and f[IDX["distance_km"]] >= MIN_DISTANCE_KM


class TravelModel:
    def __init__(self, cap_min: float) -> None:
        self.cap_min = cap_min
        self.speed_ms = DEFAULT_SPEED_MS
        self.report = TravelReport()
        self._model: QuantileRegressor | None = None

    def baseline(self, distance_km: float) -> float:
        return distance_km * 1000 * DETOUR / self.speed_ms / 60

    def fit(self, s: Samples) -> TravelReport:
        self._model = None
        keep = [i for i, (x, y) in enumerate(zip(s.X, s.y, strict=True)) if _on_the_way(x, y, self.cap_min)]
        if not keep:
            self.report = TravelReport()
            return self.report
        X = np.asarray([s.X[i] for i in keep], dtype=float)[:, _COLS]
        y = np.asarray([s.y[i] for i in keep], dtype=float)
        groups = np.asarray([s.groups[i] for i in keep])
        trips = len(set(groups.tolist()))
        if trips >= MIN_SPEED_TRIPS:
            dist_m = X[:, 0] * 1000 * DETOUR
            self.speed_ms = float(np.clip(np.median(dist_m / np.maximum(y * 60, 60)), *SPEED_RANGE_MS))
        base = X[:, 0] * 1000 * DETOUR / self.speed_ms / 60
        base_mae = float(np.abs(base - y).mean())
        report = TravelReport(trips, len(y), round(self.speed_ms * 3.6, 1), None, base_mae, False)
        if trips < MIN_TRIPS or len(y) < MIN_SAMPLES:
            self.report = report
            return report

        pred = np.empty(len(y))
        for train, test in group_folds(groups, min(5, trips)):
            pred[test] = _regressor().fit(X[train], y[train]).predict(X[test])
        model_mae = float(np.abs(np.maximum(pred, 0) - y).mean())
        uses_model = bool(model_mae < base_mae)
        if uses_model:
            self._model = _regressor().fit(X, y)
        self.report = TravelReport(trips, len(y), report.speed_kmh, model_mae, base_mae, uses_model)
        return self.report

    def predict(self, f: Sequence[float]) -> float:
        """Minutes from the position in f to home, setting off now."""
        if self._model is None:
            return self.baseline(f[IDX["distance_km"]])
        row = np.asarray([[f[c] for c in _COLS]], dtype=float)
        return max(0.0, float(self._model.predict(row)[0]))


def _regressor() -> QuantileRegressor:
    # Few, small inputs: shallower trees and a larger leaf size than the ETA model.
    return QuantileRegressor(0.5, [False] * len(INPUTS), max_iter=100, max_depth=3, min_samples_leaf=8)
