"""The learned ETA model, and the distance/speed heuristic it falls back to.

The model is three gradient-boosted regressors (scikit-learn's HistGradientBoostingRegressor) with
quantile loss, giving an early, a typical and a late estimate in minutes. Before it is used it has to
beat the heuristic in leave-trips-out cross-validation; until then (too few trips, scikit-learn not
installed, or simply worse) predictions come from the heuristic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isnan

from .features import IDX, approach_ms
from .trips import Samples

QUANTILES = (0.2, 0.5, 0.8)
MIN_TRIPS = 8
MIN_SAMPLES = 150
MAX_FOLDS = 5

DETOUR = 1.3
"""Route length over straight-line distance, for the heuristic."""

MIN_APPROACH_MS = 0.5
"""Closing in slower than this (about 2 km/h) counts as not heading home."""


@dataclass(frozen=True, slots=True)
class Prediction:
    early: float
    minutes: float
    late: float
    method: str  # "model", "heuristic" or "home"

    def heading_home(self, cap_min: float) -> bool:
        return self.minutes < cap_min


@dataclass(frozen=True, slots=True)
class TrainReport:
    trips: int = 0
    samples: int = 0
    model_mae: float | None = None
    heuristic_mae: float | None = None
    uses_model: bool = False
    reason: str = "not trained yet"


def heuristic(f: Sequence[float], cap_min: float) -> tuple[float, float, float]:
    """Remaining route distance divided by current speed; cap_min when not closing in on home."""
    approach = approach_ms(f)
    if isnan(approach) or approach < MIN_APPROACH_MS:
        return cap_min, cap_min, cap_min
    speed = f[IDX["speed_ms"]]
    v = speed if not isnan(speed) and speed > approach else approach
    mid = f[IDX["distance_km"]] * 1000 * DETOUR / v / 60

    def clip(m: float) -> float:
        return max(0.0, min(cap_min, m))

    return clip(mid * 0.75), clip(mid), clip(mid * 1.35)


def _regressor(quantile: float):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        l2_regularization=1.0,
    )


class EtaModel:
    def __init__(self, cap_min: float) -> None:
        self.cap_min = cap_min
        self.report = TrainReport()
        self._models: list | None = None

    def fit(self, s: Samples) -> TrainReport:
        """Train on samples; keeps the heuristic if the model does not beat it out of sample."""
        self._models = None
        n, trips = len(s), s.n_trips
        if n == 0:
            self.report = TrainReport(reason="no completed trips yet")
            return self.report
        heur_mae = sum(abs(heuristic(x, self.cap_min)[1] - y) for x, y in zip(s.X, s.y, strict=True)) / n

        def keep(reason: str, model_mae: float | None = None) -> TrainReport:
            self.report = TrainReport(trips, n, model_mae, heur_mae, False, reason)
            return self.report

        if trips < MIN_TRIPS or n < MIN_SAMPLES:
            return keep(f"need {MIN_TRIPS} trips and {MIN_SAMPLES} samples, have {trips} and {n}")
        try:
            import numpy as np
            from sklearn.model_selection import GroupKFold
        except ImportError:
            return keep("scikit-learn is not installed")

        X = np.asarray(s.X, dtype=float)
        y = np.asarray(s.y, dtype=float)
        groups = np.asarray(s.groups)
        errors = np.empty(n)
        for train, test in GroupKFold(n_splits=min(MAX_FOLDS, trips)).split(X, y, groups):
            m = _regressor(0.5).fit(X[train], y[train])
            errors[test] = np.abs(np.clip(m.predict(X[test]), 0, self.cap_min) - y[test])
        model_mae = float(errors.mean())
        if model_mae >= heur_mae:
            return keep("model does not beat the heuristic yet", model_mae)

        self._models = [_regressor(q).fit(X, y) for q in QUANTILES]
        self.report = TrainReport(trips, n, model_mae, heur_mae, True, "model beats the heuristic")
        return self.report

    def predict(self, f: Sequence[float]) -> Prediction:
        if self._models is None:
            return Prediction(*heuristic(f, self.cap_min), "heuristic")
        import numpy as np

        row = np.asarray([f], dtype=float)
        # Someone visibly closing in on home arrives within the heuristic's late estimate, whatever the
        # model learned about the time of day (a ride home at an hour it has never seen otherwise reads
        # as "not heading home").
        ceiling = heuristic(f, self.cap_min)[2]
        qs = sorted(float(np.clip(m.predict(row)[0], 0, ceiling)) for m in self._models)
        return Prediction(qs[0], qs[1], qs[2], "model")
