"""The learned ETA model, and the distance/speed heuristic it falls back to.

Two parts, both gradient-boosted trees from scikit-learn:

- ETA: three HistGradientBoostingRegressors with quantile loss give an early, a typical and a late
  estimate in minutes.
- Confidence: a HistGradientBoostingClassifier gives the probability that the person is home within
  HORIZON_MIN minutes. That probability decides whether they count as heading home.

Each part is only used when it beats the heuristic in leave-trips-out cross-validation; until then
(too few trips, scikit-learn not installed, or simply worse) the heuristic answers instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isnan

from .features import CATEGORICAL, FEATURE_NAMES, IDX, approach_ms
from .points import Zone
from .trips import Samples

QUANTILES = (0.2, 0.5, 0.8)
MIN_TRIPS = 8
MIN_SAMPLES = 150
MAX_FOLDS = 5

HORIZON_MIN = 60
""""Heading home" means: home within this many minutes."""

HEADING_THRESHOLD = 0.5
"""Confidence at or above which someone counts as heading home."""

DETOUR = 1.3
"""Route length over straight-line distance, for the heuristic."""

MIN_APPROACH_MS = 0.5
"""Closing in slower than this (about 2 km/h) counts as not heading home."""

CATEGORICAL_MASK = [name in CATEGORICAL for name in FEATURE_NAMES]


@dataclass(frozen=True, slots=True)
class Prediction:
    early: float
    minutes: float
    late: float
    method: str  # "model", "heuristic" or "home"
    confidence: float | None = None  # probability of being home within HORIZON_MIN; None without a classifier
    heading_home: bool = False


@dataclass(frozen=True, slots=True)
class TrainReport:
    trips: int = 0
    samples: int = 0
    model_mae: float | None = None
    heuristic_mae: float | None = None
    uses_model: bool = False
    classifier_brier: float | None = None
    heuristic_error_rate: float | None = None
    uses_classifier: bool = False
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


_TREE_PARAMS = dict(
    max_iter=200,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=10,
    l2_regularization=1.0,
    categorical_features=CATEGORICAL_MASK,
)


def _regressor(quantile: float):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **_TREE_PARAMS)


def _classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**_TREE_PARAMS)


@dataclass
class EtaModel:
    cap_min: float
    zones: list[Zone] = field(default_factory=list)
    """The zones the zone features were numbered with during training; prediction must use the same."""
    report: TrainReport = field(default_factory=TrainReport)
    _regressors: list | None = None
    _classifier: object | None = None

    def fit(self, s: Samples) -> TrainReport:
        """Train on samples; each part keeps the heuristic if it does not beat it out of sample."""
        self._regressors = None
        self._classifier = None
        n, trips = len(s), s.n_trips
        if n == 0:
            self.report = TrainReport(reason="no completed trips yet")
            return self.report
        heur = [heuristic(x, self.cap_min)[1] for x in s.X]
        heur_mae = sum(abs(h - y) for h, y in zip(heur, s.y, strict=True)) / n
        heur_err = sum((h < HORIZON_MIN) != (y < HORIZON_MIN) for h, y in zip(heur, s.y, strict=True)) / n

        def keep(reason: str) -> TrainReport:
            self.report = TrainReport(trips, n, None, heur_mae, False, None, heur_err, False, reason)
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
        t = (y < HORIZON_MIN).astype(int)
        groups = np.asarray(s.groups)
        abs_err = np.empty(n)
        proba = np.empty(n)
        for train, test in GroupKFold(n_splits=min(MAX_FOLDS, trips)).split(X, y, groups):
            m = _regressor(0.5).fit(X[train], y[train])
            abs_err[test] = np.abs(np.clip(m.predict(X[test]), 0, self.cap_min) - y[test])
            if len(set(t[train])) == 2:
                proba[test] = _classifier().fit(X[train], t[train]).predict_proba(X[test])[:, 1]
            else:
                proba[test] = t[train][0]
        model_mae = float(abs_err.mean())
        brier = float(((proba - t) ** 2).mean())

        uses_model = model_mae < heur_mae
        # A 0/1 guess has a Brier score equal to its error rate, so the two compare directly.
        uses_classifier = brier < heur_err and len(set(t)) == 2
        if uses_model:
            self._regressors = [_regressor(q).fit(X, y) for q in QUANTILES]
        if uses_classifier:
            self._classifier = _classifier().fit(X, t)
        parts = [name for name, used in (("ETA", uses_model), ("confidence", uses_classifier)) if used]
        reason = f"model used for {' and '.join(parts)}" if parts else "model does not beat the heuristic yet"
        self.report = TrainReport(
            trips, n, model_mae, heur_mae, uses_model, brier, heur_err, uses_classifier, reason
        )
        return self.report

    def predict(self, f: Sequence[float]) -> Prediction:
        h_early, h_mid, h_late = heuristic(f, self.cap_min)
        confidence: float | None = None
        if self._regressors is None and self._classifier is None:
            return Prediction(h_early, h_mid, h_late, "heuristic", None, h_mid < HORIZON_MIN)

        import numpy as np

        row = np.asarray([f], dtype=float)
        if self._regressors is not None:
            # Someone visibly closing in on home arrives within the heuristic's late estimate, whatever
            # the model learned about the time of day (a ride home at an hour it has never seen
            # otherwise reads as "not heading home").
            early, mid, late = sorted(float(np.clip(m.predict(row)[0], 0, h_late)) for m in self._regressors)
        else:
            early, mid, late = h_early, h_mid, h_late
        if self._classifier is not None:
            confidence = float(self._classifier.predict_proba(row)[0, 1])
            heading = confidence >= HEADING_THRESHOLD
        else:
            heading = mid < HORIZON_MIN
        return Prediction(early, mid, late, "model", confidence, heading)
