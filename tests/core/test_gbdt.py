"""The numpy gradient boosting in core/gbdt.py."""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.home_eta.core.gbdt import MISSING, Binner, Classifier, QuantileRegressor, group_folds


def test_binner_numbers_categories_and_missing():
    X = np.array([[0.0, 2.0], [1.0, 5.0], [np.nan, 2.0], [3.0, np.nan], [4.0, 7.0]])
    B = Binner([False, True]).fit(X).transform(X)
    assert B[2, 0] == MISSING and B[3, 1] == MISSING
    assert list(B[[0, 1, 3, 4], 0]) == sorted(B[[0, 1, 3, 4], 0])  # order kept
    assert B[0, 1] == B[2, 1] != B[1, 1]  # same category, same bin
    unseen = Binner([False, True]).fit(X).transform(np.array([[1.0, 99.0]]))
    assert unseen[0, 1] == MISSING


def test_quantile_regressor_learns_a_step_and_quantiles():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 4000)
    y = np.where(x < 5, 10.0, 50.0) + rng.normal(0, 2, x.size)
    X = x[:, None]
    lo = QuantileRegressor(0.1, [False]).fit(X, y).predict(np.array([[2.0], [8.0]]))
    mid = QuantileRegressor(0.5, [False]).fit(X, y).predict(np.array([[2.0], [8.0]]))
    hi = QuantileRegressor(0.9, [False]).fit(X, y).predict(np.array([[2.0], [8.0]]))
    assert mid == pytest.approx([10, 50], abs=0.6)
    # the 10% and 90% quantiles of N(0, 2) are about -/+ 2.56
    assert lo == pytest.approx([10 - 2.56, 50 - 2.56], abs=0.8)
    assert hi == pytest.approx([10 + 2.56, 50 + 2.56], abs=0.8)


def test_missing_values_learn_their_own_direction():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 10, 2000)
    y = x.copy()
    x[:500] = np.nan
    y[:500] = 100.0
    pred = QuantileRegressor(0.5, [False]).fit(x[:, None], y).predict(np.array([[np.nan], [3.0]]))
    assert pred == pytest.approx([100, 3], abs=1)


def test_classifier_with_a_category():
    rng = np.random.default_rng(2)
    cat = rng.integers(0, 4, 3000).astype(float)
    x = rng.uniform(0, 1, 3000)
    p_true = np.where(cat == 2, 0.9, 0.1)
    y = (rng.uniform(0, 1, 3000) < p_true).astype(float)
    m = Classifier([True, False]).fit(np.c_[cat, x], y)
    p = m.predict_proba(np.array([[2.0, 0.5], [1.0, 0.5]]))
    assert p == pytest.approx([0.9, 0.1], abs=0.06)


def test_group_folds_keep_groups_together():
    groups = np.repeat(np.arange(10), np.arange(1, 11))
    seen = []
    for train, test in group_folds(groups, 3):
        assert not set(groups[train]) & set(groups[test])
        seen.extend(test)
    assert sorted(seen) == list(range(groups.size))


def test_close_to_scikit_learn_on_the_commuter():
    sklearn = pytest.importorskip("sklearn.ensemble")
    from custom_components.home_eta.core.model import CATEGORICAL_MASK
    from custom_components.home_eta.core.trips import build_samples

    from .sim import HOME, TZ, history, zones

    s = build_samples(history(days=40), HOME, cap_min=180, tz=TZ, zones=zones())
    X, y, groups = np.asarray(s.X), np.asarray(s.y), np.asarray(s.groups)
    ours, theirs = np.empty(y.size), np.empty(y.size)
    for train, test in group_folds(groups, 5):
        ours[test] = QuantileRegressor(0.5, CATEGORICAL_MASK).fit(X[train], y[train]).predict(X[test])
        ref = sklearn.HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.5,
            categorical_features=CATEGORICAL_MASK,
            max_iter=150,
            learning_rate=0.1,
        )
        theirs[test] = ref.fit(X[train], y[train]).predict(X[test])
    mae_ours, mae_theirs = np.abs(ours - y).mean(), np.abs(theirs - y).mean()
    assert mae_ours < mae_theirs * 1.25 + 0.5, (mae_ours, mae_theirs)
