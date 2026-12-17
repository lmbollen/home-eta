"""Small histogram-based gradient-boosted decision trees in numpy.

Home Assistant OS runs on Alpine Linux (musl), for which scikit-learn publishes no wheels, and building it
there fails. numpy is available, so the model uses this implementation instead. It follows the same idea
as scikit-learn's HistGradientBoosting estimators, at a much smaller scale:

- Every feature is cut into at most MAX_BINS bins (quantiles for numbers, one bin per value for
  categories). Missing values (NaN) get a bin of their own, and each split learns which side they go to.
- Trees grow depth-first to max_depth, with at least min_samples_leaf samples per leaf. A numeric split
  sends bins <= k left; a categorical split sends one category left and the rest right.
- QuantileRegressor minimises the pinball loss: splits are chosen on its gradient, and each leaf gets the
  quantile of the residuals that reach it (the same line search scikit-learn uses).
- Classifier minimises the log loss with Newton steps (gradient and hessian).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

MAX_BINS = 32
MISSING = MAX_BINS
"""Bin index of missing values; the value bins are 0 .. MAX_BINS - 1."""
N_BINS = MAX_BINS + 1


class Binner:
    """Maps raw feature values to bin indices."""

    def __init__(self, categorical: Sequence[bool]) -> None:
        self.categorical = list(categorical)
        self._edges: list[np.ndarray] = []

    def fit(self, X: np.ndarray) -> Binner:
        self._edges = []
        for j, cat in enumerate(self.categorical):
            col = X[:, j]
            col = col[~np.isnan(col)]
            if cat:
                values, counts = np.unique(col, return_counts=True)
                keep = values[np.argsort(-counts, kind="stable")[:MAX_BINS]]  # the most frequent categories
                self._edges.append(np.sort(keep))
            elif col.size == 0:
                self._edges.append(np.empty(0))
            else:
                qs = np.quantile(col, np.linspace(0, 1, MAX_BINS + 1)[1:-1])
                self._edges.append(np.unique(qs))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.full(X.shape, MISSING, dtype=np.int64)  # int64: bincount needs it, and it indexes fast
        for j, (cat, edges) in enumerate(zip(self.categorical, self._edges, strict=True)):
            col = X[:, j]
            present = ~np.isnan(col)
            if cat:
                if edges.size == 0:
                    continue
                pos = np.clip(np.searchsorted(edges, col[present]), 0, edges.size - 1)
                known = edges[pos] == col[present]
                idx = np.flatnonzero(present)
                out[idx[known], j] = pos[known]  # unknown categories count as missing
            else:
                out[present, j] = np.searchsorted(edges, col[present], side="right")
        return out


@dataclass(slots=True)
class _Node:
    value: float = 0.0
    feature: int = -1  # -1 for a leaf
    threshold: int = 0  # numeric: bins <= threshold go left; categorical: this bin goes left
    categorical: bool = False
    missing_left: bool = False
    left: int = -1
    right: int = -1


def _predict_tree(nodes: list[_Node], B: np.ndarray) -> np.ndarray:
    out = np.empty(B.shape[0])
    stack = [(0, np.arange(B.shape[0]))]
    while stack:
        i, idx = stack.pop()
        node = nodes[i]
        if node.feature < 0 or idx.size == 0:
            out[idx] = node.value
            continue
        col = B[idx, node.feature]
        if node.categorical:
            go_left = col == node.threshold
        else:
            go_left = col <= node.threshold
        missing = col == MISSING
        go_left = np.where(missing, node.missing_left, go_left)
        stack.append((node.left, idx[go_left]))
        stack.append((node.right, idx[~go_left]))
    return out


class _Booster:
    """Shared tree growing; subclasses define the loss."""

    def __init__(
        self,
        categorical: Sequence[bool],
        *,
        max_iter: int = 150,
        learning_rate: float = 0.1,
        max_depth: int = 4,
        min_samples_leaf: int = 10,
        l2_regularization: float = 1.0,
    ) -> None:
        self.categorical = list(categorical)
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2_regularization
        self._binner = Binner(categorical)
        self._trees: list[list[_Node]] = []
        self._init = 0.0

    # --- loss hooks ------------------------------------------------------------------------------

    def _initial(self, y: np.ndarray) -> float:
        raise NotImplementedError

    def _grad_hess(self, y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _leaf_value(
        self, idx: np.ndarray, y: np.ndarray, raw: np.ndarray, g: np.ndarray, h: np.ndarray
    ) -> float:
        return float(-g[idx].sum() / (h[idx].sum() + self.l2))

    # --- fitting ---------------------------------------------------------------------------------

    def _fit_raw(self, X: np.ndarray, y: np.ndarray) -> None:
        B = self._binner.fit(X).transform(X)
        self._init = self._initial(y)
        raw = np.full(y.shape[0], self._init)
        self._trees = []
        for _ in range(self.max_iter):
            g, h = self._grad_hess(y, raw)
            nodes: list[_Node] = []
            update = np.zeros(y.shape[0])
            self._grow(nodes, np.arange(y.shape[0]), B, y, raw, g, h, 0, update)
            raw += self.learning_rate * update
            self._trees.append(nodes)

    def _grow(self, nodes, idx, B, y, raw, g, h, depth, update) -> int:
        """Grows the subtree for the samples idx; writes leaf values for them into update."""
        me = len(nodes)
        nodes.append(_Node())
        split = None
        if depth < self.max_depth and idx.size >= 2 * self.min_samples_leaf:
            split = self._best_split(B[idx], g[idx], h[idx])
        if split is None:
            value = self._leaf_value(idx, y, raw, g, h)
            nodes[me].value = value
            update[idx] = value
            return me
        feature, threshold, categorical, missing_left = split
        col = B[idx, feature]
        go_left = (col == threshold) if categorical else (col <= threshold)
        go_left = np.where(col == MISSING, missing_left, go_left)
        node = nodes[me]
        node.feature, node.threshold = feature, threshold
        node.categorical, node.missing_left = categorical, missing_left
        node.left = self._grow(nodes, idx[go_left], B, y, raw, g, h, depth + 1, update)
        node.right = self._grow(nodes, idx[~go_left], B, y, raw, g, h, depth + 1, update)
        return me

    def _best_split(self, B: np.ndarray, g: np.ndarray, h: np.ndarray):
        lam, min_leaf = self.l2, self.min_samples_leaf
        n, d = B.shape
        G, H = g.sum(), h.sum()
        parent = G * G / (H + lam)
        # All features' histograms in one bincount each: bin b of feature j lands at j * N_BINS + b.
        flat = (B + np.arange(d) * N_BINS).ravel()
        Gh = np.bincount(flat, np.repeat(g, d), d * N_BINS).reshape(d, N_BINS)
        Hh = np.bincount(flat, np.repeat(h, d), d * N_BINS).reshape(d, N_BINS)
        Ch = np.bincount(flat, minlength=d * N_BINS).reshape(d, N_BINS)
        best_gain, best = 1e-9, None
        for j, cat in enumerate(self.categorical):
            Gb, Hb, Cb = Gh[j], Hh[j], Ch[j]
            Gm, Hm, Cm = Gb[MISSING], Hb[MISSING], Cb[MISSING]
            if cat:
                # one category left, everything else (missing included) right
                options = [(Gb[:MAX_BINS], Hb[:MAX_BINS], Cb[:MAX_BINS], False)]
            else:
                GL, HL, CL = np.cumsum(Gb[:MAX_BINS]), np.cumsum(Hb[:MAX_BINS]), np.cumsum(Cb[:MAX_BINS])
                options = [(GL, HL, CL, False)]
                if Cm:
                    options.append((GL + Gm, HL + Hm, CL + Cm, True))
            for GLo, HLo, CLo, missing_left in options:
                CR = n - CLo
                gain = GLo**2 / (HLo + lam) + (G - GLo) ** 2 / (H - HLo + lam) - parent
                gain = np.where((CLo >= min_leaf) & (CR >= min_leaf), gain, -np.inf)
                k = int(np.argmax(gain))
                if gain[k] > best_gain:
                    if not Cm and not cat:
                        # No missing values seen here: send future ones to the larger child.
                        missing_left = bool(CLo[k] >= CR[k])
                    best_gain, best = float(gain[k]), (j, k, cat, missing_left)
        return best

    def _raw(self, X: np.ndarray) -> np.ndarray:
        B = self._binner.transform(np.asarray(X, dtype=float))
        raw = np.full(B.shape[0], self._init)
        for nodes in self._trees:
            raw += self.learning_rate * _predict_tree(nodes, B)
        return raw


class QuantileRegressor(_Booster):
    """Predicts the given quantile of y (pinball loss)."""

    def __init__(self, quantile: float, categorical: Sequence[bool], **kwargs) -> None:
        super().__init__(categorical, **kwargs)
        self.quantile = quantile

    def _initial(self, y):
        return float(np.quantile(y, self.quantile))

    def _grad_hess(self, y, raw):
        g = np.where(y < raw, 1.0 - self.quantile, -self.quantile)
        return g, np.ones_like(g)

    def _leaf_value(self, idx, y, raw, g, h):
        return float(np.quantile(y[idx] - raw[idx], self.quantile)) if idx.size else 0.0

    def fit(self, X, y) -> QuantileRegressor:
        self._fit_raw(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X) -> np.ndarray:
        return self._raw(X)


class Classifier(_Booster):
    """Binary classifier (log loss); predict_proba gives P(y = 1)."""

    def _initial(self, y):
        p = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        return float(np.log(p / (1 - p)))

    def _grad_hess(self, y, raw):
        p = 1.0 / (1.0 + np.exp(-raw))
        return p - y, np.maximum(p * (1 - p), 1e-6)

    def fit(self, X, y) -> Classifier:
        self._fit_raw(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict_proba(self, X) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self._raw(X)))


def group_folds(groups: np.ndarray, n_splits: int):
    """(train, test) index pairs that keep each group (trip) in one fold, folds of similar size."""
    uniq, sizes = np.unique(groups, return_counts=True)
    fold_of_group: dict = {}
    load = np.zeros(n_splits)
    for i in np.argsort(-sizes, kind="stable"):  # largest groups first, each to the emptiest fold
        f = int(np.argmin(load))
        fold_of_group[uniq[i]] = f
        load[f] += sizes[i]
    fold = np.array([fold_of_group[g] for g in groups])
    for f in range(n_splits):
        yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)
