"""Honest trees for conditional local linear treatment moments.

Honesty and local estimation follow the causal and generalised forest literature:
https://doi.org/10.1080/01621459.2017.1319839
https://doi.org/10.1214/18-AOS1709
"""

import numpy as np
from joblib import Parallel, delayed


def _coefficient(treatment, outcome):
    centered = treatment - treatment.mean(axis=0)
    if np.linalg.matrix_rank(centered) < treatment.shape[1]:
        return None
    return np.linalg.lstsq(centered, outcome - outcome.mean(), rcond=None)[0]


def _grow(x, t, y, split, estimate, minimum, depth, rng, fallback):
    coefficient = _coefficient(t[estimate], y[estimate])
    if coefficient is None:
        return fallback
    if depth == 0 or min(len(split), len(estimate)) < 2 * minimum:
        return coefficient

    best = None
    best_gain = 0.0
    for feature in rng.permutation(x.shape[1])[:max(1, int(np.sqrt(x.shape[1])))]:
        for threshold in np.unique(np.quantile(x[split, feature], [.2, .35, .5, .65, .8])):
            left = x[split, feature] <= threshold
            honest_left = x[estimate, feature] <= threshold
            if min(left.sum(), (~left).sum(), honest_left.sum(), (~honest_left).sum()) < minimum:
                continue
            a = _coefficient(t[split[left]], y[split[left]])
            b = _coefficient(t[split[~left]], y[split[~left]])
            if a is None or b is None:
                continue
            gain = left.mean() * (~left).mean() * np.sum((a - b)**2)
            if gain > best_gain:
                best_gain = gain
                best = feature, threshold, left, honest_left
    if best is None:
        return coefficient
    feature, threshold, left, honest_left = best
    remaining = None if depth is None else depth - 1
    return (feature, threshold,
            _grow(x, t, y, split[left], estimate[honest_left], minimum, remaining, rng, coefficient),
            _grow(x, t, y, split[~left], estimate[~honest_left], minimum, remaining, rng, coefficient))


def _tree(x, t, y, leaf, depth, seed):
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(x), max(4, int(.8 * len(x))), replace=False)
    split, estimate = np.array_split(rows, 2)
    return _grow(x, t, y, split, estimate, max(leaf, t.shape[1] + 1), depth, rng, None)


class HonestForest:
    def __init__(self, n_estimators, min_samples_leaf, max_depth, n_jobs, random_state):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, T, y):
        if len(X) < 4 or self.n_estimators < 1 or self.min_samples_leaf < 1:
            raise ValueError("Supply at least four rows and positive forest and leaf sizes.")
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth must be nonnegative.")
        seeds = np.random.default_rng(self.random_state).integers(0, 2**32, self.n_estimators)
        trees = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_tree)(X, T, y, self.min_samples_leaf, self.max_depth, seed) for seed in seeds)
        self.trees_ = [tree for tree in trees if tree is not None]
        if not self.trees_:
            raise ValueError("No honest estimation subsample has full-rank treatment variation.")
        return self

    def predict(self, X):
        result = []
        for row in X:
            estimates = []
            for node in self.trees_:
                while isinstance(node, tuple):
                    feature, threshold, left, right = node
                    node = left if row[feature] <= threshold else right
                estimates.append(node)
            result.append(np.mean(estimates, axis=0))
        return np.asarray(result)
