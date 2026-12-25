"""Honest causal forest for randomized binary treatment.

See https://doi.org/10.1080/01621459.2017.1319839. Leaf effects use rows
held out from the treatment-effect heterogeneity splits.
"""
from ._honest_forest import HonestForest
from .._effect import BinaryEffectEstimator
from catelib.identification import inputs


class CausalForest(BinaryEffectEstimator):
    def __init__(self, n_estimators=100, min_samples_leaf=5, max_depth=None,
                 n_jobs=1, outcome_types=None, random_state=0):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.n_jobs = n_jobs
        self.outcome_types = outcome_types
        self.random_state = random_state

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        X, y, T = self._fit_arrays(X, Y, treatment)
        model = HonestForest(self.n_estimators, self.min_samples_leaf, self.max_depth,
                             self.n_jobs, self.random_state)
        self.model_ = model.fit(X, T, y)
        return self

    def _treated_effect(self, X):
        return self.model_.predict(X)
