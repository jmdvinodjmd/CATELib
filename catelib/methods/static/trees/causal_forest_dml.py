"""Cross-fitted honest forest on residualized outcomes and treatment features.

See https://doi.org/10.1093/ectj/utx013 for the orthogonalization step.
"""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from .._effect import EffectEstimator
from ._honest_forest import HonestForest
from catelib.identification import inputs


class CausalForestDML(EffectEstimator):
    def __init__(self, model_y="auto", model_t="auto", treatment_featurizer=None,
                 discrete_treatment=False, cv=2, n_estimators=100, min_samples_leaf=5,
                 max_depth=None, n_jobs=1, outcome_types=None, random_state=0):
        self.model_y = model_y
        self.model_t = model_t
        self.treatment_featurizer = treatment_featurizer
        self.discrete_treatment = discrete_treatment
        self.cv = cv
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.n_jobs = n_jobs
        self.outcome_types = outcome_types
        self.random_state = random_state

    @property
    def supported_treatment_types(self):
        return ("binary",) if self.discrete_treatment else ("binary", "continuous")

    @property
    def max_treatments(self):
        return 1 if self.discrete_treatment else None

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        X, y, T = self._fit_arrays(X, Y, treatment)
        if self.discrete_treatment and self.treatment_featurizer is not None:
            raise ValueError("A treatment featurizer requires numeric treatment mode.")
        self.featurizer_ = (None if self.treatment_featurizer is None else
                            clone(self.treatment_featurizer).fit(T))
        basis = self._transform(T)
        # A polynomial basis can contain an intercept and duplicate binary powers.
        centered = basis - basis.mean(axis=0)
        self.active_basis_ = []
        for column in range(centered.shape[1]):
            proposed = [*self.active_basis_, column]
            if np.linalg.matrix_rank(centered[:, proposed]) == len(proposed):
                self.active_basis_.append(column)
        if not self.active_basis_:
            raise ValueError("The treatment basis must vary.")
        basis = basis[:, self.active_basis_]

        default = RandomForestRegressor(n_estimators=40, min_samples_leaf=5,
                                        random_state=self.random_state)
        if self.discrete_treatment:
            labels = T[:, 0].astype(int)
            cv = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
            if np.bincount(labels).min() < self.cv:
                raise ValueError("Each treatment arm needs at least cv patients.")
            splits = list(cv.split(X, labels))
            propensity = LogisticRegression() if self.model_t == "auto" else self.model_t
            t_pred = cross_val_predict(propensity, X, labels, cv=splits, method="predict_proba")[:, 1:2]
        else:
            cv = KFold(self.cv, shuffle=True, random_state=self.random_state)
            splits = list(cv.split(X))
            model_t = default if self.model_t == "auto" else self.model_t
            target = basis[:, 0] if basis.shape[1] == 1 else basis
            t_pred = cross_val_predict(model_t, X, target, cv=splits).reshape(basis.shape)
        model_y = default if self.model_y == "auto" else self.model_y
        y_residual = y - cross_val_predict(model_y, X, y, cv=splits)
        self.model_ = HonestForest(self.n_estimators, self.min_samples_leaf, self.max_depth,
                                   self.n_jobs, self.random_state).fit(X, basis - t_pred, y_residual)
        return self

    def _transform(self, treatment):
        return treatment if self.featurizer_ is None else self.featurizer_.transform(treatment)

    def effect(self, X=None, *, treatment, reference, data=None):
        X = inputs.query_features(self, X, data)
        X, treatment, reference = self._queries(X, treatment, reference)
        if not len(X):
            return np.empty((0, 1))
        contrast = (self._transform(treatment) - self._transform(reference))[:, self.active_basis_]
        return np.sum(self.model_.predict(X) * contrast, axis=1, keepdims=True)
