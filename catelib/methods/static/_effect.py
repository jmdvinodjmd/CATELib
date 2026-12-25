"""Shared array conventions for adapters that estimate treatment contrasts."""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ._inputs import validate_treatment
from catelib.identification import inputs


class EffectEstimator(BaseEstimator):
    supports_outcome_prediction = False

    def _fit_arrays(self, X, Y, treatment):
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        T = validate_treatment(self, treatment)
        if X.ndim != 2 or not X.shape[1] or Y.shape != (len(X), 1) or len(T) != len(X):
            raise ValueError("Expected X=(patients, features), aligned T and one outcome.")
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("Covariates and outcome must be finite.")
        if self.outcome_types is not None and tuple(self.outcome_types) != ("continuous",):
            raise ValueError(f"{type(self).__name__} currently supports one continuous outcome.")
        if self.supported_treatment_types == ("binary",) and len(np.unique(T)) != 2:
            raise ValueError("The training set must contain both binary arms.")
        self.n_features_in_ = X.shape[1]
        self.n_treatments_ = T.shape[1]
        return X, Y[:, 0], T

    def _queries(self, X, treatment, reference):
        check_is_fitted(self, "model_")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("X must be finite and match the fitted covariate columns.")
        queries = []
        for action in (treatment, reference):
            action = np.asarray(action, dtype=float)
            if action.shape == (self.n_treatments_,):
                action = np.broadcast_to(action, (len(X), self.n_treatments_))
            if action.shape != (len(X), self.n_treatments_):
                raise ValueError("Use an intervention vector (K,) or patient-specific actions (n,K).")
            if len(X):
                validate_treatment(self, action)
            queries.append(action)
        return X, *queries


class BinaryEffectEstimator(EffectEstimator):
    supported_treatment_types = ("binary",)
    max_treatments = 1

    def effect(self, X=None, *, treatment, reference, data=None):
        X = inputs.query_features(self, X, data)
        X, treatment, reference = self._queries(X, treatment, reference)
        if not len(X) or not np.any(treatment != reference):
            return np.zeros((len(X), 1))
        contrast = np.asarray(self._treated_effect(X), dtype=float).reshape(len(X), 1)
        return (treatment - reference)*contrast
