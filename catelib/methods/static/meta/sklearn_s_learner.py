"""S-learner with a configurable sklearn regressor and joint feature transformer.

Added for Model A/B in "Causal AI for Personalised Treatments Needs a Holistic
Approach", Appendix B, https://openreview.net/forum?id=KPrzYB2IEj.
Specification: supplementary "Holistic approach - simulation.ipynb".
Raw
[X,T] features are the default; study-specific engineering is an explicit option.
No automatic validation split, scaling or tuning changes sklearn's fitted model.
"""
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted
from catelib.identification import inputs


class SklearnSLearner(BaseEstimator):
    """One sklearn regression model per outcome; interventions may be mixed.

    regressor accepts any cloneable sklearn-compatible regressor (including
    pipelines and neural-network regressors) implementing fit and predict.
    Pass an estimator instance with its parameters already configured; None
    selects LinearRegression. Each outcome gets an independent clone, leaving
    the supplied estimator unfitted. Nested parameters are also available via
    get_params/set_params, e.g. regressor__max_depth or, for a pipeline,
    regressor__forest__max_depth. This also supports external parameter search.

    feature_transformer, if supplied, receives concatenated [X,T] columns and
    must implement fit/transform. Preprocessing is fitted on training rows only.
    Predictions are raw regression means (no implicit probability clipping).
    Set randomness on the supplied regressor; random_state is retained for
    compatibility with the CATELib harness and does not override that regressor.

    Example::

        from sklearn.ensemble import RandomForestRegressor
        model = SklearnSLearner(
            regressor=RandomForestRegressor(n_estimators=100, random_state=42)
        )
        model.set_params(regressor__max_depth=5)
        model.fit(X, Y, treatment=T)
        effects = model.effect(X_test, treatment=[1, 0], reference=[0, 0])
    """
    def __init__(self, regressor=None, feature_transformer=None, outcome_types=None,
                 random_state=0):
        self.regressor = regressor
        self.feature_transformer = feature_transformer
        self.outcome_types = outcome_types
        self.random_state = random_state

    def _inputs(self, X, treatment):
        X, T = np.asarray(X, dtype=float), np.asarray(treatment, dtype=float)
        if X.ndim != 2:
            raise ValueError('X must have shape (patients, features).')
        if T.ndim == 1:
            T = np.broadcast_to(T, (len(X), len(T)))
        if T.ndim != 2 or len(T) != len(X) or T.shape[1] < 1:
            raise ValueError('Treatment must have shape (K,) or (patients,K).')
        if not np.isfinite(X).all() or not np.isfinite(T).all():
            raise ValueError('Covariates and treatments must be finite.')
        return X, T

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        X, T = self._inputs(X, treatment)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        if Y.ndim != 2 or len(Y) != len(X) or Y.shape[1] < 1 or np.isinf(Y).any():
            raise ValueError('Y must have shape (patients,outcomes), with optional NaNs.')
        self.n_features_in_, self.n_treatments_, self.n_outcomes_ = X.shape[1], T.shape[1], Y.shape[1]
        self.outcome_types_ = tuple(self.outcome_types or ('continuous',)*Y.shape[1])
        if len(self.outcome_types_) != Y.shape[1]:
            raise ValueError('Specify one outcome type per outcome.')
        Z = np.column_stack((X, T))
        self.feature_transformer_ = None
        if self.feature_transformer is not None:
            self.feature_transformer_ = clone(self.feature_transformer)
            Z = self.feature_transformer_.fit_transform(Z)
        template = LinearRegression() if self.regressor is None else self.regressor
        self.models_ = []
        for column in Y.T:
            observed = np.isfinite(column)
            if not observed.any():
                raise ValueError('Every outcome needs observed training labels.')
            model = clone(template)
            self.models_.append(model.fit(Z[observed], column[observed]))
        return self

    def predict(self, X=None, *, treatment, data=None):
        X = inputs.query_features(self, X, data)
        check_is_fitted(self, 'models_')
        X, T = self._inputs(X, treatment)
        if (X.shape[1], T.shape[1]) != (self.n_features_in_, self.n_treatments_):
            raise ValueError('Covariate/treatment dimensions differ from training.')
        Z = np.column_stack((X, T))
        if self.feature_transformer_ is not None:
            Z = self.feature_transformer_.transform(Z)
        return np.column_stack([model.predict(Z) for model in self.models_])

    def effect(self, X=None, *, treatment, reference, data=None):
        X = inputs.query_features(self, X, data)
        return self.predict(X, treatment=treatment) - self.predict(X, treatment=reference)
