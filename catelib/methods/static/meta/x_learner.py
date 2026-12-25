"""CATELib X-learner. See https://doi.org/10.1073/pnas.1804597116."""

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .._effect import BinaryEffectEstimator
from catelib.identification import inputs


class XLearner(BinaryEffectEstimator):

    def __init__(self, outcome_model=None, effect_model=None, propensity_model=None,
                 outcome_types=None, random_state=0):
        self.outcome_model = outcome_model
        self.effect_model = effect_model
        self.propensity_model = propensity_model
        self.outcome_types = outcome_types
        self.random_state = random_state

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        X, y, T = self._fit_arrays(X, Y, treatment)
        outcome = (GradientBoostingRegressor(random_state=self.random_state)
                   if self.outcome_model is None else clone(self.outcome_model))
        effect = None if self.effect_model is None else clone(self.effect_model)
        propensity = LogisticRegression() if self.propensity_model is None else clone(self.propensity_model)
        treated = T[:, 0] == 1
        mu0 = clone(outcome).fit(X[~treated], y[~treated])
        mu1 = clone(outcome).fit(X[treated], y[treated])
        tau0 = clone(outcome if effect is None else effect).fit(
            X[~treated], mu1.predict(X[~treated]) - y[~treated])
        tau1 = clone(outcome if effect is None else effect).fit(
            X[treated], y[treated] - mu0.predict(X[treated]))
        self.model_ = tau0, tau1, propensity.fit(X, treated)
        return self

    def _treated_effect(self, X):
        tau0, tau1, propensity = self.model_
        e = propensity.predict_proba(X)[:, 1]
        return e * tau0.predict(X) + (1 - e) * tau1.predict(X)
