"""CATELib R-learner. See https://doi.org/10.1093/biomet/asaa076."""

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .._effect import BinaryEffectEstimator
from catelib.identification import inputs


class RLearner(BinaryEffectEstimator):

    def __init__(self, outcome_model=None, effect_model=None, propensity_model=None,
                 cv=3, outcome_types=None, random_state=0):
        self.outcome_model = outcome_model
        self.effect_model = effect_model
        self.propensity_model = propensity_model
        self.cv = cv
        self.outcome_types = outcome_types
        self.random_state = random_state

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        X, y, T = self._fit_arrays(X, Y, treatment)
        t = T[:, 0].astype(int)
        if self.cv < 2 or min(t.sum(), len(t)-t.sum()) < self.cv:
            raise ValueError("Each training arm needs at least cv patients.")
        outcome = (GradientBoostingRegressor(random_state=self.random_state)
                   if self.outcome_model is None else clone(self.outcome_model))
        effect = (GradientBoostingRegressor(random_state=self.random_state)
                  if self.effect_model is None else clone(self.effect_model))
        propensity = LogisticRegression() if self.propensity_model is None else clone(self.propensity_model)
        folds = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        splits = list(folds.split(X, t))
        e = cross_val_predict(propensity, X, t, cv=splits, method="predict_proba")[:, 1]
        residual_t = t - e.clip(.01, .99)
        residual_y = y - cross_val_predict(outcome, X, y, cv=splits)
        self.model_ = effect.fit(X, residual_y / residual_t, sample_weight=residual_t**2)
        return self

    def _treated_effect(self, X):
        return self.model_.predict(X)
