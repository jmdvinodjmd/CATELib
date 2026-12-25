"""Shared neural estimator behaviour; networks and losses belong to methods."""
from sklearn.base import BaseEstimator
from catelib.training import fit_estimator, predict_estimator
from catelib.identification import inputs


class NeuralEstimator(BaseEstimator):
    """Methods provide _build_network and optional loss hooks, not a fixed MLP."""

    supported_strategies = ("backdoor",)

    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        return fit_estimator(self, X, Y, treatment, validation_data)

    def predict(self, X=None, *, treatment, data=None):
        X = inputs.query_features(self, X, data)
        return predict_estimator(self, X, treatment)

    def effect(self, X=None, *, treatment, reference, data=None):
        X = inputs.query_features(self, X, data)
        return self.predict(X, treatment=treatment) - self.predict(X, treatment=reference)
