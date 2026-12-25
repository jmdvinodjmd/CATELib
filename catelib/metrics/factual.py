"""Losses for observed outcomes. All losses are lower-is-better.

Brier (1950), Verification of Forecasts Expressed in Terms of Probability.
Scoring rules: Gneiting and Raftery (2007), https://doi.org/10.1198/016214506000001437
"""

import numpy as np


def _aligned(*arrays, vector=False):
    values = tuple(np.asarray(a, dtype=float) for a in arrays)
    shape = values[0].shape
    if not shape or not values[0].size or any(a.shape != shape for a in values):
        raise ValueError("Inputs must have identical, nonempty shapes.")
    if vector and len(shape) != 1:
        raise ValueError("Provide a one-dimensional array for each input.")
    if any(not np.isfinite(a).all() for a in values):
        raise ValueError("Inputs must be finite.")
    return values


def mean_squared_error(observed, predicted):
    """Factual MSE (mu-risk) when scored at the observed action."""
    observed, predicted = _aligned(observed, predicted)
    return float(np.mean((observed - predicted)**2))


def mean_absolute_error(observed, predicted):
    observed, predicted = _aligned(observed, predicted)
    return float(np.mean(np.abs(observed - predicted)))


def _binary_predictions(observed, probability):
    observed, probability = _aligned(observed, probability)
    if not np.isin(observed, [0, 1]).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Expected binary outcomes and probabilities in [0, 1].")
    return observed, probability


def brier_score(observed, probability):
    """Mean squared probability error for binary outcomes."""
    return mean_squared_error(*_binary_predictions(observed, probability))


def binary_log_loss(observed, probability):
    """Binary negative log likelihood, clipping at machine epsilon."""
    observed, probability = _binary_predictions(observed, probability)
    eps = np.finfo(float).eps
    p = np.clip(probability, eps, 1 - eps)
    return float(-np.mean(np.where(observed == 1, np.log(p), np.log1p(-p))))
