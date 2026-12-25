"""Measurement error checks and corrections for continuous measurements.

Regression calibration: https://pubmed.ncbi.nlm.nih.gov/9094918/
SIMEX: Cook and Stefanski (1994), https://doi.org/10.2307/2290994
"""

import numpy as np
from sklearn.linear_model import LinearRegression


def measurement_check(measured, reference):
    """Paired bias, RMSE and correlation against a validation measurement."""
    x, y = np.asarray(measured, float), np.asarray(reference, float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not np.isfinite([x, y]).all():
        raise ValueError("Supply paired finite measurements.")
    return dict(
        bias=(x - y).mean(),
        rmse=np.sqrt(np.mean((x - y) ** 2)),
        correlation=np.corrcoef(x, y)[0, 1],
    )


def regression_calibration(validation_features, reference):
    """Fit E[true measurement | proxy, covariates] on validation rows. Apply with predict."""
    return LinearRegression().fit(validation_features, reference)


def simex(
    measured, estimate, error_sd, *, levels=(0.5, 1, 1.5, 2), repeats=30, random_state=0
):
    """SIMEX for additive independent Gaussian error. estimate(x) returns one scalar.
    Cook & Stefanski (1994), https://doi.org/10.2307/2290994.
    """
    x = np.asarray(measured, float)
    if error_sd <= 0 or repeats < 1 or min(levels) <= 0 or len(set(levels)) < 2:
        raise ValueError("Check SIMEX settings.")
    rng = np.random.default_rng(random_state)
    estimates = [estimate(x.copy())]
    for level in levels:
        estimates.append(
            np.mean(
                [
                    estimate(x + rng.normal(0, error_sd * np.sqrt(level), size=x.shape))
                    for _ in range(repeats)
                ]
            )
        )
    curve = np.polynomial.Polynomial.fit([0, *levels], estimates, 2)
    return dict(
        original=estimates[0],
        corrected=curve(-1),
        levels=[0, *levels],
        estimates=estimates,
    )
