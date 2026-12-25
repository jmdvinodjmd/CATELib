"""Pointwise percentile intervals for independent patient bootstrap refits.

Bootstrap principle: Efron (1979), https://doi.org/10.1214/aos/1176344552
Percentile intervals: Efron and Tibshirani (1993), An Introduction to the Bootstrap, ch. 13.
"""

import numpy as np
import pandas as pd


def bootstrap_intervals(draws, *, confidence=0.95):
    """Summarise (refits, patients) effects. Evaluation patients remain fixed."""
    draws = np.asarray(draws, float)
    if (
        draws.ndim != 2
        or len(draws) < 2
        or not np.isfinite(draws).all()
        or not 0 < confidence < 1
    ):
        raise ValueError("Use at least two finite refits and confidence in (0,1).")
    tail = (1 - confidence) / 2
    low, high = np.quantile(draws, [tail, 1 - tail], axis=0)
    return pd.DataFrame(dict(lower=low, upper=high))
