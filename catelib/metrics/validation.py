"""Held-out calibration and ranking for a contrast with identified DR scores.

Yadlowsky et al., Evaluating Treatment Prioritization Rules via Rank-Weighted
Average Treatment Effects, https://doi.org/10.1080/01621459.2024.2393466.
Inputs must refer to independent evaluation patients. Fit the prioritization
rule and nuisances separately, or follow an inference design appropriate to
how the scores were obtained.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from .factual import _aligned


def grouped_calibration(predicted_effect, dr_scores, *, n_groups=4,
                        reference_scores=None, confidence=.95):
    """Compare predicted effects and estimated effects within quantile groups.

    Pass finite, aligned one-dimensional predictions and doubly robust scores.
    Supply separate reference scores to fix quantile boundaries before
    evaluation. Otherwise the intervals condition on the observed grouping.
    Returns one row per populated group, with pointwise t intervals around the
    mean DR score under independent sampling. Singleton groups have no interval.
    """
    predicted, scores = _aligned(predicted_effect, dr_scores, vector=True)
    if not isinstance(n_groups, (int, np.integer)) or n_groups < 1 or not 0 < confidence < 1:
        raise ValueError("Use a positive number of groups and confidence in (0, 1).")
    reference = predicted if reference_scores is None else reference_scores
    reference, = _aligned(reference, vector=True)
    cuts = np.unique(np.quantile(reference, np.arange(1, n_groups) / n_groups))
    groups = np.searchsorted(cuts, predicted, side="right")
    rows = []
    for group in np.unique(groups):
        mask = groups == group
        values = scores[mask]
        count = len(values)
        mean = values.mean()
        se = values.std(ddof=1) / np.sqrt(count) if count > 1 else np.nan
        width = t.ppf((1 + confidence) / 2, count - 1) * se
        rows.append(dict(group=int(group + 1), n=count, predicted_effect=predicted[mask].mean(),
                         estimated_effect=mean, standard_error=se,
                         ci_low=mean - width, ci_high=mean + width))
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class TargetingResult:
    """TOC curve, AUTOC, and optional asymptotic confidence interval."""
    curve: pd.DataFrame
    autoc: float
    standard_error: float | None
    confidence_interval: tuple[float, float] | None


def _toc(priority, scores):
    order = np.argsort(-priority, kind="stable")
    priority, scores = priority[order], scores[order]
    breaks = np.r_[0, np.flatnonzero(priority[1:] != priority[:-1]) + 1, len(priority)]
    counts = np.diff(breaks)
    # Give ties equal weight, as if randomly ordered within their score block.
    means = np.add.reduceat(scores, breaks[:-1]) / counts
    return np.cumsum(np.repeat(means - scores.mean(), counts)) / np.arange(1, len(scores) + 1)


def targeting_curve(predicted_effect, dr_scores, *, comparison=None, confidence=.95,
                    n_resamples=500, random_state=0):
    """Estimate TOC and AUTOC using held-out scores for a fixed contrast.

    TOC at fraction q is the estimated effect in the top q minus the overall
    estimated effect. AUTOC averages the empirical TOC over ranks 1 through n.
    With comparison, return the difference versus a second ranking and use
    identical half-samples for both estimates. A positive difference favours
    predicted_effect. Set n_resamples=0 to omit inference. Otherwise the
    interval uses half-sample resampling without replacement (RATE, Section 3).
    Independent rows and adequate overlap are required. Small samples,
    especially the highest-ranked fractions, may yield unstable estimates.
    """
    priority, scores = _aligned(predicted_effect, dr_scores, vector=True)
    if comparison is not None:
        comparison, = _aligned(comparison, vector=True)
        _aligned(priority, comparison, vector=True)
    n = len(scores)
    if (n < 2 or not 0 < confidence < 1
            or not isinstance(n_resamples, (int, np.integer))
            or n_resamples < 0 or n_resamples == 1):
        raise ValueError("Use at least two rows, valid confidence, and zero or at least two resamples.")
    toc = _toc(priority, scores)
    if comparison is not None:
        toc -= _toc(comparison, scores)
    autoc = float(toc.mean())
    curve = pd.DataFrame(dict(fraction=np.arange(1, n + 1) / n, toc=toc))
    if not n_resamples:
        return TargetingResult(curve, autoc, None, None)
    if n < 4:
        raise ValueError("Half-sample inference requires at least four rows.")
    rng = np.random.default_rng(random_state)
    estimates = []
    for _ in range(n_resamples):
        rows = rng.choice(n, n // 2, replace=False)
        value = _toc(priority[rows], scores[rows]).mean()
        if comparison is not None:
            value -= _toc(comparison[rows], scores[rows]).mean()
        estimates.append(value)
    se = float(np.std(estimates, ddof=1) * np.sqrt((n // 2) / (n - n // 2)))
    width = norm.ppf((1 + confidence) / 2) * se
    return TargetingResult(curve, autoc, se, (autoc - width, autoc + width))
