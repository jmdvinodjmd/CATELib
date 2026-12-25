"""Sensitivity to unmeasured confounding. See docs/api/robustness.md.

Marginal sensitivity model: Tan (2006), https://doi.org/10.1198/016214506000000023
The additive bias budget is a separate analyst-specified scenario.
"""

import numpy as np
import pandas as pd


def sensitivity_bounds(effects, max_bias):
    """Pointwise CATE envelope under an absolute bias budget for the contrast.

    max_bias is in outcome units. The tipping point is the smallest absolute
    bias allowing a zero effect, ignoring estimation error.
    """
    effects = np.asarray(effects, float)
    if effects.ndim == 2 and effects.shape[1] == 1:
        effects = effects[:, 0]
    bias = np.broadcast_to(np.asarray(max_bias, float), effects.shape)
    if effects.ndim != 1 or not np.isfinite([effects, bias]).all() or (bias < 0).any():
        raise ValueError(
            "Supply finite single-outcome effects and nonnegative bias budgets."
        )
    return pd.DataFrame(
        dict(
            effect=effects,
            lower=effects - bias,
            upper=effects + bias,
            tipping_bias=np.abs(effects),
            includes_zero=np.abs(effects) <= bias,
        )
    )


def marginal_sensitivity_bounds(outcome, treated, *, gamma, strata=None):
    """Empirical binary marginal sensitivity model bounds within discrete strata.

    Bound the true vs observed treatment odds ratio between 1/gamma and gamma.
    Optimise normalised arm weights by allocating excess mass to outcome tails.
    See Oprescu et al. (2023) https://proceedings.mlr.press/v202/oprescu23a.html
    for the conditional sensitivity model. This is a stratified plug-in estimate.
    """
    y, t = np.asarray(outcome, float), np.asarray(treated)
    if (
        y.ndim != 1
        or not len(y)
        or y.shape != t.shape
        or not np.isfinite(y).all()
        or not np.isin(t, [0, 1]).all()
        or not np.isfinite(gamma)
        or gamma < 1
    ):
        raise ValueError("Use paired outcomes, binary treatments and gamma >= 1.")
    groups = np.zeros(len(t), int) if strata is None else np.asarray(strata)
    if groups.shape != t.shape or pd.isna(groups).any():
        raise ValueError("Use one complete stratum label per patient.")
    rows = []
    for group in pd.unique(groups):
        idx = groups == group
        if len(np.unique(t[idx])) < 2:
            raise ValueError(f"Missing arm in stratum {group}.")
        intervals = []
        for arm in [0, 1]:
            values = np.sort(y[idx & (t == arm)])
            p = len(values) / idx.sum()
            lo = p + (1 - p) / gamma
            hi = p + (1 - p) * gamma
            # A fraction 1/(1+gamma) at hi makes the mean weight exactly one.
            fraction = np.clip(len(values) / (1 + gamma) - np.arange(len(values)), 0, 1)
            w = lo + (hi - lo) * fraction
            intervals.append(
                (values.mean(), np.mean(values * w), np.mean(values * w[::-1]))
            )
        control, active = intervals
        rows.append(
            (
                group,
                idx.sum(),
                active[0] - control[0],
                active[1] - control[2],
                active[2] - control[1],
            )
        )
    return pd.DataFrame(rows, columns=["stratum", "n", "effect", "lower", "upper"])
