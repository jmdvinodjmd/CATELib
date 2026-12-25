"""Stability of personalised decisions for fixed patients and feasible actions.

CATELib descriptive comparisons of predicted utilities across refits.
For population changes under restriction see Petersen et al.,
https://pmc.ncbi.nlm.nih.gov/articles/PMC4107929/
"""

import numpy as np
import pandas as pd


def recommendation_stability(
    scores, alternatives, *, maximize=True, feasible=None, tolerance=0
):
    """Compare action utilities (patients, actions) against repeated score matrices.

    Alternatives have shape (runs, patients, actions). Ties within tolerance of
    the best score count as agreement. Set maximize=False for costs.
    """
    base = np.asarray(scores, float)
    draws = np.asarray(alternatives, float)
    if draws.ndim == 2:
        draws = draws[None]
    if (
        base.ndim != 2
        or draws.ndim != 3
        or draws.shape[1:] != base.shape
        or not len(draws)
        or tolerance < 0
    ):
        raise ValueError("Supply aligned score matrices and nonnegative tolerance.")
    mask = np.ones_like(base, bool) if feasible is None else np.asarray(feasible, bool)
    if (
        mask.shape != base.shape
        or not mask.any(1).all()
        or not np.isfinite(base[mask]).all()
        or not np.isfinite(draws[:, mask]).all()
    ):
        raise ValueError(
            "Each patient needs finite scores for at least one feasible action."
        )
    sign = 1 if maximize else -1
    base = np.where(mask, sign * base, -np.inf)
    draws = np.where(mask, sign * draws, -np.inf)
    chosen = base.argmax(1)
    gaps = draws.max(2) - draws[:, np.arange(len(base)), chosen]
    return pd.DataFrame(
        dict(
            action_index=chosen,
            agreement=(gaps <= tolerance).mean(0),
            mean_predicted_loss=gaps.mean(0),
            tied=((base.max(1)[:, None] - base) <= tolerance).sum(1) > 1,
        )
    )


def trimming_sensitivity(effects, scores, thresholds):
    """Mean of fixed predictions on successively restricted evaluation populations."""
    effects = np.asarray(effects, float)
    scores = np.asarray(scores, float)
    if (
        effects.ndim != 1
        or scores.shape != effects.shape
        or not np.isfinite([effects, scores]).all()
    ):
        raise ValueError("Use aligned finite effects and support scores.")
    rows = []
    for cut in thresholds:
        keep = scores >= cut
        rows.append((cut, keep.sum(), effects[keep].mean() if keep.any() else np.nan))
    return pd.DataFrame(rows, columns=["minimum_support", "n", "mean_effect"])
