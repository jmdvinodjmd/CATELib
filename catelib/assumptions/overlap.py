"""Joint support and discrete-arm balancing weights.

Rosenbaum and Rubin (1983), https://doi.org/10.1093/biomet/70.1.41
Multiple treatments: Li and Li (2019), https://doi.org/10.1214/19-AOAS1282
Joint support motivation: https://arxiv.org/abs/2401.17385
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def overlap_weights(probabilities, observed_arm):
    """Generalised overlap weights for discrete arms (Li & Li, 2019).

    probabilities is a positive (n, arms) matrix, preferably out of fold.
    observed_arm gives the zero-based column for each patient's factual arm.
    Returns unnormalised weights targeting the overlap population.
    https://doi.org/10.1214/19-AOAS1282
    """
    p = np.asarray(probabilities, dtype=float)
    arm = np.asarray(observed_arm)
    if (
        p.ndim != 2
        or p.shape[1] < 2
        or not len(p)
        or not np.isfinite(p).all()
        or np.any(p <= 0)
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Provide positive arm probabilities summing to one per row.")
    if (
        arm.shape != (len(p),)
        or arm.dtype.kind not in "iu"
        or not np.array_equal(np.unique(arm), np.arange(p.shape[1]))
    ):
        raise ValueError(
            "Supply one integer column index per row and observe every arm."
        )
    relative = p.min(axis=1, keepdims=True) / p
    return relative[np.arange(len(p)), arm] / relative.sum(axis=1)


def _local_support(X, matches, neighbors, radius):
    """Count other patients within both the neighbour limit and distance radius."""
    if X.shape[1] == 0:
        return matches.sum(axis=0) - matches.astype(int)
    scale = X.std(axis=0)
    scaled = (X - X.mean(axis=0)) / np.where(scale > 0, scale, 1)
    tree = cKDTree(scaled)
    counts = np.zeros(matches.shape, dtype=int)
    for i, row in enumerate(scaled):
        distance, index = tree.query(row, k=min(neighbors + 1, len(X)))
        nearby = index[(index != i) & (distance <= radius)][:neighbors]
        counts[i] = matches[nearby].sum(axis=0)
    return counts


def propensity_scores(X, treatment, *, folds=5, random_state=0, estimator=None):
    """Out-of-fold probabilities for observed discrete action tuples, in sorted order."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    index = X.index if isinstance(X, pd.DataFrame) else None
    X = np.asarray(X, float)
    if X.ndim != 2:
        raise ValueError("Supply a 2D covariate matrix.")
    t = np.asarray(treatment, float)
    if t.ndim == 1:
        t = t[:, None]
    if t.ndim != 2 or len(X) != len(t) or not np.isfinite(t).all():
        raise ValueError("Use aligned discrete treatment rows.")
    arms, y, counts = np.unique(t, axis=0, return_inverse=True, return_counts=True)
    if len(arms) < 2 or counts.min() < 2 or folds < 2:
        raise ValueError(
            "Cross-fitting needs two or more arms with at least two observations each."
        )
    if not X.shape[1]:
        X = np.ones((len(t), 1))
    if estimator is None:
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    cv = StratifiedKFold(
        min(folds, int(counts.min())), shuffle=True, random_state=random_state
    )
    p = cross_val_predict(estimator, X, y.ravel(), cv=cv, method="predict_proba")
    return pd.DataFrame(p, index=index, columns=[tuple(row) for row in arms.tolist()])


def trim_overlap(probabilities, minimum):
    """Boolean inclusion mask for a new population with all arm scores >= minimum."""
    p = np.asarray(probabilities, float)
    if (
        p.ndim != 2
        or p.shape[1] < 2
        or not 0 <= minimum <= 1 / p.shape[1]
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Check arm probabilities and threshold.")
    return p.min(1) >= minimum


def feasible_actions(report, min_count=1):
    """Flag action windows meeting a chosen local evidence threshold per patient."""
    if min_count < 1:
        raise ValueError("Require a positive count.")
    return report.local_counts >= min_count
