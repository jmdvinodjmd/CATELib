"""Pairwise balance using fixed raw scales. See https://cran.r-project.org/package=cobalt.

Austin (2009), https://pubmed.ncbi.nlm.nih.gov/19757444/
CATELib implements the comparisons with NumPy and SciPy.
"""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def check_balance(features, groups, labels=None, weights=None):
    """Compare disjoint groups (boolean columns) by SMD, variance ratio and KS distance."""
    X = pd.DataFrame(features)
    masks = np.asarray(groups, bool)
    if (
        masks.ndim != 2
        or len(masks) != len(X)
        or not np.isfinite(X.to_numpy(float)).all()
    ):
        raise ValueError("Use finite features and aligned group membership columns.")
    if labels is None:
        labels = list(range(masks.shape[1]))
    if len(labels) != masks.shape[1]:
        raise ValueError("Supply one label per group.")
    samples = {"raw": np.ones(len(X))}
    if weights is not None:
        w = np.asarray(weights, float)
        if w.shape != (len(X),) or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Invalid weights.")
        samples["weighted"] = w
    rows = []
    for i, j in combinations(range(len(labels)), 2):
        a, b = masks[:, i], masks[:, j]
        if min(a.sum(), b.sum()) < 2 or (a & b).any():
            continue
        for name in X:
            values = X[name].to_numpy(float)
            scale = np.sqrt((values[a].var(ddof=1) + values[b].var(ddof=1)) / 2)
            levels, index = np.unique(values, return_inverse=True)
            for sample, w in samples.items():

                def stats(mask):
                    mass = w * mask
                    if not mass.sum():
                        return np.nan, np.nan, np.full(len(levels), np.nan)
                    mass = mass / mass.sum()
                    mean = mass @ values
                    return (
                        mean,
                        mass @ ((values - mean) ** 2),
                        np.cumsum(np.bincount(index.ravel(), weights=mass)),
                    )

                ma, va, ca = stats(a)
                mb, vb, cb = stats(b)
                with np.errstate(divide="ignore", invalid="ignore"):
                    smd = 0 if ma == mb else np.divide(ma - mb, scale)
                    ratio = np.divide(va, vb)
                rows.append(
                    (
                        labels[i],
                        labels[j],
                        name,
                        sample,
                        smd,
                        ratio,
                        np.max(np.abs(ca - cb)),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "first",
            "second",
            "feature",
            "sample",
            "smd",
            "variance_ratio",
            "ks_distance",
        ],
    )


def match_groups(features, treated, control, *, caliper=np.inf):
    """Nearest standardised control for each treated row, with replacement. Return positions."""
    x = np.asarray(features, float)
    a, b = np.asarray(treated, bool), np.asarray(control, bool)
    if (
        a.shape != (len(x),)
        or b.shape != a.shape
        or (a & b).any()
        or not a.any()
        or not b.any()
        or caliper < 0
    ):
        raise ValueError("Use two disjoint nonempty groups and a nonnegative caliper.")
    scale = x.std(0)
    x = x / np.where(scale > 0, scale, 1)
    d, k = cKDTree(x[b]).query(x[a])
    pairs = pd.DataFrame(
        dict(treated=np.flatnonzero(a), control=np.flatnonzero(b)[k], distance=d)
    )
    return pairs.loc[d <= caliper]
