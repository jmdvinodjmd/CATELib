"""Missingness screens and explicit remedies. See https://pmc.ncbi.nlm.nih.gov/articles/PMC9082798/.

Multiple imputation: Rubin (1987), https://doi.org/10.1002/9780470316696
Posterior draws use scikit-learn's IterativeImputer:
https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html
"""

import numpy as np
import pandas as pd


def check_missingness(data):
    """Compare observed features between rows missing and retaining each variable."""
    x = data.replace([np.inf, -np.inf], np.nan)
    rows = []
    for target in x:
        missing = x[target].isna()
        if not missing.any():
            continue
        for predictor in x.columns.drop(target):
            rows.append(
                (
                    target,
                    predictor,
                    missing.sum(),
                    x.loc[missing, predictor].mean(),
                    x.loc[~missing, predictor].mean(),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "missing_variable",
            "predictor",
            "n_missing",
            "mean_if_missing",
            "mean_if_observed",
        ],
    )


def multiple_imputation(train, *, evaluation=None, draws=5, random_state=0):
    """Posterior iterative imputation of continuous columns. Yield (train, evaluation) pairs."""
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer

    if draws < 2 or train.isna().all().any():
        raise ValueError("Need multiple draws and observations for every column.")
    for seed in range(random_state, random_state + draws):
        imputer = IterativeImputer(sample_posterior=True, random_state=seed)
        imputer.fit(train)

        def transform(frame):
            if frame is None:
                return None
            return pd.DataFrame(
                imputer.transform(frame), columns=train.columns, index=frame.index
            )

        yield transform(train), transform(evaluation)


def observation_weights(features, observed, *, folds=5, random_state=0):
    """Inverse observation weights under conditional missing at random. Missing rows get zero."""
    from .overlap import propensity_scores

    observed = np.asarray(observed)
    if observed.ndim != 1 or not np.isin(observed, [0, 1]).all():
        raise ValueError("Expected a binary observed indicator.")
    p = propensity_scores(
        features, observed, folds=folds, random_state=random_state
    ).to_numpy()[:, 1]
    if (p <= 0).any():
        raise ValueError("Observation positivity failed.")
    return observed.astype(float) / p
