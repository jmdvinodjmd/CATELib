"""Refit stress tests. Related designs https://www.pywhy.org/dowhy/main/user_guide/effect_inference/refute.html

Negative controls: Lipsitch, Tchetgen Tchetgen and Cohen (2010),
https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/
Refits use sklearn.base.clone and CATELib training. DoWhy is a design reference.
"""

import numpy as np
from sklearn.base import clone


def refit_effects(
    model,
    data,
    evaluation_data,
    *,
    treatment,
    reference,
    method,
    repeats=1,
    fraction=0.8,
    random_state=0,
    negative_outcome=None,
    estimator=None,
    adjustment=None
):
    """Clone a named single-outcome learner and return (repeats, evaluation rows).

    Each placebo permutation moves entire action vectors together. An added
    independent noise feature is a stress test of the fitting algorithm.
    """
    from catelib.identification import identify

    r = getattr(model, "identification_", None)
    if r is None or r.strategy != "backdoor" or len(r.outcome) != 1:
        raise ValueError("Refits need a named backdoor fit with one outcome.")
    if method not in {
        "placebo",
        "negative_control",
        "random_common_cause",
        "bootstrap",
        "subsample",
        "estimator",
        "adjustment",
    }:
        raise ValueError("Unknown refit method.")
    if repeats < 1 or not 0 < fraction < 1:
        raise ValueError("Check repeats and subsampling fraction.")
    features = list(model.input_schema_)
    if method == "adjustment":
        if r.graph is None or adjustment is None:
            raise ValueError("Validate an alternative adjustment set against a DAG.")
        candidate = identify(
            r.graph,
            r.treatment,
            r.outcome,
            adjustment=adjustment,
            personalisation="adjustment",
        )
        if candidate.strategy != "backdoor":
            raise ValueError("Invalid adjustment set.")
        features = list(candidate.personalisation)
        if not features:
            raise ValueError(
                "A featureless fit needs a compatible population estimator."
            )
    y = r.outcome[0]
    if method == "negative_control":
        if negative_outcome not in data or negative_outcome in [
            *features,
            *r.treatment,
            *r.outcome,
        ]:
            raise ValueError(
                "Supply a separate negative-control outcome excluded from baseline features."
            )
        y = negative_outcome
    if method == "estimator" and estimator is None:
        raise ValueError("Supply a comparison estimator.")
    X = data[features].to_numpy(float)
    Xnew = evaluation_data[features].to_numpy(float)
    Y = data[[y]].to_numpy(float)
    T = data[list(r.treatment)].to_numpy(float)
    rng = np.random.default_rng(random_state)
    results = []
    for _ in range(repeats):
        rows = np.arange(len(X))
        x, xnew, t = X, Xnew, T
        if method == "placebo":
            t = rng.permutation(T)
        elif method == "random_common_cause":
            x = np.column_stack([X, rng.normal(size=len(X))])
            xnew = np.column_stack([Xnew, rng.normal(size=len(Xnew))])
        elif method == "bootstrap":
            rows = rng.choice(len(X), len(X), replace=True)
        elif method == "subsample":
            rows = rng.choice(len(X), int(len(X) * fraction), replace=False)
        trial = clone(estimator if method == "estimator" else model)
        trial.fit(x[rows], Y[rows], treatment=t[rows])
        prediction = trial.effect(xnew, treatment=treatment, reference=reference)
        results.append(np.asarray(prediction).reshape(len(Xnew)))
    return np.stack(results)


def placebo_test(model, data, evaluation_data, **kwargs):
    """Refit on permuted treatment vectors. This is a descriptive null check."""
    return refit_effects(model, data, evaluation_data, method="placebo", **kwargs)


def negative_control_test(model, data, evaluation_data, *, negative_outcome, **kwargs):
    """Fit a prespecified control outcome expected to be unaffected by treatment."""
    return refit_effects(
        model,
        data,
        evaluation_data,
        method="negative_control",
        negative_outcome=negative_outcome,
        **kwargs
    )
