"""Input checks for static learners and the experiment runner."""

import numpy as np


def validate_treatment(estimator, treatment, *, kinds=None):
    """Check an observed treatment matrix against the learner's capabilities."""
    treatment = np.asarray(treatment, dtype=float)
    if treatment.ndim == 1:
        treatment = treatment[:, None]
    if treatment.ndim != 2 or not treatment.size or not np.isfinite(treatment).all():
        raise ValueError("Treatment must be a finite (patients, components) matrix.")
    label = type(estimator).__name__
    limit = getattr(estimator, "max_treatments", None)
    if limit is not None and treatment.shape[1] > limit:
        raise ValueError(f"{label} supports at most {limit} treatment component(s).")
    supported = getattr(estimator, "supported_treatment_types", ("binary", "continuous"))
    if kinds is not None:
        if len(kinds) != treatment.shape[1] or any(kind not in supported for kind in kinds):
            raise ValueError(f"{label} supports {supported}; received treatment types {tuple(kinds)}.")
        binary = [i for i, kind in enumerate(kinds) if kind == "binary"]
    else:
        binary = list(range(treatment.shape[1])) if supported == ("binary",) else []
    if not np.isin(treatment[:, binary], (0, 1)).all():
        raise ValueError("Binary treatment columns must contain 0 or 1.")
    bounds = getattr(estimator, "dose_bounds", None)
    if bounds is not None and np.any((treatment < bounds[0]) | (treatment > bounds[1])):
        raise ValueError(f"{label} requires dose values in {bounds}.")
    return treatment
