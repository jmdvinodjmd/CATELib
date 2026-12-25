"""Evaluate conditional means and effects on a declared intervention grid.

PEHE and treatment effects: https://proceedings.mlr.press/v70/shalit17a.html
Joint intervention context: https://arxiv.org/abs/2502.08282
"""
import numpy as np
from itertools import combinations, product


def evaluate(model, dgp, X, interventions, reference, holdout_pattern=None, allow_unsupported=False):
    """Return per-intervention/outcome errors; test truth is used only here.

    Effects are relative to the same reference vector for every patient. These
    are squared CATE errors, not errors against sampled binary/noisy outcomes.
    """
    if not getattr(model, "supports_outcome_prediction", True):
        binary = [j for j, kind in enumerate(dgp.treatment_types) if kind == "binary"]
        reference_truth = dgp.mean(X, reference)
        rows = []
        for action in np.asarray(interventions):
            truth = dgp.mean(X, action) - reference_truth
            error = (model.effect(X, treatment=action, reference=reference) - truth)**2
            held_out = holdout_pattern is not None and np.array_equal(action[binary], holdout_pattern)
            for outcome, mse in enumerate(error.mean(axis=0)):
                rows.append(dict(intervention=action.tolist(), outcome=outcome,
                                 withheld_pattern=bool(held_out),
                                 is_reference=bool(np.array_equal(action, reference)),
                                 status="ok", reason="", mean_mse=None, cate_mse=float(mse)))
        return rows
    try:
        reference_prediction = model.predict(X, treatment=reference)
    except ValueError:
        if not allow_unsupported:
            raise
        reference_prediction = None
    reference_truth = dgp.mean(X, reference)
    rows = []
    binary = [j for j, kind in enumerate(dgp.treatment_types) if kind == 'binary']
    for intervention in np.asarray(interventions):
        error_message = ''
        try:
            prediction = model.predict(X, treatment=intervention)
        except ValueError as error:
            if not allow_unsupported:
                raise
            prediction = None
            error_message = str(error)
        truth = dgp.mean(X, intervention)
        error = prediction - truth if prediction is not None else None
        effect_error = ((prediction-reference_prediction)-(truth-reference_truth)
                        if prediction is not None and reference_prediction is not None else None)
        withheld = holdout_pattern is not None and np.array_equal(intervention[binary], holdout_pattern)
        for j in range(truth.shape[1]):
            rows.append(dict(intervention=intervention.tolist(), outcome=j,
                             withheld_pattern=bool(withheld),
                             is_reference=bool(np.array_equal(intervention, reference)),
                             status='ok' if effect_error is not None else 'unsupported',
                             reason=error_message or ('Unsupported reference arm' if reference_prediction is None else ''),
                             mean_mse=float(np.mean(error[:, j] ** 2)) if error is not None else None,
                             cate_mse=float(np.mean(effect_error[:, j] ** 2)) if effect_error is not None else None))
    return rows


def evaluate_interactions(model, dgp, X, reference, active_levels):
    """Second-order finite-difference effects; other components stay at reference.

    For binary treatments this is the pair interaction contrast. For continuous
    doses this is a finite dose contrast, NOT a cross-partial derivative.
    """
    rows = []
    for a, b in combinations(range(len(reference)), 2):
        estimated, truth = 0, 0
        for first, second in product((0, 1), repeat=2):
            intervention = np.array(reference, dtype=float).copy()
            if first:
                intervention[a] = active_levels[a]
            if second:
                intervention[b] = active_levels[b]
            sign = (-1)**(2-first-second)
            value = (model.predict(X, treatment=intervention)
                     if getattr(model, "supports_outcome_prediction", True)
                     else model.effect(X, treatment=intervention, reference=reference))
            estimated = estimated + sign*value
            truth = truth + sign*dgp.mean(X, intervention)
        for j in range(truth.shape[1]):
            rows.append(dict(component_a=a, component_b=b, outcome=j,
                             interaction_mse=float(np.mean((estimated[:, j]-truth[:, j])**2))))
    return rows


def evaluate_policy(model, dgp, X, interventions, utility_weights, treatment_costs=None):
    """Oracle regret over the supplied finite feasible intervention set only."""
    weights = np.asarray(utility_weights, float)
    if weights.shape != (len(dgp.outcome_types),):
        raise ValueError('One utility weight per outcome is required.')
    costs = np.zeros(len(dgp.treatment_types)) if treatment_costs is None else np.asarray(treatment_costs, float)
    if costs.shape != (len(dgp.treatment_types),):
        raise ValueError('One treatment cost per component is required.')
    if getattr(model, "supports_outcome_prediction", True):
        values = [model.predict(X, treatment=t) for t in interventions]
    else:
        values = [model.effect(X, treatment=t, reference=interventions[0]) for t in interventions]
    predicted = np.column_stack([value @ weights - t @ costs
                                 for value, t in zip(values, interventions)])
    truth = np.column_stack([dgp.mean(X, t) @ weights - t @ costs for t in interventions])
    choice = predicted.argmax(1)
    value = truth[np.arange(len(X)), choice]
    return dict(policy_value=float(value.mean()), oracle_value=float(truth.max(1).mean()),
                policy_regret=float((truth.max(1)-value).mean()), candidate_count=len(interventions))


def cate_mse(estimated, truth):
    """Mean squared effect error (Mahajan et al. 2024, Eq. 5)."""
    from catelib.metrics.factual import mean_squared_error
    return mean_squared_error(truth, estimated)


def cate_rmse(estimated, truth):
    """Root mean squared effect error (root-PEHE)."""
    return float(np.sqrt(cate_mse(estimated, truth)))


def average_effect_error(estimated, truth):
    """Absolute mean-effect error for one contrast/outcome (ATE or ATT rows)."""
    from catelib.metrics.factual import _aligned
    estimated, truth = _aligned(estimated, truth, vector=True)
    return float(abs(np.mean(estimated - truth)))


def relative_excess_error(error, oracle_error):
    """Mahajan et al. (2024), §5.1 normalized PEHE when both inputs are PEHE."""
    if not np.isfinite([error, oracle_error]).all() or oracle_error <= 0 or error < 0:
        raise ValueError("Errors must be finite and the oracle error strictly positive.")
    return float(error / oracle_error - 1)


def experimental_att_error(estimated_on_treated, treated_outcomes, control_outcomes):
    """ATT error against a trial contrast (Machlanski et al. 2026, Eq. A3–A4).

    Supply outcomes from the comparable treated and randomized control groups,
    with effect estimates aligned to the treated group.
    """
    from catelib.metrics.factual import _aligned
    estimated, treated = _aligned(estimated_on_treated, treated_outcomes, vector=True)
    control, = _aligned(control_outcomes, vector=True)
    return float(abs(estimated.mean() - (treated.mean() - control.mean())))
