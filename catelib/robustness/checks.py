"""Optional robustness checks on a fitted static learner."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from .refutation import refit_effects
from .uncertainty import bootstrap_intervals
from .stability import recommendation_stability, trimming_sensitivity
from .sensitivity import sensitivity_bounds


@dataclass
class RobustnessReport:
    """Summary and reusable evaluation predictions. Each draw is one row."""

    effects: pd.Series
    summary: pd.DataFrame
    draws: dict
    intervals: pd.DataFrame | None
    sensitivity: pd.DataFrame | None
    trimming: pd.DataFrame | None
    recommendations: dict


def check_robustness(
    model,
    data,
    evaluation_data,
    *,
    treatment,
    reference,
    checks=("placebo", "subsample"),
    repeats=10,
    fraction=0.8,
    confidence=0.95,
    random_state=0,
    negative_outcome=None,
    estimators=None,
    adjustment_sets=None,
    max_bias=None,
    support_scores=None,
    thresholds=None,
    maximize=True,
    tolerance=0,
):
    """Run requested checks for one named outcome on a fixed evaluation cohort.

    Compare treatment to reference in fitted action order. Explicit checks
    control training cost. See docs/api/robustness.md for required arguments.
    """
    r = getattr(model, "identification_", None)
    if (
        r is None
        or len(r.outcome) != 1
        or r.strategy != "backdoor"
        or not len(evaluation_data)
    ):
        raise ValueError(
            "Supply a fitted named single-outcome learner and evaluation patients."
        )
    checks = [checks] if isinstance(checks, str) else list(checks)
    repeated = {"placebo", "random_common_cause", "bootstrap", "subsample"}
    allowed = repeated | {
        "negative_control",
        "estimators",
        "adjustment",
        "sensitivity",
        "trimming",
    }
    if not checks or set(checks) - allowed or len(set(checks)) != len(checks):
        raise ValueError(f"Select distinct checks from {sorted(allowed)}.")
    for key, param in [
        ("negative_control", negative_outcome),
        ("sensitivity", max_bias),
        ("trimming", support_scores),
        ("trimming", thresholds),
    ]:
        if key in checks and param is None:
            raise ValueError(f"Missing settings for {key}.")
    if ("estimators" in checks and not estimators) or (
        "adjustment" in checks and not adjustment_sets
    ):
        raise ValueError("Supply named comparison estimators or adjustment sets.")
    if "bootstrap" in checks and (repeats < 2 or not 0 < confidence < 1):
        raise ValueError(
            "Bootstrap needs at least two repeats and confidence in (0,1)."
        )
    if isinstance(support_scores, pd.Series) and not evaluation_data.index.equals(
        support_scores.index
    ):
        raise ValueError("Align support scores to evaluation patients.")
    if isinstance(max_bias, pd.Series) and not evaluation_data.index.equals(
        max_bias.index
    ):
        raise ValueError("Align bias budgets to evaluation patients.")
    index = evaluation_data.index
    pred = model.effect(data=evaluation_data, treatment=treatment, reference=reference)
    base = pd.Series(np.asarray(pred).reshape(len(index)), index=index, name="effect")
    if not np.isfinite(base).all():
        raise ValueError("Nonfinite fitted effects.")
    draws = {}
    recommendations = {}
    bounds = intervals = trimming = None
    rows = []
    for check in checks:
        if check == "sensitivity":
            bounds = sensitivity_bounds(base, max_bias).set_axis(index)
            continue
        if check == "trimming":
            trimming = trimming_sensitivity(base, support_scores, thresholds)
            continue
        if check == "estimators":
            variants = {
                f"estimator/{name}": dict(method="estimator", estimator=value)
                for name, value in estimators.items()
            }
        elif check == "adjustment":
            variants = {
                f"adjustment/{name}": dict(method="adjustment", adjustment=value)
                for name, value in adjustment_sets.items()
            }
        else:
            variants = {check: dict(method=check, negative_outcome=negative_outcome)}
        for name, settings in variants.items():
            values = refit_effects(
                model,
                data,
                evaluation_data,
                treatment=treatment,
                reference=reference,
                repeats=repeats if check in repeated else 1,
                fraction=fraction,
                random_state=random_state,
                **settings,
            )
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite effects for {name}.")
            draws[name] = values
            null = check in ("placebo", "negative_control")
            row = dict(
                check=name,
                refits=len(values),
                mean_effect=values.mean(),
                comparison="zero" if null else "original",
                mean_absolute_difference=np.abs(
                    values - (0 if null else base.to_numpy())
                ).mean(),
            )
            if not null:
                # Compare the two actions by using the reference as utility zero.
                original = np.column_stack([np.zeros(len(base)), base])
                trials = np.stack([np.zeros_like(values), values], axis=-1)
                stability = recommendation_stability(
                    original, trials, maximize=maximize, tolerance=tolerance
                )
                recommendations[name] = stability.set_axis(index)
                row["agreement"] = stability.agreement.mean()
            if check == "bootstrap":
                intervals = bootstrap_intervals(values, confidence=confidence).set_axis(
                    index
                )
            rows.append(row)
    return RobustnessReport(
        base, pd.DataFrame(rows), draws, intervals, bounds, trimming, recommendations
    )
