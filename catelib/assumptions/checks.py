"""Optional design checks for static interventions. See docs/api/diagnostics.md.

Positivity background: Petersen et al., https://pmc.ncbi.nlm.nih.gov/articles/PMC4107929/
Joint exposures: Antonelli and Zigler, https://arxiv.org/abs/2401.17385
The local action-window screen is a CATELib heuristic.
"""

from dataclasses import dataclass
from .balance import check_balance
from .overlap import _local_support, propensity_scores
from .graph import check_dag
from .missingness import check_missingness

import numpy as np
import pandas as pd


from ..identification import identify
from ..identification.graph import names


@dataclass
class AssumptionReport:
    """Empirical screens and questions for the analyst. No global pass/fail."""

    identification: object
    missing: pd.DataFrame
    support: pd.DataFrame
    local_counts: pd.DataFrame
    balance: pd.DataFrame
    common_support_fraction: float
    recommendations: list[str]
    review: dict[str, str]
    graph_tests: pd.DataFrame | None = None
    propensity: pd.DataFrame | None = None
    missingness_tests: pd.DataFrame | None = None
    dose_correlations: pd.DataFrame | None = None


def check_assumptions(
    data,
    *,
    actions,
    treatment_types,
    treatment=None,
    outcome=None,
    dag=None,
    identification=None,
    adjustment=None,
    personalisation="all",
    baseline=None,
    dose_tolerance=None,
    neighbors=50,
    radius=np.inf,
    min_count=1,
    weights=None,
    checks="basic",
    random_state=0,
    permutations=499,
):
    """Inspect a training DataFrame before estimating a static causal contrast.

    Supply a DAG and column names, a reusable identification result, or explicit
    adjustment and baseline columns. Actions have shape (queries, treatments).
    Give a positive tolerance per continuous treatment in a dictionary by name.
    radius is Euclidean distance in standardised baseline features. Counts exclude
    the index patient. The local screen is descriptive, not a positivity test.

    Returns an AssumptionReport. Nonfinite rows are counted and excluded from
    numerical summaries only. Neither fitting nor data modification occurs.
    """
    optional = {"graph", "propensity", "missingness"}
    requested = (
        optional
        if checks == "all"
        else set() if checks == "basic" else set(names(checks))
    )
    if requested - optional:
        raise ValueError(f"Unknown checks: {requested - optional}")
    if not data.columns.is_unique:
        raise ValueError("Use unique column names.")
    if identification is not None:
        if (
            any(x is not None for x in (dag, treatment, outcome, adjustment, baseline))
            or personalisation != "all"
        ):
            raise ValueError("Use identification alone without conflicting roles.")
    elif dag is not None:
        identification = identify(
            dag,
            treatment,
            outcome,
            adjustment=adjustment,
            personalisation=personalisation,
            baseline=baseline,
        )
    if identification is not None:
        t, y = identification.treatment, identification.outcome
        features = tuple(
            dict.fromkeys(
                identification.personalisation + (identification.adjustment or ())
            )
        )
    else:
        t, y = names(treatment), names(outcome)
        if adjustment is None or not t or not y:
            raise ValueError(
                "Supply a graph, identification, or explicit roles including adjustment."
            )
        controls = names(adjustment)
        if personalisation == "all":
            v = (
                names(baseline)
                if baseline is not None
                else tuple(n for n in data if n not in t + y)
            )
        else:
            v = controls if personalisation == "adjustment" else names(personalisation)
        features = tuple(dict.fromkeys(v + controls))
    columns = names(t + y + features)
    if set(columns) - set(data):
        raise ValueError(f"Missing columns: {set(columns)-set(data)}")
    kinds = tuple(treatment_types)
    if len(kinds) != len(t) or set(kinds) - {"binary", "continuous"}:
        raise ValueError(
            "Declare each treatment as binary or continuous in action order."
        )
    actions = np.asarray(actions, dtype=float)
    if (
        actions.ndim != 2
        or actions.shape[1] != len(t)
        or not len(actions)
        or not np.isfinite(actions).all()
        or len(np.unique(actions, axis=0)) != len(actions)
    ):
        raise ValueError("Supply distinct finite action vectors, one row per action.")
    if (
        any(not isinstance(k, int) or k < 1 for k in (neighbors, min_count))
        or not radius > 0
        or min_count > neighbors
    ):
        raise ValueError(
            "Choose positive neighbors, radius and min_count <= neighbors."
        )
    widths = dose_tolerance or {}
    continuous = {n for n, k in zip(t, kinds) if k == "continuous"}
    if set(widths) != continuous or any(
        not np.isfinite(w) or w <= 0 for w in widths.values()
    ):
        raise ValueError(
            "Specify a positive dose_tolerance for each continuous column."
        )
    values = data.loc[:, list(columns)].to_numpy(dtype=float, na_value=np.nan)
    invalid = ~np.isfinite(values)
    valid = ~invalid.any(axis=1)
    missing = pd.DataFrame({"nonfinite": invalid.sum(0)}, index=columns)
    notes = []
    if identification is not None and identification.strategy != "backdoor":
        notes.append(
            "No verified backdoor design. Review identification before interpreting support."
        )
    if not valid.all():
        notes.append(
            f"Review missingness and selection. Summaries exclude {(~valid).sum()} incomplete rows."
        )
    if valid.sum() < 2:
        raise ValueError(
            "At least two complete patients are needed for neighbourhood comparisons."
        )
    T = values[valid, : len(t)]
    X = values[valid, len(t) + len(y) :]
    matches = np.ones((len(T), len(actions)), dtype=bool)
    for j, name in enumerate(t):
        if (
            name not in continuous
            and not np.isin(np.r_[T[:, j], actions[:, j]], [0, 1]).all()
        ):
            raise ValueError(f"{name} must be binary.")
        matches &= np.abs(T[:, j, None] - actions[:, j]) <= widths.get(name, 0)
    labels = [tuple(row.tolist()) for row in actions]
    counts = _local_support(X, matches, neighbors, radius)
    local = pd.DataFrame(counts, index=data.index[valid], columns=labels)
    support = pd.DataFrame(
        {
            "action": labels,
            "observed_near_action": matches.sum(0),
            "local_fraction": (counts >= min_count).mean(0),
        }
    )
    common = float((counts >= min_count).all(1).mean())
    if not matches.any(0).all():
        notes.append(
            "An action window is empty. Review feasibility, collect data or redefine the contrast."
        )
    if common < 1:
        notes.append(
            "Inspect sparse neighbourhoods and vary distance and dose tolerances. Restriction changes the population."
        )
    if (matches.sum(1) > 1).any():
        notes.append(
            "Overlapping action windows share patients. Narrow windows before comparing those groups."
        )
    w = None
    if weights is not None:
        if isinstance(weights, pd.Series) and not weights.index.equals(data.index):
            raise ValueError("Align weights with the data index.")
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(data),) or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Supply finite nonnegative weights aligned with all rows.")
        w = w[valid]
        support["effective_n"] = [
            w[m].sum() ** 2 / (w[m] @ w[m]) if w[m].sum() else 0 for m in matches.T
        ]
        notes.append(
            "Compare effective and raw counts. Review extreme weights and the target population."
        )
    balance = check_balance(pd.DataFrame(X, columns=features), matches, labels, w)
    tests = probabilities = missing_tests = None
    if (
        "graph" in requested
        and identification is not None
        and identification.graph is not None
    ):
        tests = check_dag(
            data,
            identification.graph,
            permutations=permutations,
            random_state=random_state,
        )
        if tests.rejected.any():
            notes.append(
                "Review contradicted graph implications, timing and residual model specification."
            )
    elif "graph" in requested:
        notes.append("Graph tests unavailable without a DAG.")
    if "propensity" in requested:
        binary = [j for j, k in enumerate(kinds) if k == "binary"]
        arm_counts = (
            np.unique(T[:, binary], axis=0, return_counts=True)[1] if binary else []
        )
        if len(arm_counts) > 1 and min(arm_counts) < 2:
            notes.append(
                "A discrete arm has only one patient. Out-of-fold propensity estimation is unavailable."
            )
        elif len(arm_counts) > 1:
            probabilities = propensity_scores(
                X, T[:, binary], random_state=random_state
            )
            probabilities.index = data.index[valid]
            if continuous:
                notes.append(
                    "Propensities cover the discrete components only. Inspect joint dose support too."
                )
        else:
            notes.append(
                "Discrete propensity fitting requires two observed discrete arms."
            )
    if "missingness" in requested:
        missing_tests = check_missingness(data.loc[:, list(columns)])
    correlations = []
    for j, n in enumerate(t):
        if n not in continuous:
            continue
        for k, feature in enumerate(features):
            for label, weight in [("raw", None), ("weighted", w)]:
                if label == "weighted" and (w is None or not w.sum()):
                    continue
                x = X[:, k] - np.average(X[:, k], weights=weight)
                d = T[:, j] - np.average(T[:, j], weights=weight)
                denom = np.sqrt(
                    np.average(x * x, weights=weight)
                    * np.average(d * d, weights=weight)
                )
                correlations.append(
                    (
                        n,
                        feature,
                        label,
                        np.average(x * d, weights=weight) / denom if denom else np.nan,
                    )
                )
    dose = pd.DataFrame(
        correlations, columns=["dose", "feature", "sample", "correlation"]
    )
    if len(balance):
        notes.append(
            "Inspect standardised differences. Recheck balance after weighting or matching."
        )
    review = {
        "Consistency": "Are action versions, timing, dose units and outcome horizons defined consistently?",
        "Exchangeability": "Which common causes could be absent or mismeasured? Consider negative controls and sensitivity analysis.",
        "Interference": "Could one patient’s treatment change another patient’s outcome?",
        "Selection": "Could participation, measurement or follow-up depend on treatment or outcome?",
    }
    return AssumptionReport(
        identification,
        missing,
        support,
        local,
        balance,
        common,
        notes,
        review,
        tests,
        probabilities,
        missing_tests,
        dose,
    )
