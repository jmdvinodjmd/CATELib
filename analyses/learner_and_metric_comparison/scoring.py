"""Shared scoring for the learner and metric comparison notebook and command line.

The binary selection criteria use the benchmark conventions documented in
docs/metrics.md, including Mahajan et al. (ICLR 2024),
https://arxiv.org/html/2211.01939. This module fits only shared nuisance models.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from catelib.methods.static.meta.sklearn_s_learner import SklearnSLearner
from catelib.metrics import decisions, effects, factual, selection
from catelib.results import file_hash, load_model, write_json


def validation_inputs(train, validation, seed):
    """Fit shared nuisances using training rows alone."""
    X, y, t = train
    Xv, yv, tv = validation
    y, t, yv, tv = y[:, 0], t[:, 0], yv[:, 0], tv[:, 0]
    base, target = train_test_split(np.arange(len(X)), test_size=.25,
                                   stratify=t, random_state=seed)
    propensity = LogisticRegression().fit(X[base], t[base])
    e = propensity.predict_proba(Xv)[:, 1]
    e_target = propensity.predict_proba(X[target])[:, 1]
    # One common clipping rule for the fluctuation fit and its evaluation.
    ep_target = np.clip(e_target, .1, .9)
    clever = (t[target] - ep_target) / (ep_target * (1 - ep_target))
    outcome = GradientBoostingRegressor(n_estimators=35, max_depth=2, random_state=seed)
    marginal = outcome.fit(X[base], y[base]).predict(Xv)
    s_model = SklearnSLearner(Ridge(), PolynomialFeatures(2, include_bias=False))
    s_model.fit(X[base], y[base], treatment=t[base, None])
    arm_models = []
    for arm in (0, 1):
        rows = base[t[base] == arm]
        arm_model = make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge())
        arm_models.append(arm_model.fit(X[rows], y[rows]))

    means = {
        "S": (s_model.predict(Xv, treatment=[0])[:, 0],
              s_model.predict(Xv, treatment=[1])[:, 0],
              s_model.predict(X[target], treatment=t[target, None])[:, 0]),
        "T": (arm_models[0].predict(Xv), arm_models[1].predict(Xv),
              np.where(t[target] == 1, arm_models[1].predict(X[target]),
                       arm_models[0].predict(X[target]))),
    }
    proxies = {"IPW": selection.weighted_pseudo_outcome(yv, tv, e),
               "IPW clip": selection.weighted_pseudo_outcome(yv, tv, e, clip=.1),
               "Match": selection.matching_pseudo_outcome(Xv, yv, tv)}
    for family, (mu0, mu1, factual_target) in means.items():
        proxies[f"Plug-in {family}"] = selection.plugin_effect(mu0, mu1)
        proxies[f"DR {family}"] = selection.weighted_pseudo_outcome(yv, tv, e, mu0=mu0, mu1=mu1)
        proxies[f"DR clip {family}"] = selection.weighted_pseudo_outcome(
            yv, tv, e, mu0=mu0, mu1=mu1, clip=.1)
        for method in ("ipw", "dr"):
            for adjustment in ("switch", "cab"):
                proxies[f"{method.upper()} {adjustment} {family}"] = selection.adaptive_pseudo_outcome(
                    yv, tv, e, mu0, mu1, method=method, adjustment=adjustment)
        fluctuation = Ridge(alpha=1).fit(X[target], (y[target] - factual_target)/clever,
                                        sample_weight=clever**2).predict(Xv)
        proxies[f"TMLE {family}"] = selection.targeted_effect(
            mu0, mu1, np.clip(e, .1, .9), fluctuation)
    mu0, mu1, _ = means["T"]
    proxies["X"] = selection.x_pseudo_outcome(yv, tv, mu0, mu1)
    proxies["Location IPW"] = selection.weighted_pseudo_outcome(yv - y[base].mean(), tv, e)
    # Q variants use the same observations and nuisances as their loss counterparts.
    proxies["Centred IPW"] = selection.weighted_pseudo_outcome(yv - marginal, tv, e)
    return yv, tv, e, marginal, (mu0, mu1), proxies


def validation_scores(model, validation, shared):
    """Return raw scores and preference directions for this candidate."""
    Xv, _, T = validation
    y, t, e, marginal, (mu0, mu1), proxies = shared
    tau = model.effect(Xv, treatment=[1], reference=[0])[:, 0]
    action = (tau > 0).astype(int)
    low = {
        "R-loss": selection.residual_loss(tau, y, t, marginal, e),
        "U-risk": selection.residual_loss(tau, y, t, marginal, e, kind="u"),
        "IPW R-risk": selection.residual_loss(tau, y, t, marginal, e, kind="ipw_r"),
        "Influence": selection.influence_loss(tau, y, t, e, mu0, mu1),
        "Influence trim": selection.influence_loss(tau, y, t, e, mu0, mu1, trim=.1),
        "Q IPW": selection.q_score(tau, proxies["IPW"]),
        "Q DR": selection.q_score(tau, proxies["DR T"]),
        "Q centred IPW": selection.q_score(tau, proxies["Centred IPW"]),
        "Q location IPW": selection.q_score(tau, proxies["Location IPW"]),
    }
    if getattr(model, "supports_outcome_prediction", True):
        prediction = model.predict(Xv, treatment=T)[:, 0]
        low["IPW factual MSE"] = selection.ipw_factual_loss(y, prediction, t, e)
    low["Q approximate MSE"] = selection.q_approximate_mse(low["Q DR"], proxies["Plug-in T"])
    for name, proxy in proxies.items():
        if name not in {"Centred IPW", "Location IPW"}:
            low[name] = selection.proxy_loss(tau, proxy)
    for name in ("Match", "Plug-in S", "Plug-in T"):
        low[f"{name} RMSE"] = selection.proxy_loss(tau, proxies[name], loss="rmse")
        low[f"{name} ATE error"] = selection.proxy_loss(tau, proxies[name], loss="ate")
    high = {
        "R-score": selection.r_score(tau, y, t, marginal, e),
        "Value IPW": decisions.observed_policy_value(y, t, action, np.where(action, e, 1-e)),
        "Value AIPW": decisions.observed_policy_value(
            y, t, action, np.where(action, e, 1-e), mean_at_policy=np.where(action, mu1, mu0)),
        "Value DR": decisions.policy_dr_gain(action, proxies["DR T"]),
        "Value DR clip": decisions.policy_dr_gain(action, proxies["DR clip T"]),
    }
    for name in ("DR S", "DR T", "TMLE S", "TMLE T"):
        low[f"Calibration {name}"] = selection.calibration_error(tau, proxies[name])
        high[f"Qini {name}"] = decisions.qini_score(tau, proxies[name], variant="benchmark")
    return {**{name: (value, "min") for name, value in low.items()},
            **{name: (value, "max") for name, value in high.items()}}


def factual_scores(y, prediction, outcome_type):
    """Score observed outcomes using the same rows for every eligible model."""
    scores = {
        "Factual MSE": (factual.mean_squared_error(y, prediction), "min"),
        "Factual MAE": (factual.mean_absolute_error(y, prediction), "min"),
    }
    if outcome_type == "binary":
        scores["Brier score"] = factual.brier_score(y, prediction), "min"
        scores["Binary log loss"] = factual.binary_log_loss(y, prediction), "min"
    return scores


def test_scores(saved_arrays, test, treatment_types, outcome_type, *, randomized=False):
    """Evaluate test predictions against simulation truth on the declared grid."""
    _, y, t = test
    actions = saved_arrays["interventions"]
    reference = saved_arrays["reference"]
    reference_index = np.flatnonzero((actions == reference).all(axis=1))[0]
    grid = [np.flatnonzero((actions == action).all(axis=1))[0]
            for action in saved_arrays["policy_interventions"]]
    contrasts = [index for index in grid if index != reference_index]
    truth = saved_arrays["truth"][:, :, 0]
    means = saved_arrays["prediction"][:, :, 0]
    estimate = (saved_arrays["effect"][:, :, 0] if "effect" in saved_arrays
                else means - means[reference_index])
    true_effect = truth - truth[reference_index]
    has_means = np.isfinite(means[[reference_index, *grid]]).all()
    choice = estimate[grid].argmax(axis=0)
    oracle = truth[grid].argmax(axis=0)
    chosen_values = truth[grid][choice, np.arange(len(y))]
    optimal_values = truth[grid].max(axis=0)
    scores = {
        "Root-PEHE": (effects.cate_rmse(estimate[contrasts], true_effect[contrasts]), "min"),
        "CATE MSE": (effects.cate_mse(estimate[contrasts], true_effect[contrasts]), "min"),
        "CATE MAE": (factual.mean_absolute_error(true_effect[contrasts], estimate[contrasts]), "min"),
        "ATE error": (np.mean([effects.average_effect_error(estimate[index], true_effect[index])
                               for index in contrasts]), "min"),
        "Policy value": (decisions.oracle_policy_value(chosen_values), "max"),
        "Policy regret": (decisions.policy_regret(chosen_values, optimal_values), "min"),
        "Policy mismatch": (decisions.decision_mismatch(choice, oracle), "min"),
    }
    if has_means:
        indices = sorted({reference_index, *grid})
        scores["Conditional mean MSE"] = factual.mean_squared_error(truth[indices], means[indices]), "min"
    if np.isfinite(saved_arrays["factual"]).all():
        scores.update(factual_scores(y[:, 0], saved_arrays["factual"][:, 0], outcome_type))
    if outcome_type == "binary":
        scores["Policy risk"] = decisions.policy_risk(scores["Policy value"][0]), "min"
    if treatment_types == ("binary",):
        treated = t[:, 0] == 1
        if treated.any():
            index = contrasts[0]
            scores["ATT error"] = effects.average_effect_error(
                estimate[index, treated], true_effect[index, treated]), "min"
            if randomized and (~treated).any():
                scores["Experimental ATT error"] = effects.experimental_att_error(
                    estimate[index, treated], y[treated, 0], y[~treated, 0]), "min"
    if len(treatment_types) > 1:
        from itertools import combinations
        active = saved_arrays["policy_interventions"].max(axis=0)
        errors = []
        for first, second in combinations(range(len(reference)), 2):
            interaction = 0
            for columns, sign in [((), 1), ((first,), -1), ((second,), -1), ((first, second), 1)]:
                action = reference.copy()
                action[list(columns)] = active[list(columns)]
                index = np.flatnonzero((actions == action).all(axis=1))[0]
                interaction += sign * (estimate[index] - true_effect[index])
            errors.append(np.mean(interaction**2))
        scores["Interaction MSE"] = np.mean(errors), "min"
    return scores


def score_run(folder, validation, test, data, shared_binary=None, *, randomized=False):
    """Score a saved learner without refitting and cache the resulting rows."""
    folder = Path(folder)
    output = folder / f"comparison_scores_{file_hash(__file__)[:12]}.json"
    if output.is_file():
        return json.loads(output.read_text())
    saved = json.loads((folder / "evaluation_metrics.json").read_text())
    model = load_model(folder / "evaluation_model.joblib")
    if model is None:
        raise ValueError(f"Could not open saved learner at {folder}")
    X, y, t = validation
    outcome_type = data.outcome_types[0]
    validation_metrics = {}
    if getattr(model, "supports_outcome_prediction", True):
        prediction = model.predict(X, treatment=t)[:, 0]
        validation_metrics = factual_scores(y[:, 0], prediction, outcome_type)
    if shared_binary is not None:
        validation_metrics.update(validation_scores(model, validation, shared_binary))
    with np.load(folder / "evaluation_predictions.npz") as arrays:
        if not np.array_equal(arrays["X_test"], test[0]):
            raise ValueError(f"Saved test patients differ from the scoring data at {folder}")
        test_metrics = test_scores(arrays, test, data.treatment_types, outcome_type,
                                   randomized=randomized)
    rows = [
        dict(scenario=saved["scenario"], seed=saved["seed"], method=saved["method"],
             split=split, metric=metric, score=value, direction=direction)
        for split, scores in [("validation", validation_metrics), ("test", test_metrics)]
        for metric, (value, direction) in scores.items()
    ]
    write_json(output, rows)
    return rows


def ranked_scores(scores):
    """Rank comparable rows and evaluate each validation winner on the test set."""
    scores = scores.copy()
    group = ["scenario", "seed", "split", "metric"]
    scores["loss"] = scores["score"].where(scores["direction"].eq("min"), -scores["score"])
    scores["rank"] = scores.groupby(group)["loss"].rank(method="min")
    scores["eligible_learners"] = scores.groupby(group)["score"].transform("size")
    keys = ["scenario", "seed", "method"]
    test = scores.loc[scores["split"].eq("test")].pivot(index=keys, columns="metric", values="score")
    test = test[["Root-PEHE", "Policy regret"]].rename(columns={
        "Root-PEHE": "test_root_pehe", "Policy regret": "test_policy_regret"})
    test["best_test_root_pehe"] = test.groupby(["scenario", "seed"])["test_root_pehe"].transform("min")
    validation = scores.loc[scores["split"].eq("validation")].join(test, on=keys)
    winners = validation.loc[validation["rank"].eq(1)].copy()
    winners["excess_test_root_pehe"] = winners["test_root_pehe"] - winners["best_test_root_pehe"]
    positive = winners["best_test_root_pehe"] > 0
    winners.loc[positive, "normalized_pehe"] = [
        effects.relative_excess_error(value, best)
        for value, best in zip(winners.loc[positive, "test_root_pehe"],
                               winners.loc[positive, "best_test_root_pehe"])
    ]
    return scores.drop(columns="loss"), winners.drop(columns="loss")


def binary_test_scores(train, test, *, assignment_probability):
    """Construct evaluation DR scores using training-only arm regressions."""
    X, y, t = train
    X_test, y_test, t_test = test
    means = []
    for arm in (0, 1):
        rows = t[:, 0] == arm
        regression = make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge())
        means.append(regression.fit(X[rows], y[rows, 0]).predict(X_test))
    propensity = np.broadcast_to(assignment_probability, len(X_test))
    return selection.weighted_pseudo_outcome(
        y_test[:, 0], t_test[:, 0], propensity, mu0=means[0], mu1=means[1])


def saved_binary_effect(folder, X_test):
    """Read effect predictions at 1 versus 0 for the given test patients."""
    with np.load(Path(folder) / "evaluation_predictions.npz") as arrays:
        if not np.array_equal(arrays["X_test"], X_test):
            raise ValueError("The saved predictions and test rows do not match.")
        actions = arrays["interventions"][:, 0]
        control, treated = (np.flatnonzero(actions == arm)[0] for arm in (0, 1))
        predictions = arrays["effect"] if "effect" in arrays else arrays["prediction"]
        return predictions[treated, :, 0] - predictions[control, :, 0]
