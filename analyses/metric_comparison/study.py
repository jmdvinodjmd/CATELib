"""Compare validation rankings on one small CATELib simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor

from catelib.data import Dataset, split_data
from catelib.datasets.composite import CompositeDGP
from catelib.methods.sklearn_s_learner import SklearnSLearner
from catelib.metrics import decisions, effects, factual, selection
from catelib.progress import progress
from catelib.results import digest, file_hash, source_identity, write_json

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "metric_comparison"
N_PATIENTS = 800
SEEDS = (0, 1, 2, 3, 4)


def candidates(seed):
    """Fixed candidate pool shared by every metric."""
    return {
        "Linear S": SklearnSLearner(Ridge()),
        "Quadratic S": SklearnSLearner(Ridge(), PolynomialFeatures(2, include_bias=False)),
        "Tree S": SklearnSLearner(DecisionTreeRegressor(max_depth=3, min_samples_leaf=15,
                                                       random_state=seed)),
        "Boosted S": SklearnSLearner(GradientBoostingRegressor(n_estimators=45, max_depth=2,
                                                             random_state=seed)),
    }


def simulation(n, seed):
    mechanism = CompositeDGP(treatment_types=("binary",), outcome_types=("continuous",),
                             feature_blocks=(2, 1), noise_sd=.5, confounding=1.5)
    # Fix the response and assignment mechanisms while sampling fresh patients.
    X, treatment, y, _ = mechanism.sample(n, sample_seed=seed + 1)
    return Dataset(X, y, treatment, mechanism.treatment_types, mechanism.outcome_types, mechanism)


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
    # Q variants use the same observations and nuisances as their loss counterparts.
    proxies["Centred IPW"] = selection.weighted_pseudo_outcome(yv - marginal, tv, e)
    return yv, tv, e, marginal, (mu0, mu1), proxies


def validation_scores(model, validation, shared):
    """Return raw scores and preference directions for this candidate."""
    Xv, _, T = validation
    y, t, e, marginal, (mu0, mu1), proxies = shared
    tau = model.effect(Xv, treatment=[1], reference=[0])[:, 0]
    prediction = model.predict(Xv, treatment=T)[:, 0]
    action = (tau > 0).astype(int)
    low = {
        "Factual MSE": factual.mean_squared_error(y, prediction),
        "Factual MAE": factual.mean_absolute_error(y, prediction),
        "IPW factual MSE": selection.ipw_factual_loss(y, prediction, t, e),
        "R-loss": selection.residual_loss(tau, y, t, marginal, e),
        "U-risk": selection.residual_loss(tau, y, t, marginal, e, kind="u"),
        "IPW R-risk": selection.residual_loss(tau, y, t, marginal, e, kind="ipw_r"),
        "Influence": selection.influence_loss(tau, y, t, e, mu0, mu1),
        "Influence trim": selection.influence_loss(tau, y, t, e, mu0, mu1, trim=.1),
        "Q IPW": selection.q_score(tau, proxies["IPW"]),
        "Q DR": selection.q_score(tau, proxies["DR T"]),
        "Q centred IPW": selection.q_score(tau, proxies["Centred IPW"]),
    }
    for name, proxy in proxies.items():
        if name != "Centred IPW":
            low[name] = selection.proxy_loss(tau, proxy)
    for name in ("Match", "Plug-in S", "Plug-in T"):
        low[f"{name} ATE error"] = selection.proxy_loss(tau, proxies[name], loss="ate")
    high = {
        "R-score": selection.r_score(tau, y, t, marginal, e),
        "Value IPW": decisions.observed_policy_value(y, t, action, np.where(action, e, 1-e)),
        "Value DR": decisions.policy_dr_gain(action, proxies["DR T"]),
        "Value DR clip": decisions.policy_dr_gain(action, proxies["DR clip T"]),
    }
    for name in ("DR S", "DR T", "TMLE S", "TMLE T"):
        low[f"Calibration {name}"] = selection.calibration_error(tau, proxies[name])
        high[f"Qini {name}"] = decisions.qini_score(tau, proxies[name], variant="benchmark")
    return {**{name: (value, "min") for name, value in low.items()},
            **{name: (value, "max") for name, value in high.items()}}


def test_scores(model, data, test):
    X = data.X[test]
    tau = model.effect(X, treatment=[1], reference=[0])[:, 0]
    mu0 = data.truth.mean(X, [0])[:, 0]
    mu1 = data.truth.mean(X, [1])[:, 0]
    chosen = np.where(tau > 0, mu1, mu0)
    return {
        "test_pehe": effects.cate_rmse(tau, mu1 - mu0),
        "test_ate_error": effects.average_effect_error(tau, mu1 - mu0),
        "test_policy_value": decisions.oracle_policy_value(chosen),
        "test_policy_regret": decisions.policy_regret(chosen, np.maximum(mu0, mu1)),
    }


def run_folder(output, n, seeds):
    """Name a run by its configuration, code and relevant package versions."""
    key = digest({"n": n, "seeds": seeds, "source": source_identity(),
                  "study": file_hash(__file__),
                  "versions": [np.__version__, pd.__version__, scipy.__version__, sklearn.__version__]})[:16]
    return Path(output) / key


def save_replication(folder, seed, data, splits, models):
    """Fit each candidate once and save its scores for every validation metric."""
    path = folder / f"seed_{seed}.json"
    if path.is_file():
        return
    train = data.subset(splits["train"])
    validation = data.subset(splits["validation"])
    shared = validation_inputs(train, validation, seed)
    rows = []
    for name, model in models.items():
        model.fit(*train[:2], treatment=train[2])
        scores = validation_scores(model, validation, shared)
        oracle = test_scores(model, data, splits["test"])
        rows.extend(dict(seed=seed, method=name, metric=metric, score=score,
                         direction=direction, **oracle)
                    for metric, (score, direction) in scores.items())
    write_json(path, rows)


def report(folder, seeds):
    """Compare validation rankings and the test performance of their winners."""
    import matplotlib.pyplot as plt

    rows = [row for seed in seeds for row in json.loads((folder / f"seed_{seed}.json").read_text())]
    scores = pd.DataFrame(rows)
    scores["loss"] = scores["score"].where(scores["direction"].eq("min"), -scores["score"])
    scores["rank"] = scores.groupby(["seed", "metric"])["loss"].rank(method="average")
    candidates_table = scores.drop_duplicates(["seed", "method"])
    best = candidates_table.groupby("seed")["test_pehe"].min()
    winners = scores.sort_values(["loss", "method"]).groupby(["seed", "metric"]).head(1).copy()
    winners["excess_test_pehe"] = winners["test_pehe"] - winners["seed"].map(best)
    winners["selected_best_pehe"] = np.isclose(winners["excess_test_pehe"], 0, rtol=0, atol=1e-12)
    summary = winners.groupby("metric").agg(
        mean_excess_test_pehe=("excess_test_pehe", "mean"),
        mean_test_pehe=("test_pehe", "mean"),
        best_pehe_rate=("selected_best_pehe", "mean"),
        mean_test_policy_regret=("test_policy_regret", "mean"),
        replications=("seed", "size"),
    ).sort_values("mean_excess_test_pehe")
    scores.to_csv(folder / "candidate_scores.csv", index=False)
    winners.to_csv(folder / "selected_models.csv", index=False)
    summary.to_csv(folder / "metric_summary.csv")

    shown = ["Factual MSE", "Match", "Plug-in S", "Plug-in T", "R-loss", "IPW",
             "DR T", "TMLE T", "Calibration DR T", "Q DR", "Value DR", "Qini DR T"]
    ranks = scores.pivot_table(index="metric", columns="method", values="rank").loc[shown]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(10, 5.7),
                                     gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
    heatmap = left.imshow(ranks, aspect="auto", cmap="Blues_r", vmin=1, vmax=len(ranks.columns))
    left.set_xticks(range(len(ranks.columns)), ranks.columns, rotation=25, ha="right")
    left.set_yticks(range(len(shown)), shown)
    for row, rank in enumerate(ranks.to_numpy()):
        for col, value in enumerate(rank):
            left.text(col, row, f"{value:.1f}", ha="center", va="center",
                      color="white" if value < 2 else "black")
    fig.colorbar(heatmap, ax=left, label="Mean validation rank (1 = best)", shrink=.85)
    right.barh(range(len(shown)), summary.loc[shown, "mean_excess_test_pehe"], color="tab:blue")
    right.set_xlabel("Mean excess test root-PEHE")
    fig.savefig(folder / "metric_comparison.png", dpi=160)
    fig.savefig(folder / "metric_comparison.pdf")
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=N_PATIENTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-only", type=Path, metavar="RUN_FOLDER")
    args = parser.parse_args()
    seeds = tuple(dict.fromkeys(args.seeds))
    if args.report_only is not None:
        folder = args.report_only
        seeds = json.loads((folder / "settings.json").read_text())["seeds"]
    else:
        folder = run_folder(args.output, args.n, seeds)
        write_json(folder / "settings.json", {"n": args.n, "seeds": seeds})
        for index, seed in enumerate(seeds, start=1):
            if not (folder / f"seed_{seed}.json").is_file():
                data = simulation(args.n, seed)
                splits = split_data(data, seed=seed + 100)
                save_replication(folder, seed, data, splits, candidates(seed))
            progress("Metric comparison", index, len(seeds), f"seed={seed}")
    summary = report(folder, seeds)
    print(summary.head(8).to_string())
    print(f"Results: {folder}")


if __name__ == "__main__":
    main()
