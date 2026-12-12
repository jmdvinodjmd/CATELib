"""Compare CATELib learners and metrics on small static simulations."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge

from catelib.data import split_data
from catelib.datasets import composite
from catelib.methods.static._inputs import validate_treatment
from catelib.metrics.validation import grouped_calibration, targeting_curve
from catelib.plotting import report_results
from catelib.results import digest, file_hash, source_identity, write_json
from catelib.run import METHODS, make_estimator, run

from .figures import binary_diagnostic_figures, plot_comparison_panels
from .scoring import (
    binary_test_scores, ranked_scores, saved_binary_effect, score_run, validation_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "learner_and_metric_comparison"
TWO_STAGE_HYPER = {"hyper-ra", "hyper-dr"}
BINARY_NEURAL = {"drcfr-plus", "snet-plus", "hyper-s", "hyper-t",
                 "hyper-tarnet", "hyper-mitnet", "hyper-snet"}
SETTINGS = {
    "single-binary": {"treatment_types": ["binary"], "confounding": 0.0},
    "joint-dose": {"treatment_types": ["continuous", "continuous"], "confounding": 1.0},
    "mixed": {"treatment_types": ["binary", "continuous"], "confounding": 1.0},
}


def prepare(scenario, *, n=240, seeds=(0,), methods=None, trials=2, checkpoint=None, output=OUTPUT):
    """Return shared run arguments, settings and reasons for excluded learners."""
    methods = list(METHODS if methods is None else dict.fromkeys(methods))
    seeds = tuple(dict.fromkeys(seeds))
    if not methods or not seeds or n < 20 or trials < 0:
        raise ValueError("Provide methods, seeds, at least 20 patients and a nonnegative trial count.")
    config = json.loads(Path(__file__).with_name("settings.json").read_text())
    spaces = config["tuning"]
    data = composite(n=n, data_seed=0, outcome_types=("continuous",), **SETTINGS[scenario])
    versions, skipped, jobs = {}, {}, {}
    for name in methods:
        params = dict(config.get("parameters", {}).get(name, {}))
        training = dict(config.get("training", {}).get(name, {}))
        if name in ("causal-forest", "causal-forest-dml"):
            params["n_estimators"] = 24
        if name == "causal-forest-dml":
            params["discrete_treatment"] = scenario == "single-binary"
        if name in BINARY_NEURAL:
            training.update(max_epochs=20, patience=5)
        if name in TWO_STAGE_HYPER:
            params.update(nuisance_epochs=15, effect_model=Ridge())
        if name == "dc-net":
            training.update(max_epochs=15, patience=5)
        if name == "sklearn-s":
            params["regressor"] = Ridge()
        if name == "x-learner":
            params["effect_model"] = Ridge()
        if name == "causal-pfn":
            params.update(checkpoint=str(Path(checkpoint).resolve()) if checkpoint else None,
                          width=32, training_steps=20)
        model = make_estimator(name, outcome_types=data.outcome_types, parameters=params, training=training)
        try:
            validate_treatment(model, data.treatment, kinds=data.treatment_types)
        except ValueError as error:
            skipped[name] = str(error)
            continue
        if name == "causal-pfn":
            versions[name] = model.checkpoint_identity()
        tuning = None
        if trials and name in spaces:
            tuning = dict(spaces[name], n_trials=trials)
        elif trials and name in ("causal-forest", "causal-forest-dml") and scenario == "single-binary":
            tuning = dict(param_space={"min_samples_leaf": [5, 10]}, strategy="random",
                          n_trials=min(trials, 2), scoring="r_loss")
        elif trials and name == "dc-net":
            tuning = dict(param_space={"degree": [1, 2]}, strategy="random", n_trials=min(trials, 2))
        elif trials and name == "sklearn-s":
            tuning = dict(param_space={"regressor__alpha": [.1, 1., 10.]},
                          strategy="random", n_trials=min(trials, 3))
        elif trials and name == "x-learner":
            tuning = dict(param_space={"effect_model__alpha": [.1, 10.]},
                          strategy="random", n_trials=min(trials, 2), scoring="r_loss")
        elif trials and name == "r-learner":
            tuning = dict(param_space={"cv": [2, 3]}, strategy="random",
                          n_trials=min(trials, 2), scoring="r_loss")
        elif trials and name in BINARY_NEURAL:
            tuning = dict(param_space={"learning_rate": [.001, .003]}, strategy="random",
                          n_trials=min(trials, 2))
        elif trials and name in TWO_STAGE_HYPER:
            tuning = dict(param_space={"effect_model__alpha": [.1, 10.]}, strategy="random",
                          n_trials=min(trials, 2), scoring="r_loss")
        jobs[name] = dict(method=name, dataset=data, scenario=scenario, seeds=seeds,
                          training=training, parameters=params, tuning=tuning,
                          metrics=("effects", "policy"))
    settings = dict(scenario=scenario, methods=list(jobs), skipped=skipped, seeds=seeds)
    key = digest(dict(settings=settings, n=n, trials=trials, versions=versions,
                      source=source_identity(), study=file_hash(__file__),
                      options=[{k:v for k,v in job.items() if k != "dataset"} for job in jobs.values()]))[:16]
    folder = Path(output) / scenario / key
    for job in jobs.values():
        job["output"] = folder
    return folder, jobs, settings


def report(folder, *, show=False):
    settings = json.loads((folder / "study.json").read_text())
    if settings["skipped"]:
        print("Excluded learners:")
        for name, reason in settings["skipped"].items():
            print(f"  {name}: {reason}")
    if not settings["methods"]:
        print("No compatible learners with the required dependencies.")
        return None
    score_file = folder / "metric_scores.csv"
    if score_file.is_file():
        plot_comparison_panels(pd.read_csv(score_file), folder)
    if (folder / "binary_autoc.csv").is_file():
        areas, calibration, curves = (
            pd.read_csv(folder / f"binary_{name}.csv") for name in ("autoc", "calibration", "toc"))
        import matplotlib.pyplot as plt
        for name, figure in binary_diagnostic_figures(areas, calibration, curves):
            for extension in ("png", "pdf"):
                figure.savefig(folder / f"{name}.{extension}", dpi=150)
            if show:
                plt.show()
            plt.close(figure)
    return report_results(folder, scenario=settings["scenario"], expected_methods=settings["methods"],
                          expected_seeds=settings["seeds"], show=show)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--n", type=int, default=240)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report-only", type=Path, metavar="STUDY_FOLDER")
    args = parser.parse_args()
    if args.report_only is not None:
        report(args.report_only)
        return
    for scenario in args.scenario:
        folder, jobs, settings = prepare(scenario, n=args.n, seeds=args.seeds,
                                         methods=args.methods, trials=args.trials,
                                         checkpoint=args.checkpoint, output=args.output)
        write_json(folder / "study.json", settings)
        metric_rows, areas, calibration, curves = [], [], [], []
        if jobs:
            data = next(iter(jobs.values()))["dataset"]
            splits = split_data(data, seed=2)
            train, validation, test = (data.subset(splits[k]) for k in ("train", "validation", "test"))
            binary = scenario == "single-binary"
            shared = validation_inputs(train, validation, seed=0) if binary else None
            dr_scores = binary_test_scores(train, test, assignment_probability=.5) if binary else None
            for job in jobs.values():
                for destination in run(**job):
                    metric_rows.extend(score_run(destination, validation, test, data, shared,
                                                 randomized=binary))
                    if dr_scores is not None:
                        predicted = saved_binary_effect(destination, test[0])
                        ranked = targeting_curve(predicted, dr_scores)
                        low, high = ranked.confidence_interval
                        labels = dict(method=job["method"], seed=int(destination.name.removeprefix("seed-")))
                        areas.append(dict(**labels, autoc=ranked.autoc, ci_low=low, ci_high=high))
                        calibration.append(grouped_calibration(predicted, dr_scores).assign(**labels))
                        curves.append(ranked.curve.assign(**labels))
        if metric_rows:
            scores, winners = ranked_scores(pd.DataFrame(metric_rows))
            scores.to_csv(folder / "metric_scores.csv", index=False)
            winners.to_csv(folder / "metric_winners.csv", index=False)
        if areas:
            pd.DataFrame(areas).to_csv(folder / "binary_autoc.csv", index=False)
            pd.concat(calibration, ignore_index=True).to_csv(folder / "binary_calibration.csv", index=False)
            pd.concat(curves, ignore_index=True).to_csv(folder / "binary_toc.csv", index=False)
        report(folder)
        print(f"Study: {folder}")


if __name__ == "__main__":
    main()
