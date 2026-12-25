# Data and experiment API

[API index](README.md) · [Quickstart](../quickstart.md)

## Patient data and splits

### Dataset

```python
Dataset(X, Y, treatment, treatment_types, outcome_types, truth=None)
```

- `X`, `Y` and `treatment` are row-aligned arrays of shape `(n, p)`,
  `(n, m)` and `(n, k)` for covariates, outcomes and intervention components.
- `treatment_types` and `outcome_types` declare one `"binary"` or
  `"continuous"` entry per column in the corresponding array.
- `truth` is an optional simulator or compatible response provider.
  Observational datasets normally leave it as `None`.
- `subset(indices)` returns the selected `(X, Y, T)` arrays ready for fitting
  or evaluation. All variables retain their original column order.

[Source](../../catelib/data.py)

### split_data

```python
split_data(data, *, seed=2, fractions=(0.6, 0.2, 0.2), indices=None, **restrictions)
```

Pass a `Dataset` and either generate splits with a random seed or supply an
`indices` mapping with `train`, `validation`, and `test` keys. The three
fractions must be positive and sum to one. Support restrictions use the
standard split procedure and cannot be combined with explicit indices.
Returns a dictionary of disjoint row-index arrays. [Source](../../catelib/data.py)

## Dataset providers

### composite and diabetes

```python
composite(*, n=2000, data_seed=0, **parameters)
diabetes(*, n=400, data_seed=0, **parameters)
```

Both return a `Dataset` with known simulation truth. `n` controls sample
size and `data_seed` seeds the mechanism and patient draw. Additional
settings are passed to `CompositeDGP`. The diabetes provider uses real
covariates with simulated actions and outcomes. It supports at most 442
distinct rows. [Providers](../../catelib/datasets/__init__.py)

### CompositeDGP

```python
CompositeDGP(
    treatment_types=('binary', 'continuous', 'binary'),
    outcome_types=('continuous', 'binary'), feature_blocks=None,
    confounding=0.5, interaction_strength=0.5, noise_sd=0.1,
    mechanism_seed=0, outcome_sharing=0.0, response_family='nonlinear',
)
```

`feature_blocks` gives the size of the shared block and each per-treatment
block. `confounding` controls covariate-dependent assignment,
`interaction_strength` scales treatment interactions, and `noise_sd`
sets continuous-outcome noise. `mechanism_seed` fixes the response
mechanism. `outcome_sharing` controls dependence between outcome
mechanisms and `response_family` selects the simulation family.

- `sample(n=240, sample_seed=1, covariates=None)` samples factual data
  and returns `(X, T, Y, mu)`, where `mu` contains conditional means at the sampled actions. Supply `covariates` to evaluate
  the mechanism on an existing covariate matrix.
- `mean(X, treatment)` returns conditional means under a specified action.
- `intervention_grid(doses=(0.25, 0.75))` returns combinations of the binary
  levels and supplied continuous doses.

[Source](../../catelib/datasets/composite.py)

### Holistic modelling datasets

```python
holistic_synthetic(*, n=25000, data_seed=0, s=1., gamma=2., noise_sd=.5)
holistic_covariates(dataset, *, path, assignment_path=None)
holistic_semisynthetic(*, dataset, path, assignment_path=None, data_seed=0,
                       s=1., noise_sd=.5)
```

These providers reproduce the data settings of the holistic modelling
analysis. `s` and `noise_sd` control response shape and observation noise. The
synthetic provider also exposes `gamma` for the strength of background intervention assignment. The covariate loader
returns covariates and observed assignment columns for a supported
benchmark. The semisynthetic provider supplies simulated outcomes and
returns a `Dataset` with a response model. See the analysis guide for CSV
formats and the supported datasets. [Source](../../catelib/datasets/holistic.py) ·
[Holistic modelling guide](../../analyses/holistic_modelling/README.md) ·
[Paper](https://openreview.net/forum?id=KPrzYB2IEj)

### HolisticResponse

`HolisticResponse(s=1., gamma=2., beta_x=None, beta_g=None, k=2)` provides the
known simulator response for `k` binary actions. It switches to the
semisynthetic response when covariate and heterogeneity weights are supplied.
`predict(X, treatment)` returns one outcome mean per row.
`background_value(X, focal)` averages over the known background assignment
in the synthetic setting. [Source](../../catelib/datasets/holistic.py)

## Policy selection

```python
select_joint_policy(model, X, candidates)
select_focal_policy(model, X, context, *, focal_index=0, values=(0, 1))
```

Pass a fitted single-outcome model with `predict` and evaluation covariates.
The joint selector searches the rows of `candidates`, a matrix of candidate
actions. The focal selector varies `values` for column `focal_index`
while retaining each row's other actions in `context`. Both return the
selected action matrix, with larger predicted outcomes preferred. Continuous
dose choices must be supplied explicitly. [Source](../../catelib/policies.py)

### BackgroundInterventionModel

`BackgroundInterventionModel(max_iter=2000)` uses independent logistic
models for background actions conditional on covariates and the focal
action. `fit(X, treatment)` expects the focal action in column zero and
returns the fitted model. `sample(X, focal, rng)` returns a joint action
matrix. `expected_value(response, X, focal, *, rng, n_samples=50)`
returns per-row Monte Carlo outcome means under those background draws.
[Source](../../catelib/policies.py)

## Tuning and experiments

### tune

```python
tune(estimator, *, param_space, train, validation, strategy='random',
     n_trials=100, random_state=0, scoring='factual_loss', save_dir=None,
     retry_failed=False)
```

- `estimator` is cloneable. `train` and `validation` are separate
  `(X, Y, T)` tuples. `param_space` maps constructor names to candidate choices.
- `strategy='grid'` enumerates the space. `'random'` samples up to
  `n_trials` candidates using `random_state`.
- `scoring` can be factual loss, R-loss for a fully observed binary contrast,
  or a callable returning a scalar loss to minimize.
- `save_dir` enables resumable search artifacts. `retry_failed` controls
  whether recorded failures are tried again.

Returns a `SearchResult` containing `best_estimator`, `best_params`,
`best_score`, and trial `history`. The selected model is fitted on the
training rows. [Source](../../catelib/tuning.py)

### run

```python
run(*, method, dataset='composite', dataset_params=None, split=None,
    parameters=None, training=None, tuning=None, seeds=(0,), metrics=('effects',),
    output='results/default', scenario='default', evaluation=None, data_seed=0,
    causal=None)
```

| Argument | Meaning |
| --- | --- |
| `method`, `parameters`, `training` | Registered learner name and constructor or training overrides. |
| `dataset`, `dataset_params`, `data_seed` | A registered provider with its settings and seed, an existing `Dataset`, or a DataFrame with `causal` settings. |
| `causal` | For DataFrames, a dictionary of named input options plus ordered `treatment_types` and `outcome_types`. |
| `split`, `tuning` | Optional split and validation-search settings. |
| `seeds` | Unique seeds for model fits on the same split. |
| `metrics`, `evaluation` | Registered runner metrics and settings such as the reference action, intervention grid, utility weights or costs. |
| `output`, `scenario` | Base directory and scenario label for saved results. |

Returns paths to verified evaluation directories. Tune once on the
validation split and score the resulting fits on the test split. For
observational data without simulator truth, use a compatible registered
metric or call the array-based metrics directly. [Source](../../catelib/run.py)

### Running a named study

This Python example uses `patients`, `design`, `active` and `reference` from the
[quickstart](../quickstart.md). The runner splits the entire table itself.
It uses a different split from the direct example unless you provide
`split={"indices": ...}` with explicit train, validation and test indices.

```python
from catelib.run import run
from sklearn.preprocessing import PolynomialFeatures

folders = run(
    method="sklearn-s", dataset=patients,
    parameters={"feature_transformer": PolynomialFeatures(
        interaction_only=True, include_bias=False
    )},
    causal=dict(**design, treatment_types=["binary", "continuous"],
                outcome_types=["continuous"]),
    evaluation={"reference": reference, "interventions": [active]},
    metrics=[], output="results/named_example",
)
print(folders)
```

The runner passes the role settings to
[`resolve_inputs`](identification.md#identify-and-resolve_inputs). You can
replace `**design` with `identification=result` to reuse an identified graph.
The ordered feature mapping applies across splits and tuning trials. The
graph and role metadata contribute to the cache key. The runner currently
requires a single feature matrix, treatments and outcomes.

A DataFrame alone supplies no simulation truth. Here `metrics=[]` saves fits
and predictions without requesting the default oracle metrics. Use a compatible
registered metric for observational evaluation. Run [design checks](diagnostics.md)
on training rows and [robustness checks](robustness.md) separately.

### Results and reporting

| Function | Input and return value |
| --- | --- |
| `load_results(folder)` | Read completed evaluations below a path and return a pandas table without reference contrasts. |
| `plot_comparison(table, *, metric='cate_mse', ax=None)` | Group and plot one saved metric by learner and return the Matplotlib axes. |
| `report_results(folder, *, scenario, expected_methods, expected_seeds, show=False)` | Check completions, export report CSVs and plots, and return the available reporting tables and output path when metrics are available. |

[Plotting source](../../catelib/plotting.py)
