# CATELib: A Library for Personalised Causal Effect Estimation

**Conditional average treatment effect estimation for multiple simultaneous interventions.**

CATELib is a Python library for learning how treatment effects vary across people
when several interventions may be applied together. It provides readable,
scikit-learn-style estimators and an optional experiment harness for comparing
methods with shared data splits, tuning, evaluation and saved results.

Developed by **Vinod Kumar Chauhan**. Repository: [jmdvinodjmd/CATELib](https://github.com/jmdvinodjmd/CATELib).

> **Under development:** CATELib is research software in active development.
> APIs, defaults and implementations may change. The included examples demonstrate
> the software workflow; they are not evidence that any method is universally
> superior or that the implementations reproduce every published benchmark.
> Check each method's assumptions and implementation notes before interpreting
> results. The package is not validated for clinical or other high-stakes decisions.

[Quickstart](docs/quickstart.md) · [API reference](docs/api/README.md) ·
[Worked causal analysis](analyses/causal_identification/causal_identification.ipynb)

## What CATELib supports

- **Simultaneous interventions:** represent a treatment as a vector of binary and/or
  continuous components. A single intervention is a special case. Individual
  estimators declare their supported treatment types.
- **Heterogeneous effects:** estimate conditional outcome means and treatment
  contrasts relative to a user-specified reference intervention.
- **Multiple outcomes:** continuous and binary outcomes, with method-dependent
  sharing across outcomes.
- **Direct estimator use:** construct a model, call `fit`, then `predict` or `effect`.
  No experiment configuration or runner is required.
- [**Causal identification**](docs/api/identification.md) accepts a table and a
  directed acyclic graph (DAG). Inspect the selected adjustment and
  personalisation variables. Estimation currently supports backdoor adjustment.
- [**Pre-fit checks**](docs/api/diagnostics.md) examine joint action support,
  covariate balance, graph implications and missingness. Apply remedies explicitly.
- [**Post-fit robustness**](docs/api/robustness.md) examines placebo effects,
  sensitivity to hidden bias and stability of personalised treatment choices.
- **Shared tuning:** grid and random search over estimator-specific parameters,
  including nested estimators, using training/validation data only.
- **Repeatable experiments:** explicit patient splits and seeds, saved predictions,
  fitted models, parameters, metrics and resumable completed searches/evaluations.
- **Example analyses** include a learner comparison with a shell script and a
  notebook, plus a self-contained notebook on causal identification.
- **Extensibility:** add a method, dataset or metric without rebuilding the harness.
  Network architecture remains inside each estimator; compatible methods share
  numerical training helpers.

Treatments encoded from categorical variables must retain valid category
combinations. Predictions for interventions absent from training depend on the
method's structural assumptions; producing a prediction does not establish causal
identification without adequate assumptions and support.

## Installation

Python 3.11 or later is required. Clone the repository, then install with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jmdvinodjmd/CATELib.git
cd CATELib
uv sync --extra notebooks
```

This installs the library and notebook-kernel dependencies in `.venv`, using the
committed `uv.lock`. It does not train models. Select that environment as the
notebook kernel. 

## Quickstart: use an estimator directly

```python
from catelib.datasets import composite
from catelib.data import split_data
from catelib.methods.static.neural.h_learner import HLearner

# Three covariates, one binary intervention and one continuous dose.
data = composite(
    n=240,
    treatment_types=('binary', 'continuous'),
    outcome_types=('continuous',),
    feature_blocks=(1, 1, 1),
)
splits = split_data(data, seed=2)
X, Y, T = data.subset(splits['train'])
validation = data.subset(splits['validation'])

model = HLearner(
    hidden_sizes=(16,), hypernet_sizes=(16,),
    max_epochs=20, batch_size=64, random_state=0,
)
model.fit(X, Y, treatment=T, validation_data=validation)

X_test = data.X[splits['test']]
means = model.predict(X_test, treatment=[1, 0.75])
effects = model.effect(X_test, treatment=[1, 0.75], reference=[0, 0.5])
```

Here, `effects` compares the joint intervention `[1, 0.75]` with `[0, 0.5]` for each
patient. Arrays use `X=(patients, features)`, `T=(patients, interventions)` and
`Y=(patients, outcomes)`. Small settings above are for demonstration, not prescribed
architectures for final studies. Observational arrays can be supplied through
`catelib.data.Dataset` or directly to an estimator.

## Tune a method

```python
from catelib.tuning import tune

search = tune(
    model,
    train=(X, Y, T),
    validation=validation,
    param_space={
        'learning_rate': [0.0001, 0.001, 0.01],
        'hidden_sizes': [(8,), (16,), (32,)],
    },
    strategy='random',        # 'grid' is also supported
    n_trials=8,
    save_dir='results/my_search',
)
best_model = search.best_estimator
print(search.best_params, search.best_score)
```

Each estimator has its own search space. The common tuner fits candidates and
selects a lower-is-better factual validation loss; it never uses test CATE truth.
It returns the selected fitted estimator, parameters, score and trial history.
The example harness tunes once per estimator/dataset/setting and reuses selected
parameters across evaluation initialization seeds. Bayesian optimization is not
yet implemented. See [the tuning guide](docs/quickstart.md).

## Included methods

CATELib includes **34 named methods and variants**. They are documented implementations and
adaptations, rather than a claim of exact numerical reproduction of every paper.
References and limitations are included in their source modules.

| Supported interventions | Methods / CLI names |
| --- | --- |
| Binary and continuous components | H-learner (`h`), S-learner (`s`), independent-outcome variants (`xh`, `xs`), compositional ridge (`ridge`), deconfounder (`dec`), sklearn S-learner (`sklearn-s`) |
| Binary components | T-learner (`t`), VSR (`vsr`), SCP variants (`scp`, `scp-s`), CISI (`cisi`), CIHSI (`cihsi`), NCoRE (`ncore`), TECE variants (`tece`, `tece-marginal`), DR (`dr`), TARNet (`tarnet`), CFR (`cfr`) |

The names `xs` and `xh` refer to independent-outcome wrappers, not the imputed-effect
X-learner. Restrictions beyond treatment type still apply; inspect the relevant
[module](catelib/methods) before using a method on a new dataset.

CATELib implements X-learner, R-learner, an honest causal forest and a
cross-fitted causal forest directly. The PyTorch PFN can load the released
CausalPFN weights or train from scratch. See the [learner guide](docs/learners.md)
for treatment compatibility, checkpoint setup and training examples.

The binary-treatment catalogue also includes the HyperITE variants, SNet+
and DRCFR+. The [API reference](docs/api/README.md) gives estimator and metric
signatures, input and output conventions, and method references.

## Clinical example

The [ACTG 175 analysis](analyses/actg175/actg175.ipynb) compares four randomised
regimens using three drug indicators. It examines whether the models can
identify patients with larger CD4 benefits and whether personalised assignments
improve on a fixed regimen. See the [data and setup guide](analyses/actg175/README.md).

## Learner and Metric Comparison

The [notebook](analyses/learner_and_metric_comparison/learner_and_metric_comparison.ipynb)
compares compatible learners across binary, continuous-dose and mixed
intervention scenarios. It presents complete validation and test score tables
by learner. The plots compare test root-PEHE, policy regret, factual MSE and
ATE error. For a single binary intervention, the held-out diagnostics include
calibration and AUTOC with confidence intervals.

Follow the [setup and results guide](analyses/learner_and_metric_comparison/README.md)
to run the notebook. The shell workflow runs independently from the repository
root.

```bash
bash analyses/learner_and_metric_comparison/study.sh
```

These examples use small architectures and limited searches for quick
inspection. Initialization seeds share the same patients. Oracle policy
metrics use simulation truth over a finite intervention grid.

## Other analyses

### Smaller mixed-intervention example

[Simultaneous interventions](analyses/simultaneous_interventions/README.md) compares
S-learner and ridge using a binary intervention and a continuous dose. It also has
an independent shell script and complete notebook:

```bash
bash analyses/simultaneous_interventions/study.sh
```

Examples intentionally use small architectures and limited searches for quick
inspection. They are not publication benchmarks. Initialization seeds share the
same patients and do not measure uncertainty across independent datasets. Policy
metrics use simulator truth over a finite intervention grid; they are not
observational off-policy evaluation estimates.

### Holistic modelling paper

[Causal AI for Personalised Treatments Needs a Holistic Approach](https://openreview.net/forum?id=KPrzYB2IEj)
studies how omitting actionable interventions affects personalised decisions.
The [experiment guide](analyses/holistic_modelling/README.md) describes the
synthetic, IHDP and ACIC comparisons, model settings and saved-result plots.
The analysis includes a complete notebook and shell script. Paper replications
regenerate data or outcomes and use fixed model settings; IHDP and ACIC require
the specified local CSVs.

## Organisation and extension

```text
catelib/
    identification/ # causal graphs and named inputs
    assumptions/    # optional pre-fit checks and remedies
    robustness/     # post-fit sensitivity and stability
    methods/        # static estimator families and longitudinal extension point
    datasets/       # simulations and dataset providers
    metrics/        # evaluation functions
    training.py     # shared numerical training helpers
    tuning.py       # common parameter-search interface
    run.py          # single optional runner and CLI
    results.py      # saved artifacts and completion checks
    plotting.py     # shared saved-result reports
analyses/           # worked notebooks and study scripts
extensions/         # small method/dataset/metric extension examples
docs/               # direct-use and extension guides
data/               # local data; not required by the generated examples
results/            # generated outputs; not committed
```

The [API reference](docs/api/README.md) documents public signatures, input
shapes, outputs, treatment support, and method references. The
[worked notebook](analyses/causal_identification/causal_identification.ipynb)
shows how to [check the design](docs/api/diagnostics.md), [fit with a DAG](docs/api/identification.md)
and [assess robustness](docs/api/robustness.md) on held-out patients.

See the [metrics guide](docs/metrics.md) for factual, effect, model selection,
and policy scores.

Start with [direct use](docs/quickstart.md), [adding components](docs/extending.md)
and the [runnable extension examples](extensions). Estimators work without the
runner. Registration is needed only for name-based CLI access. Custom plotting can
use saved predictions and tables without refitting models.

## Development and contributions

Bug reports and contributions are welcome. Include the command, configuration,
package versions and traceback when reporting an issue. Keep examples small and
method logic readable. For local development checks:

```bash
uv sync --extra notebooks --extra dev
uv run pytest
```

## License

CATELib's original code is distributed under the [MIT License](LICENSE).
Retain the [upstream notices](THIRD_PARTY_NOTICES.md) when redistributing
adapted code. The [CausalPFN licence](LICENSE-CausalPFN) accompanies the
checkpoint-compatible architecture. External datasets, model weights and
software dependencies retain their respective terms.

## Citation

Please cite CATELib and the original methods and datasets used in your study.
See the [research and software credits](docs/credits.md) for papers, data
providers and reference implementations, including the
[H-Learner paper](https://arxiv.org/abs/2502.08282).

**Chauhan, Vinod Kumar (2026). CATELib: A Library for Personalised Causal Effect Estimation. GitHub (under development).**

```bibtex
@article{chauhan2026catelib,
  author  = {Chauhan, Vinod Kumar},
  title   = {CATELib: A Library for Personalised Causal Effect Estimation},
  journal = {GitHub (under development)},
  year    = {2026},
  url     = {https://github.com/jmdvinodjmd/CATELib}
}
```

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).
