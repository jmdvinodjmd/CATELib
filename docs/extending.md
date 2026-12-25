# Adding a component

The core estimator API is independent of experiment configuration and result files.
See the runnable examples in `extensions/`; these are not research analyses.

## Method

Implement a scikit-learn-compatible constructor with explicit parameters, `fit(X, Y,
treatment=T, validation_data=(Xv,Yv,Tv))`, `predict(X, treatment=T)` and
`effect(X, treatment=T1, reference=T0)`. `fit` returns self. Outcomes/predictions
have shape (patients, outcomes), including a single outcome. Inherit BaseEstimator
for get_params/set_params and clone support. Store learned attributes with a
trailing underscore. Report unsupported treatments explicitly.

For shared neural optimization, inherit `catelib.methods.static.neural.base.NeuralEstimator`
and implement `_build_network`. The network belongs to your method and can be an
MLP, transformer or another differentiable architecture. Follow the training loop's
forward and optional loss-hook contract. S/H are concrete examples. Multi-stage
methods own their stage order and call reusable training helpers as needed;
forests and other non-neural models do not inherit the neural base.

Register the constructor in `catelib.run.METHODS` only if name-based CLI access is
wanted. See `extensions/new_method.py`. Method-specific search spaces live in each
analysis's tuning.json; the tuner does not need a branch for a new estimator.

### Add named inputs to a learner

Learners that inherit `NeuralEstimator` already share named fitting and
prediction. A standalone estimator can bind the same public `fit` function
and keep training in `_train`. Here is a minimal additive example.

```python
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from catelib.identification import inputs

class AdditiveLearner(BaseEstimator):
    supported_strategies = ("backdoor",)
    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def _train(self, X, Y, *, treatment, validation_data=None):
        design = np.column_stack([X, treatment])
        self.model_ = Ridge(alpha=self.alpha).fit(design, np.asarray(Y).reshape(len(X), -1))
        self.n_actions_ = design.shape[1] - np.asarray(X).shape[1]

    def predict(self, X=None, *, treatment, data=None):
        X = inputs.query_features(self, X, data)
        actions = np.broadcast_to(treatment, (len(X), self.n_actions_))
        return self.model_.predict(np.column_stack([X, actions])).reshape(len(X), -1)

    def effect(self, X=None, *, treatment, reference, data=None):
        X = inputs.query_features(self, X, data)
        return self.predict(X, treatment=treatment) - self.predict(X, treatment=reference)
```

This teaching example fits continuous outcomes with a constant treatment
contrast and ignores validation data. To model heterogeneous benefits,
include interactions or use a more flexible learner. The shared fit function
calls `resolve_inputs` once and records the schema and identification after
training. For named prediction, `query_features` selects the fitted columns.
Effect-only learners can implement `effect` directly.

Declare restrictions with `supported_treatment_types` and `max_treatments`
where applicable. Only enable `separate_adjustment` if the training method
accepts extra controls through `adjustment` and returns effects conditional
on the requested personalisation features. Check that named and array fits
agree, including when the prediction table has reordered columns.

[Input contract](api/identification.md) · [Working sklearn learner](../catelib/methods/static/meta/sklearn_s_learner.py)

## Dataset

Return `catelib.data.Dataset`. Arrays are X, Y and treatment with matching patient
rows. Declare treatment/outcome types. Optional truth supplies `mean(X,T)` and,
for the default simulated runner, `intervention_grid(doses)`. Observational data
need no truth; provide explicit evaluation interventions where appropriate.
Register a provider accepting n/data_seed and its own parameters in DATASETS.
Keep raw data in data/ or a user-provided path, not the package.

## Metric

A runner metric receives `(model, data, X_test, interventions, reference, options)`
and returns a dictionary or list of dictionaries. Register it in METRICS; add its
name to TRUTH_REQUIRED if it needs simulation truth. Direct calls need no registry.
New observational metrics and policy estimators are separate scientific additions,
not silently substituted for oracle simulation quantities.

## CLI and configuration

```bash
uv run python -m catelib.run --extension extensions.new_method --method additive --dataset composite
```

Config defaults are followed by scenario overrides, CLI flags, and finally `--set`
JSON overrides. For example `--set training.batch_size=128`,
`--set 'parameters.hidden_sizes=[64,64]'`, or
`--set 'split.fractions=[0.7,0.15,0.15]'`. Unsupported parameters raise errors.
Common training settings apply to matching nested estimators and are recorded in
saved effective parameters. Do not duplicate a parameter in training and parameters.
Do not tune model random_state: tuning initialization and evaluation seeds differ.
Grid/conditional spaces and nested parameter names are supported through sklearn.
Run only one writer per result directory. Progress is printed in the analysis itself.
