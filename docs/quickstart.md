# CATELib quickstart

[API reference](api/README.md)

Install from the repository with `uv sync --extra notebooks`. Architectures and
training parameters are estimator constructor arguments. The runner is optional.

## From a table and graph to a treatment decision

This small simulation compares two joint actions. Age affects treatment
assignment and outcome. A baseline marker modifies the benefit of A.
The dose is assigned independently. Reserve the last 40 patients for evaluation.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

from catelib.assumptions import check_assumptions
from catelib.methods.static.meta.sklearn_s_learner import SklearnSLearner
from catelib.robustness import check_robustness

rng = np.random.default_rng(8)
age, marker = rng.normal(size=(2, 200))
a = rng.binomial(1, 1 / (1 + np.exp(-age)))
dose = rng.uniform(size=200)
y = age + (1 + marker) * a + 2 * dose + rng.normal(0, 0.1, 200)
patients = pd.DataFrame(dict(Age=age, Marker=marker, A=a, Dose=dose, Y=y))
train, test = patients.iloc[:160], patients.iloc[160:]

dag = "dag { Age -> A; Age -> Y; Marker -> Y; A -> Y; Dose -> Y }"
design = dict(dag=dag, treatment=["A", "Dose"], outcome="Y")
active, reference = [1, 0.75], [0, 0.25]
```

### Inspect the design

This optional [assumption check](api/diagnostics.md) asks whether similar
training patients received each joint action. A must match exactly. The dose
may differ by up to 0.10 in this example. Examine how coverage changes
with the window and the neighbourhood definition.

```python
before = check_assumptions(
    train, **design, treatment_types=["binary", "continuous"],
    actions=[active, reference], dose_tolerance={"Dose": 0.10},
    neighbors=50, radius=1.5, checks="all",
)
print(before.support)
print(before.recommendations)
```

### Fit and estimate effects

The S-Learner uses interaction terms so treatment effects can vary by patient.
Passing the graph to `fit()` handles identification and feature selection.
Use the same treatment order throughout. Only the baseline columns are
needed for prediction.

```python
learner = SklearnSLearner(
    feature_transformer=PolynomialFeatures(interaction_only=True, include_bias=False)
)
learner.fit(data=train, **design)
print(learner.identification_.strategy, learner.input_schema_)

features = test[["Age", "Marker"]]
contrast = dict(treatment=active, reference=reference)
effects = learner.effect(data=features, **contrast)[:, 0]
true_effects = 2 + features.Marker.to_numpy()
print("Mean absolute error", np.mean(np.abs(effects - true_effects)))
```

### Examine robustness

With higher outcomes preferred and equal costs, a positive effect favours
the active action. Check how often that choice survives subsampling. The
bias budget of 0.25 outcome units is an illustrative assumption. These
few refits demonstrate the interface.

```python
after = check_robustness(
    learner, data=train, evaluation_data=features, **contrast,
    checks=["subsample", "sensitivity"], repeats=5, max_bias=0.25,
)
print(after.summary)
print(after.sensitivity.nsmallest(3, "tipping_bias"))
```

See the [robustness guide](api/robustness.md) for interpretation and the
[worked notebook](../analyses/causal_identification/causal_identification.ipynb)
for individual checks, remedies and plots.

## Direct array fitting and tuning

This independent example uses a simulated dataset with a validation split.

```python
from catelib.datasets import composite
from catelib.data import split_data
from catelib.methods.static.neural.s_learner import SLearner
from catelib.tuning import tune

data = composite(n=2000, treatment_types=('binary', 'continuous'),
                 outcome_types=('continuous',))
splits = split_data(data, fractions=(0.6, 0.2, 0.2), seed=2)
train = data.subset(splits['train'])
validation = data.subset(splits['validation'])
model = SLearner(hidden_sizes=(64, 64), max_epochs=200, batch_size=128)
model.fit(train[0], train[1], treatment=train[2], validation_data=validation)
effect = model.effect(data.X[splits['test']], treatment=[1, .75], reference=[0, .5])
```

For tuning, replace the direct fit with:

```python
search = tune(model, train=train, validation=validation,
              param_space={'learning_rate': [.0001, .001, .01],
                           'hidden_sizes': [(32,32), (64,64), (128,128)]},
              strategy='random', n_trials=9, save_dir='results/my_search')
model = search.best_estimator
print(search.best_params, search.best_score)
```

Grid search enumerates combinations; random search samples the supplied space.
Nested parameters such as `estimator__hidden_sizes` tune composite estimators.
Bayesian search is not implemented yet. All candidates use the same development
split and lower-is-better validation loss; test effects never select candidates.
Completed candidates are reused. Failed candidates are reported, and all-failed
searches raise an error. Set `retry_failed=True` to retry recorded failures.
Only load checkpoints you created locally.

For observational arrays use `Dataset(X, Y, T, treatment_types, outcome_types)`
from `catelib.data`; ensure Y has shape (patients, outcomes). `truth` defaults to
None. The same splitting and tuning functions work; simulation CATE metrics do
not apply without ground truth. Users can supply their own metric functions.
Encoded categories must be queried with valid category combinations.
