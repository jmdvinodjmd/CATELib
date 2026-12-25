# Static causal identification

[Worked notebook](../../analyses/causal_identification/causal_identification.ipynb)

Use `uv sync --extra notebooks` for the notebook. The default path uses NetworkX
and pydot. A DAG expresses the analyst's assumptions. It cannot establish
overlap, effect modification or the absence of hidden confounding.

## fit

```python
from catelib.methods.static.neural.h_learner import HLearner

dag = "dag { Age -> A; Age -> Y; Marker -> Y; A -> Y; Dose -> Y }"
model = HLearner()
model.fit(data=train, dag=dag, treatment=["A", "Dose"], outcome="Y")
print(model.identification_.metadata())
model.plot_dag()
model.plot_identification()
effect = model.effect(data=test, treatment=[1, .75], reference=[0, .25])
```

### Parameters

| Name | Type and meaning |
|---|---|
| X, Y, treatment | Original arrays of features, outcomes and factual actions. Use the original positional X and Y with keyword treatment. |
| data | Numeric pandas DataFrame. Use this instead of X and Y for named training. |
| treatment, outcome | Column name or ordered list of names in named mode. Each row represents one patient. |
| dag | NetworkX DiGraph, DOT string, simple DAGitty directed syntax or path to DOT/GML. Use explicit latent common causes instead of bidirected edges. |
| unobserved, column_map | Latent names and optional dictionary from graph names to column names. Specify roles using mapped names. |
| baseline | Allowlist of observed decision-time variables. Without it, assume remaining eligible graph nodes or remaining manual columns are available at decision time. Remove IDs and later measurements. |
| adjustment | Observed adjustment names. With no graph, supply these explicitly, including [] for no adjustment. With a graph, omission requests a search. |
| personalisation | Default "all" uses eligible baseline features. "adjustment" uses the selected set. A list requests those variables. None requests a population effect. |
| strategy | "auto", "backdoor", "frontdoor" or "iv". Only adjustment-based estimation is currently implemented. |
| instruments, mediators | Optional names for checking a candidate strategy. Candidates alone do not authorise estimation. |
| validation_data | Existing (X, Y, T) tuple or validation table with the same training columns. |
| identification | Reuse an identify result instead of supplying a new graph or changing roles. |

### Returns and errors

Returns the fitted learner. The training schema is stored in `input_schema_`.
Named predictions reorder columns and only require the fitted features.
Contrasts use two actions in treatment order, each of shape (k,) or (n, k)
where supported. Effect-only models do not provide outcome predictions.

An invalid graph, missing observed column, unsupported strategy or target
raises ValueError. Existing learners fit a conditional effect given one feature
matrix. A population effect or a CATE omitting required controls needs an
averaging procedure. These fits are rejected. Reconsider the estimand before
changing the requested features.

## read_dag

```python
from catelib.identification import read_dag

graph = read_dag(
    "dag { U -> A; U -> Y; A -> Y }",
    unobserved=["U"], column_map={"A": "Treatment"},
)
print(graph.nodes["U"]["latent"])
```

`read_dag(dag, *, unobserved=None, column_map=None)` returns a directed
NetworkX graph. It copies a supplied graph or reads DOT, simple directed
DAGitty text, or a DOT/GML file path. Use explicit latent nodes for
unobserved common causes. The example illustrates a hidden common cause
that blocks ordinary adjustment.

- `column_map` maps graph names to distinct column names. Unmapped names
  stay unchanged. Use mapped names for `unobserved` and subsequent roles.
- `unobserved` accepts one name or several. Node attributes `latent`,
  `unobserved` and `u` can also mark latent nodes.
- Cycles, undirected graphs, unknown latent names and conflicting mappings
  raise `ValueError`. Parsing alone does not identify an effect.

[Graph source](../../catelib/identification/graph.py)

## identify and resolve_inputs

```python
from catelib.identification import identify, resolve_inputs

result = identify(dag, ["A", "Dose"], "Y", personalisation="all")
inputs = resolve_inputs(model, data=train, identification=result)
model.fit(data=train, identification=result)
```

`identify` returns an Identification record. Inspect strategy, reason, target,
alternatives, instruments, mediators and graph before training. Adjustment
sets are additional to the requested conditioning variables. An empty tuple
means no extra controls are required. A failed search has strategy
"unresolved". Search all minimum-size alternatives up to 12 candidate
controls, then use one inclusion-minimal separator for larger graphs.
The check assumes simultaneous exposures with no causal ordering and
baseline conditioning. See [LaPlante and Perković (2024)](https://proceedings.mlr.press/v238/laplante24a.html).

For one exposure and outcome, inspect unconditional instrument candidates
and classical single-mediator front-door candidates. Check IV assumptions
and the target separately. No conditional IV or front-door effect is certified.
For an additional total-effect identification report, pass
`backend="dowhy"` to identify and inspect `backend_report`. This starts
[DoWhy 0.14](https://www.pywhy.org/dowhy/v0.14/_modules/dowhy/causal_identifier/auto_identifier.html)
with uv in an isolated Python 3.11 environment. First use downloads its
dependencies. Only graph information and role names enter the subprocess.
The report does not override the conditional adjustment check.

`resolve_inputs` returns X, Y, T, validation_data, schema and identification.
It performs no scaling, splitting or training. The runner accepts a DataFrame
as dataset and a causal dictionary with identification, treatment_types and
outcome_types. Use metrics=[] or compatible observational metrics. The same
mapping applies to tuning and evaluation. The graph and roles enter the cache key.

## Extending a learner

Bind the shared fit method and implement the array training operation.

```python
from catelib.identification import inputs

class MyLearner:
    supported_strategies = ("backdoor",)
    fit = inputs.fit
    plot_dag = inputs.plot_dag
    plot_identification = inputs.plot_identification

    def _train(self, X, Y, *, treatment, validation_data=None):
        raise NotImplementedError
```

Use `inputs.query_features(self, X, data)` in prediction methods. Declare
`separate_adjustment = True` only for methods that use additional controls
through the adjustment argument while targeting effects given X.
