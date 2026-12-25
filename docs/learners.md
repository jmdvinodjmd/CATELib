# Learners and treatment settings

[API reference](api/estimators.md)

Static learners compare actions at one decision point. Pass one treatment column
for a single intervention or one column per simultaneous intervention. For
direct calls, `fit(X, Y, treatment=T)` takes observed patient rows.
`effect(X, treatment=a, reference=b)` takes intervention vectors or one vector
per patient. The runner also validates the declared `Dataset.treatment_types`.
Encode categories with valid vectors and query only feasible combinations.

`catelib.methods.static` groups learners by family. Import classes from the
modules listed below. Use `catelib.results.load_model` for trusted older
checkpoints. For DataFrames, see [named fitting and prediction](api/estimators.md#shared-methods)
and the [worked example](quickstart.md).
`catelib.methods.longitudinal` is reserved for methods that take patient histories
and compare treatment sequences.

| CLI name | Static treatment setting | Implementation |
| --- | --- | --- |
| `x-learner` | One binary intervention, one continuous outcome | Impute both arm-specific effects and combine them using the propensity. |
| `r-learner` | One binary intervention, one continuous outcome | Cross-fit both nuisances and fit weighted residual effect regression. |
| `causal-forest` | One binary intervention, one continuous outcome | Honest treatment-effect splits and independent leaf slopes for randomized treatment. [Forest reference](https://doi.org/10.1080/01621459.2017.1319839) |
| `causal-forest-dml` | Numeric vectors, or one binary intervention with `discrete_treatment=True` | Cross-fitted residuals followed by an honest local-slope forest. Numeric mode is linear in the supplied treatment basis. Use `treatment_featurizer` for interaction bases. One continuous outcome. |
| `causal-pfn` | One binary intervention, one continuous outcome | CATELib PyTorch implementation with local pretrained weights or episode training. [Paper](https://arxiv.org/abs/2506.07918) · [Author weights](https://huggingface.co/vdblm/causalpfn/blob/main/causalpfn_v0.pt) |
| `dc-net` | One to three simultaneous doses scaled to [0, 1], one continuous outcome | Adapted tensor-product dose-response network with CATELib supervised training. [Paper](https://arxiv.org/abs/2305.19742) · [Pinned source](https://github.com/JSchweisthal/ReliableDosageCombi/blob/f781ab56bb044773ffe559f1686ea36ae8cee82a/src/models/dynamic_net.py) |

Install the notebook environment from the repository root:

```bash
bash analyses/learner_and_metric_comparison/setup.sh
```

Select **Python (CATELib)** or the project's `.venv/bin/python` interpreter.
The causal estimators use CATELib code and standard numerical, machine
learning and PyTorch building blocks.

### CausalPFN weights and training

For pretrained inference, download [the authors' weights](https://huggingface.co/vdblm/causalpfn/blob/main/causalpfn_v0.pt).
Pass the local path to `CausalPFN(checkpoint="causalpfn_v0.pt")`, then call
`fit(X, Y, treatment=T)` to supply the inference context. The weights are
loaded locally with PyTorch's weights-only loader and the runner records
their hash. CATELib uses the checkpoint architecture with full-context
inference. The authors' retrieval, calibration and ensemble predictions
are separate from this implementation.

`CausalPFN(training_steps=100).fit(X, Y, treatment=T)` trains from scratch
on factual context/query episodes within the training data. To train a
reusable model across simulations, pass an iterable of
`(X_context, T_context, Y_context, X_query, Y0_query, Y1_query)` tasks:

```python
from catelib.methods.static.foundation.causal_pfn import CausalPFN

weights = CausalPFN().pretrain(tasks, n_features=X_train.shape[1],
                             checkpoint_path="my_pfn.pt")
model = CausalPFN(checkpoint=weights).fit(X_train, Y_train, treatment=T_train)
effects = model.effect(X_test, treatment=[1], reference=[0])
```

The X, R, forest and CausalPFN learners return contrasts. They can use CATE
metrics and rank policies by relative predicted utility. Their saved `effect`
arrays use `effect_reference`; absolute mean errors are unavailable. For
validation tuning of fully observed binary contrasts, pass
`scoring="r_loss"`. The scorer estimates nuisances on training rows and reuses
them for every candidate. For continuous and simultaneous numeric treatments,
the demonstration uses fixed forest settings.

For a binary-only learner comparing two joint regimens, explicitly define the
two complete intervention vectors and encode the corresponding observed arms
as 0 and 1. The resulting effect applies to that comparison. It does not give
predictions for unobserved combinations. See the [learner and metric comparison
study](../analyses/learner_and_metric_comparison/README.md) for runnable examples.

## HyperITE and adversarial de-confounding

For one binary intervention, CATELib includes `hyper-s`, `hyper-t`,
`hyper-tarnet`, `hyper-mitnet`, `hyper-snet`, `hyper-ra`, and `hyper-dr`.
The generator follows the all-weights configuration. The two-stage
variants use training-only nuisance cross-fitting, and HyperRA and
HyperDR currently support one continuous outcome.

The `snet-plus` and `drcfr-plus` estimators reverse the assignment-loss
gradient only on the confounder branch. Their schedule uses
`strength * (2 / (1 + exp(-10 * progress)) - 1)`.
H-learner remains the hypernetwork estimator for mixtures of simultaneous
binary and continuous interventions.

[API reference](api/estimators.md#hyperite) ·
[HyperITE paper and code](https://github.com/jmdvinodjmd/HyperITE) ·
[Adversarial de-confounding paper](https://proceedings.mlr.press/v206/chauhan23a.html)

The SNet+ capsule uses deeper ELU representations and different
widths for outcome and assignment branches. CATELib uses its own
configurable architecture and training conventions. In the capsule
training script the reversal coefficient becomes negative at the cutoff
because the conditional switches the exponent to `+1`. CATELib clamps
progress inside the exponent and retains the intended reversed direction.
The export contains SNet+. The DRCFR+ implementation follows the paper.

[Named data and causal identification](api/identification.md)
