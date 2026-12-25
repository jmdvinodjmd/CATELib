# Estimator API

[API index](README.md) · [Learner selection guide](../learners.md)

Import estimators from their documented modules under `catelib.methods.static`.
For example, use `from catelib.methods.static.neural.s_learner import SLearner`.
To reopen a trusted, older CATELib checkpoint, use
`catelib.results.load_model`, which resolves the earlier module names.

## Shared methods

```python
# Arrays
estimator.fit(X, Y, treatment=T, validation_data=validation)
estimator.predict(X_test, treatment=active)
estimator.effect(X_test, treatment=active, reference=reference)

# Named columns with a DAG
estimator.fit(data=train, treatment=["A", "Dose"], outcome="Y", dag=dag)
estimator.predict(data=test, treatment=active)
estimator.effect(data=test, treatment=active, reference=reference)
```

| Argument | Meaning |
| --- | --- |
| `X` | Numeric array of shape `(n_patients, n_covariates)`. Keep the fitted covariate columns and their order at prediction time. |
| `Y` | Observed outcomes, normally `(n_patients, n_outcomes)`. Use a column matrix for portable code. Binary outcomes use labels 0 and 1. |
| `treatment` in `fit` | Observed actions, an array of shape `(n_patients, n_interventions)`. |
| `treatment`, `reference` in prediction | A shared action `(n_interventions,)` or a patient-specific matrix `(n_patients, n_interventions)`. Treatment columns follow the fitted order. |
| `validation_data` | Optional tuple `(X_val, Y_val, T_val)` or, for named fits, a table with the training columns. Used where the learner supports validation. |
| `data` | Numeric pandas DataFrame. Supply it instead of positional arrays. After a named fit, prediction selects the required columns in fitted order. |
| `treatment`, `outcome` in a named fit | Column name or ordered list of names. Treatment values and reference actions belong to prediction queries. |
| `dag`, `adjustment`, `identification` | Supply a graph, manually specify adjustment names (including an explicit empty list), or reuse a saved identification result. |
| `personalisation` | Defaults to all eligible baseline features. A narrower target can require marginalisation that the learner cannot perform. |

See [causal identification](identification.md) for the complete role and graph
options. Inspect `identification_` and `input_schema_` after a named fit.
Graph-based fits also support `plot_dag()` and `plot_identification()`.
Effect-only learners support `effect()` without outcome prediction.
[Post-fit checks](robustness.md) require a named single-outcome backdoor fit.

`fit` returns the fitted estimator. `predict` returns an outcome-mean
matrix `(n_patients, n_outcomes)`, including probabilities for supported
binary outcomes. `effect` returns a matrix of contrasts in the same shape
or a single effect column for effect-only estimators. It compares the
requested treatment to the reference on the outcome scale. Estimates of
observed-arm response do not by themselves identify a causal effect.

Use `get_params` and `set_params` for constructor settings. Composite
estimators use names such as `estimator__hidden_sizes` for nested settings.
For neural learners, `hidden_sizes` specifies layer widths,
`learning_rate` controls optimizer steps, `max_epochs` caps passes,
`batch_size` sets rows per update, and `patience` controls early stopping.
`weight_decay` is optimizer regularization. `device` is the PyTorch device
and `random_state` is the initialization or sampling seed.
`outcome_types` declares one kind per outcome when supported.

## Estimators

## SklearnSLearner

Fits a cloneable regressor on covariates and treatment features in one outcome model.

```python
SklearnSLearner(regressor=None, feature_transformer=None, outcome_types=None, random_state=0)
```

- **Runner names** — `sklearn-s`
- **Treatment support** — Binary and continuous treatment components.
- **Methods** — `fit`, `predict`, `effect`.

`regressor` supplies the outcome model and `feature_transformer` optionally transforms the joint covariate and action inputs.

[Source](../../catelib/methods/static/meta/sklearn_s_learner.py) · [Reference 1](https://openreview.net/forum?id=KPrzYB2IEj)

## SLearner

Fits one neural outcome model with covariates and the complete intervention vector as inputs.

```python
SLearner(hidden_sizes=(16,), outcome_types=None, learning_rate=0.001, weight_decay=0.0, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu')
```

- **Runner names** — `s`
- **Treatment support** — Binary and continuous treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/s_learner.py) · [Reference 1](https://arxiv.org/abs/1706.03461) · [Reference 2](https://arxiv.org/abs/2502.08282)

## HLearner

Uses a treatment-conditioned hypernetwork to generate parameters of the covariate-to-outcome network.

```python
HLearner(hidden_sizes=(16,), hypernet_sizes=(16,), treatment_embedding_dim=4, outcome_embedding_dim=4, outcome_types=None, learning_rate=0.001, weight_decay=0.0, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu')
```

- **Runner names** — `h`
- **Treatment support** — Binary and continuous treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/h_learner.py) · [Reference 1](https://arxiv.org/abs/2502.08282) · [Reference 2](https://github.com/jmdvinodjmd/HLearner)

## IndependentOutcomes

Clones one base estimator per outcome. The registered variants use S-learner and H-learner respectively.

```python
IndependentOutcomes(estimator=None, outcome_types=None, random_state=0)
```

- **Runner names** — `xs`, `xh`
- **Treatment support** — Treatment and outcome support follow the base estimator.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/meta/independent_outcomes.py) · [Reference 1](https://arxiv.org/abs/2502.08282)

## TLearner

Fits a separate outcome estimator for each observed joint binary action.

```python
TLearner(estimator=None, outcome_types=None, random_state=0)
```

- **Runner names** — `t`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/meta/t_learner.py) · [Reference 1](https://arxiv.org/abs/1706.03461)

## DRLearner

Cross-fits joint-arm propensities and outcome nuisances, then regresses arm-specific doubly robust pseudo-outcomes.

```python
DRLearner(n_splits=2, alpha=1.0, min_propensity=0.01, outcome_types=None, random_state=0)
```

- **Runner names** — `dr`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

`n_splits` sets the cross-fitting fold count. `alpha` regularizes the ridge models. `min_propensity` floors joint-arm probabilities.

[Source](../../catelib/methods/static/meta/dr_learner.py) · [Reference 1](https://arxiv.org/abs/2004.14497) · [Reference 2](https://github.com/py-why/EconML)

## XLearner

Imputes effects separately in each binary arm and combines the fitted effect functions by propensity.

```python
XLearner(outcome_model=None, effect_model=None, propensity_model=None, outcome_types=None, random_state=0)
```

- **Runner names** — `x-learner`
- **Treatment support** — One binary intervention and one continuous outcome.
- **Methods** — `fit`, `effect`.

`outcome_model` fits outcome means by arm. `effect_model` fits imputed effects. `propensity_model` supplies mixture weights.

[Source](../../catelib/methods/static/meta/x_learner.py) · [Reference 1](https://doi.org/10.1073/pnas.1804597116)

## RLearner

Fits a weighted regression for binary treatment effects after cross-fitting outcome and treatment nuisances.

```python
RLearner(outcome_model=None, effect_model=None, propensity_model=None, cv=3, outcome_types=None, random_state=0)
```

- **Runner names** — `r-learner`
- **Treatment support** — One binary intervention and one continuous outcome.
- **Methods** — `fit`, `effect`.

`outcome_model`, `propensity_model`, and `effect_model` control the two nuisance regressions and the final effect fit. `cv` sets the fold count.

[Source](../../catelib/methods/static/meta/r_learner.py) · [Reference 1](https://doi.org/10.1093/biomet/asaa076)

## CompositionalRegression

Uses regularized regression on treatment terms and treatment–covariate interactions.

```python
CompositionalRegression(order=2, alpha=1.0, outcome_types=None)
```

- **Runner names** — `ridge`
- **Treatment support** — Binary and continuous treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/structured/compositional_regression.py) · [Reference 1](https://arxiv.org/abs/1706.03461) · [Reference 2](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

## Deconfounder

Learns a substitute covariate from the treatment vector and passes it to an outcome estimator. A latent factor alone does not establish identification.

```python
Deconfounder(estimator=None, n_components=1, outcome_types=None, random_state=0)
```

- **Runner names** — `dec`
- **Treatment support** — Binary and continuous treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/deconfounder.py) · [Reference 1](https://arxiv.org/abs/1805.06826) · [Reference 2](https://github.com/ZhaozhiQIAN/Single-Cause-Perturbation-NeurIPS-2021)

## SCP

Composes single-cause perturbations in a specified order. The registered variants use DR-CFR and S-learner first stages respectively.

```python
SCP(estimator=None, outcome_types=None, treatment_order=None, random_state=0, first_stage='s')
```

- **Runner names** — `scp`, `scp-s`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/scp.py) · [Reference 1](https://github.com/ZhaozhiQIAN/Single-Cause-Perturbation-NeurIPS-2021)

## VSR

Uses a treatment VAE and a density-ratio network to reweight outcome estimation.

```python
VSR(estimator=None, outcome_types=None, latent_dim=2, width=16, max_epochs=50, batch_size=64, learning_rate=0.001, patience=10, max_weight=20.0, random_state=0, device='cpu')
```

- **Runner names** — `vsr`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/vsr.py) · [Reference 1](https://github.com/ZhaozhiQIAN/Single-Cause-Perturbation-NeurIPS-2021) · [Reference 2](https://arxiv.org/abs/2502.08282)

## CISINet

Learns covariate and treatment representations with pairwise balancing. Constructor inherited from CIHSINet.

```python
CISINet(hidden_sizes=(16,), representation_dim=8, embedding_dim=4, alpha=1.0, eta=0.6, barycenter_size=8, ot_iterations=20, outcome_types=None, learning_rate=0.001, weight_decay=1e-05, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu')
```

- **Runner names** — `cisi`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/cisi_net.py) · [Reference 1](https://causal-machine-learning.github.io/kdd2025-workshop/papers/8.pdf) · [Reference 2](https://arxiv.org/html/2608.22024v1#S0.SS3)

## CIHSINet

Learns a joint outcome model with treatment embeddings and barycentric transport balancing.

```python
CIHSINet(hidden_sizes=(16,), representation_dim=8, embedding_dim=4, alpha=1.0, eta=0.6, barycenter_size=8, ot_iterations=20, outcome_types=None, learning_rate=0.001, weight_decay=1e-05, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu')
```

- **Runner names** — `cihsi`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/cihsi_net.py) · [Reference 1](https://arxiv.org/abs/2608.22024) · [Reference 2](https://pythonot.github.io/)

## NCoRE

Models relations among treatment components in a shared outcome network. Constructor inherited from SLearner.

```python
NCoRE(hidden_sizes=(16,), outcome_types=None, learning_rate=0.001, weight_decay=0.0, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu')
```

- **Runner names** — `ncore`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/ncore.py) · [Reference 1](https://arxiv.org/abs/2103.11175)

## TECEVAE

Uses a latent outcome model with treatment embeddings. The marginal variant selects marginal prediction.

```python
TECEVAE(hidden_sizes=(16,), latent_dim=4, embedding_dim=4, prediction_samples=8, outcome_types=None, learning_rate=0.001, weight_decay=0.0, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu', inference='paper')
```

- **Runner names** — `tece`, `tece-marginal`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/tece_vae.py) · [Reference 1](https://doi.org/10.1145/3308558.3313744) · [Reference 2](https://github.com/AMLab-Amsterdam/CEVAE)

## TARNet

Uses a shared covariate representation and one head per observed binary arm. The CFR configuration adds a representation-balancing penalty.

```python
TARNet(hidden_sizes=(16,), representation_dim=8, balancing=0.0, outcome_types=None, learning_rate=0.001, weight_decay=0.0, batch_size=64, max_epochs=50, patience=10, random_state=0, device='cpu')
```

- **Runner names** — `tarnet`, `cfr`
- **Treatment support** — Binary treatment components.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/tarnet.py) · [Reference 1](https://arxiv.org/abs/1606.03976) · [Reference 2](https://github.com/clinicalml/cfrnet)

## CausalForest

Uses honest tree splits and independent leaf estimates for randomized binary treatment. It does not residualize confounding.

```python
CausalForest(n_estimators=100, min_samples_leaf=5, max_depth=None, n_jobs=1, outcome_types=None, random_state=0)
```

- **Runner names** — `causal-forest`
- **Treatment support** — One binary intervention and one continuous outcome.
- **Methods** — `fit`, `effect`.

[Source](../../catelib/methods/static/trees/causal_forest.py) · [Reference 1](https://doi.org/10.1080/01621459.2017.1319839)

## CausalForestDML

Cross-fits nuisances before estimating local treatment slopes. Numeric contrasts are linear in the fitted treatment basis.

```python
CausalForestDML(model_y='auto', model_t='auto', treatment_featurizer=None, discrete_treatment=False, cv=2, n_estimators=100, min_samples_leaf=5, max_depth=None, n_jobs=1, outcome_types=None, random_state=0)
```

- **Runner names** — `causal-forest-dml`
- **Treatment support** — Binary or numeric treatment columns. For one discrete binary arm, use `discrete_treatment=True`. One continuous outcome.
- **Methods** — `fit`, `effect`.

`model_y` and `model_t` are nuisance models. `cv` sets the number of cross-fitting folds. A cloneable `treatment_featurizer` defines the numeric basis.

[Source](../../catelib/methods/static/trees/causal_forest_dml.py) · [Reference 1](https://doi.org/10.1093/ectj/utx013)

## CausalPFN

Predicts conditional potential outcomes for one binary intervention using a saved transformer or episodic training.

```python
CausalPFN(checkpoint=None, device='cpu', outcome_types=None, width=64, heads=4, layers=2, training_steps=100, context_size=128, learning_rate=0.001, random_state=0)
```

- **Runner names** — `causal-pfn`
- **Treatment support** — One binary intervention and one continuous outcome.
- **Methods** — `fit`, `effect`.

`pretrain(tasks, *, n_features, checkpoint_path)` fits from simulation episodes and returns the path to the saved weights. See the [PFN guide](../learners.md#causalpfn-weights-and-training).

[Source](../../catelib/methods/static/foundation/causal_pfn.py) · [Reference 1](https://arxiv.org/abs/2506.07918) · [Reference 2](https://github.com/vdblm/CausalPFN)

## DCNet

Models a single continuous response to one to three simultaneous doses on the unit interval.

```python
DCNet(width=32, head_width=16, degree=2, knots=(1 / 3, 2 / 3), outcome_types=None, learning_rate=0.001, weight_decay=0.0, max_epochs=100, batch_size=64, patience=15, random_state=0, device='cpu')
```

- **Runner names** — `dc-net`
- **Treatment support** — Continuous doses only. One continuous outcome.
- **Methods** — `fit`, `predict`, `effect`.

[Source](../../catelib/methods/static/neural/dc_net.py) · [Reference 1](https://arxiv.org/abs/2305.19742) · [Reference 2](https://github.com/JSchweisthal/ReliableDosageCombi/blob/f781ab56bb044773ffe559f1686ea36ae8cee82a/src/models/dynamic_net.py)

## Constructor parameter glossary

| Parameter | Meaning |
| --- | --- |
| `estimator` | Cloneable base CATELib estimator. |
| `hypernet_sizes` | Hidden widths of the treatment-conditioned hypernetwork. |
| `treatment_embedding_dim` | Width of the learned treatment embedding. |
| `outcome_embedding_dim` | Width of each outcome embedding. |
| `order` | Maximum treatment interaction order in the regression features. |
| `alpha` | Ridge regularization strength, or balancing penalty weight for CISI/CIHSI. |
| `n_components` | Number of treatment-derived latent components. |
| `treatment_order` | Order in which intervention components are perturbed. |
| `first_stage` | First-stage method, `'s'` or `'dr-cfr'`. |
| `latent_dim` | Dimension of the latent representation. |
| `width` | Hidden width of the density-ratio network (VSR), dose network (DC-Net), or transformer (PFN). |
| `max_weight` | Upper cap on estimated density-ratio weights. |
| `representation_dim` | Dimension of the shared covariate representation. |
| `embedding_dim` | Dimension of the treatment embedding. |
| `eta` | Weight of the feature-distance term in the transport objective. |
| `barycenter_size` | Number of support points for the CIHSI transport barycenter. |
| `ot_iterations` | Transport solver iteration limit. |
| `prediction_samples` | Number of latent draws for marginal prediction. |
| `inference` | Select the implemented paper or marginal prediction mode. |
| `balancing` | Weight of the treatment-arm representation penalty. |
| `n_estimators` | Number of trees requested. |
| `min_samples_leaf` | Minimum rows per child in the splitting and estimation subsets. |
| `max_depth` | Maximum tree depth, or `None` to grow until no valid split remains. |
| `n_jobs` | Number of parallel workers for growing trees. |
| `checkpoint` | Path to local pretrained weights, or `None` to train from scratch. |
| `heads` | Attention heads per scratch transformer layer. |
| `layers` | Number of scratch transformer layers. |
| `training_steps` | Number of factual episode updates in scratch `fit`. |
| `context_size` | Maximum context rows per scratch training episode. |
| `head_width` | Hidden width of the dose-response prediction head. |
| `degree` | Polynomial degree of the dose basis. |
| `knots` | Locations of truncated-power basis knots on the unit dose interval. |

## HolisticFeatures

```python
HolisticFeatures(n_covariates, heterogeneity_weights=None)
```

This scikit-learn transformer fits on a matrix `Z = [X, T]`, where
`n_covariates` locates the first treatment column. `fit(Z, y=None)`
returns the transformer. `transform(Z)` returns the input with pairwise
action products and covariate-modulated interactions appended. For a
multi-covariate design with action pairs, supply one heterogeneity weight
per covariate. The semisynthetic paper uses simulator-provided weights.

[Source](../../catelib/methods/static/structured/holistic_features.py) ·
[Paper](https://openreview.net/forum?id=KPrzYB2IEj)

## Adversarial de-confounding

```python
DRCFRPlus(hidden_sizes=(16,), representation_dim=16, domain_weight=1.,
          reversal_strength=1., reversal_epochs=300, orthogonality=.01,
          outcome_types=None, learning_rate=.001, weight_decay=0.,
          batch_size=64, max_epochs=50, patience=10, random_state=0, device="cpu")
SNetPlus(...)  # Same constructor.
```

Both fit `(X, Y, treatment=T)` for one binary intervention and one
outcome. DRCFR+ learns three representations for instruments, shared
outcome features and confounders. SNet+ adds two arm-specific outcome
representations. A training-only assignment classifier receives a reversed
gradient path through the confounder representation. Use `predict` for
one conditional outcome mean per row and `effect` for the treatment
contrast.

`representation_dim` gives the width of each block. `domain_weight`
weights assignment loss. `reversal_strength` scales the reversed gradient
and `reversal_epochs` controls its schedule. `orthogonality` weights the
overlap and normalization penalty on representation weights.

[Source](../../catelib/methods/static/neural/adversarial.py) ·
[Paper](https://proceedings.mlr.press/v206/chauhan23a.html)

## HyperITE

```python
HyperTLearner(hidden_sizes=(16,), hypernet_sizes=(16,), task_embedding_dim=8,
              representation_dim=16, outcome_types=None, learning_rate=.001,
              weight_decay=0., batch_size=64, max_epochs=50, patience=10,
              random_state=0, device="cpu")
```

`HyperSLearner` and `HyperTARNet` have the same signature. HyperS generates
one outcome network that takes treatment as an input. HyperT generates one
network per arm. HyperTARNet generates the two outcome heads on a shared
representation of width `representation_dim`. All use learned task
embeddings of width `task_embedding_dim` and a generator with hidden
widths `hypernet_sizes`. Each exposes `fit`, `predict` and `effect` for
one binary action and one outcome.

```python
HyperMitNet(hidden_sizes=(16,), hypernet_sizes=(16,), task_embedding_dim=8,
            representation_dim=16, domain_weight=1., reversal_strength=1.,
            reversal_epochs=300, orthogonality=.01, outcome_types=None,
            learning_rate=.001, weight_decay=0., batch_size=64, max_epochs=50,
            patience=10, random_state=0, device="cpu")
```

HyperMitNet generates outcome and assignment heads on an adversarial
shared trunk. `HyperSNet` has the same signature and uses the
five-representation SNet+ architecture. The orthogonality penalty applies
to the multi-representation architecture.

```python
HyperRALearner(nuisance_model=None, effect_model=None, cv=2, min_propensity=.01,
               nuisance_epochs=50, outcome_types=None, random_state=0)
HyperDRLearnerPartial(...)  # Same constructor.
```

HyperRA regresses imputed response-adjusted effects. HyperDR uses DR
pseudo-outcomes and a shared generator for both outcome nuisances and
a propensity head. `cv` sets nuisance cross-fitting folds.
`nuisance_epochs` sets the default nuisance training budget. For HyperDR,
`min_propensity` clips propensities away from zero and one. Supply a
cloneable `effect_model` to replace the default MLP regressor. Custom
HyperDR nuisances need both outcome predictions and `propensity(X)`.
Both return one continuous-outcome contrast per row via `effect`.

[Source](../../catelib/methods/static/neural/hyperite.py) ·
[HyperITE paper](https://proceedings.mlr.press/v238/chauhan24a.html) ·
[Original code](https://github.com/jmdvinodjmd/HyperITE)
