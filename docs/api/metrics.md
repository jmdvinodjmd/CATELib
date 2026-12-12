# Metric API

[API index](README.md) · [Metric formulas and papers](../metrics.md)

Use the same evaluation rows, outcome, contrast and nuisance predictions
when comparing learners. A metric consumes arrays or a fitted estimator
as described below. It does not automatically establish identification
or independence of the supplied predictions.

## Array conventions

| Input | Meaning |
| --- | --- |
| `estimated`, `truth` | Estimated and known treatment effects for the same rows, action contrast and outcome. Truth-based metrics require a simulator or supplied ground truth. |
| `observed`, `predicted`, `probability`, `y` | Observed outcomes, factual fitted means or binary fitted probabilities for the same rows. |
| `treatment`, `propensity` in selection metrics | Binary observed action and estimated probability of action 1. Fit nuisances on separate rows or out of fold. |
| `mu0`, `mu1`, `marginal_mean` | Estimated conditional outcome means under action 0, under action 1, and marginal over the observed action given covariates, respectively. |
| `proxy`, `pseudo_outcome`, `dr_effect` | Row-aligned effect proxy, typically obtained from held-out nuisances and factual observations. |
| `interventions`, `reference` | Candidate joint action matrix and a reference action vector. Each column is one intervention component. |
| `policy_probability`, `mean_at_policy` | Joint probability of the action recommended for each row and fitted outcome mean under that action. |
| `clip`, `trim` | Clipping floors probabilities according to the selected method. Trimming drops rows, so it changes the scored sample. |
| `sample_weight`, `correction` in Q metrics | Nonnegative row weights and optional additive row-level adjustment on the Q scale. |
| `reference_scores`, `n_groups` | Predictions used to set quantile boundaries and the requested number of groups. Ties may produce fewer populated groups. |

Scalar selection scores take finite, one-dimensional arrays for one
outcome and contrast at a time. In
simulation, compare candidate actions over a common grid. For policy metrics
that use observed outcomes, specify an identified action policy and check
support. Exact matching of observed versus recommended treatment in IPW
policy value is for **discrete** actions.

## `catelib.metrics.factual`

### mean_squared_error

```python
mean_squared_error(observed, predicted)
```

Factual MSE (mu-risk) when scored at the observed action.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/factual.py) · [Definitions and references](../metrics.md)

### mean_absolute_error

```python
mean_absolute_error(observed, predicted)
```

Mean absolute difference between aligned observed and predicted outcomes.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/factual.py) · [Definitions and references](../metrics.md)

### brier_score

```python
brier_score(observed, probability)
```

Mean squared probability error for binary outcomes.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/factual.py) · [Definitions and references](../metrics.md)

### binary_log_loss

```python
binary_log_loss(observed, probability)
```

Binary negative log likelihood, clipping at machine epsilon.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/factual.py) · [Definitions and references](../metrics.md)

## `catelib.metrics.effects`

### evaluate

```python
evaluate(model, dgp, X, interventions, reference, holdout_pattern=None, allow_unsupported=False)
```

Return per-intervention/outcome errors; test truth is used only here.

Effects are relative to the same reference vector for every patient. These
are squared CATE errors, not errors against sampled binary/noisy outcomes.

- **Returns** — List of dictionaries, one per intervention and outcome. Includes reference and withheld flags, support status, mean MSE and CATE MSE.
- **Preference** — Lower errors.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### evaluate_interactions

```python
evaluate_interactions(model, dgp, X, reference, active_levels)
```

Second-order finite-difference effects; other components stay at reference.

For binary treatments this is the pair interaction contrast. For continuous
doses this is a finite dose contrast, NOT a cross-partial derivative.

- **Returns** — List of dictionaries keyed by pair of treatment columns and outcome. Estimates finite differences between the supplied reference and active levels.
- **Preference** — Lower interaction MSE.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### evaluate_policy

```python
evaluate_policy(model, dgp, X, interventions, utility_weights, treatment_costs=None)
```

Oracle regret over the supplied finite feasible intervention set only.

- **Returns** — Dictionary with the simulator value of the learned policy, oracle value, regret and number of grid candidates. Optional costs are per treatment component and utility weights are per outcome.
- **Preference** — Higher value and lower regret.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### cate_mse

```python
cate_mse(estimated, truth)
```

Mean squared effect error (Mahajan et al. 2024, Eq. 5).

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### cate_rmse

```python
cate_rmse(estimated, truth)
```

Root mean squared effect error (root-PEHE).

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### average_effect_error

```python
average_effect_error(estimated, truth)
```

Absolute mean-effect error for one contrast/outcome (ATE or ATT rows).

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### relative_excess_error

```python
relative_excess_error(error, oracle_error)
```

Mahajan et al. (2024), §5.1 normalized PEHE when both inputs are PEHE.

- **Returns** — Scalar relative excess over a strictly positive baseline error.
- **Preference** — Lower.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

### experimental_att_error

```python
experimental_att_error(estimated_on_treated, treated_outcomes, control_outcomes)
```

ATT error against a trial contrast (Machlanski et al. 2026, Eq. A3–A4).

Supply outcomes from the comparable treated and randomized control groups,
with effect estimates aligned to the treated group.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/effects.py) · [Definitions and references](../metrics.md)

## `catelib.metrics.selection`

### proxy_loss

```python
proxy_loss(estimated, proxy, *, loss='mse')
```

S/T/DR/R plug-in, matching, or pseudo-outcome loss with a supplied proxy.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### plugin_effect

```python
plugin_effect(mu0, mu1)
```

Mean outcome contrast from an S-learner or separate arm models.

- **Returns** — Array of contrasts with the aligned input shape.
- **Preference** — Intermediate output.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### x_pseudo_outcome

```python
x_pseudo_outcome(y, treatment, mu0, mu1, *, propensity=None)
```

X-score proxy. Default follows released code's observed-arm imputation.

With propensity supplied, use the weighted mixture printed in Appendix B.

- **Returns** — One proxy contrast per patient.
- **Preference** — Intermediate output.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### matching_pseudo_outcome

```python
matching_pseudo_outcome(X, y, treatment, *, n_neighbors=1)
```

Opposite-arm Euclidean matching, inverse-distance weights for k > 1.

- **Returns** — One proxy contrast per patient.
- **Preference** — Intermediate output.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### weighted_pseudo_outcome

```python
weighted_pseudo_outcome(y, treatment, propensity, *, mu0=None, mu1=None, clip=None)
```

IPW (no means) or DR (both means), with optional symmetric clipping.

- **Returns** — One proxy contrast per patient.
- **Preference** — Intermediate output.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### adaptive_pseudo_outcome

```python
adaptive_pseudo_outcome(y, treatment, propensity, mu0, mu1, *, method='dr', adjustment='switch', threshold=0.1)
```

Mahajan's IPW/DR Switch and CAB using the observed-arm propensity.

- **Returns** — One proxy contrast per patient.
- **Preference** — Intermediate output.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### targeted_effect

```python
targeted_effect(mu0, mu1, propensity, fluctuation, *, treatment=None)
```

Mahajan §4.2 targeted contrast using supplied fluctuation epsilon(X).

Passing observed treatment selects the released code's observed-arm
correction. Otherwise use the difference between both targeted means.

- **Returns** — One proxy contrast per patient.
- **Preference** — Intermediate output.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### influence_loss

```python
influence_loss(estimated, y, treatment, propensity, mu0, mu1, *, trim=None)
```

Mahajan App. B influence-corrected loss. The Clip variant trims rows.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### residual_loss

```python
residual_loss(estimated, y, treatment, marginal_mean, propensity, *, kind='r', clip=None)
```

R-risk, U-risk, or IPW R-risk (Doutreligne & Varoquaux, App. A.4).

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### r_score

```python
r_score(estimated, y, treatment, marginal_mean, propensity, *, baseline=None)
```

One minus R-loss relative to a constant-effect or supplied baseline.

- **Returns** — Scalar score.
- **Preference** — Higher.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### ipw_factual_loss

```python
ipw_factual_loss(y, predicted, treatment, propensity, *, clip=None)
```

Inverse-propensity-weighted factual MSE, divided by sample size.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### q_score

```python
q_score(estimated, pseudo_outcome, *, sample_weight=None, correction=None)
```

Yu & Sun Eq. 3. Supply IPW, DR or centred IPW pseudo-outcomes.

For location adjustment centre y by a constant before IPW; for R-style
adjustment centre by the held-out marginal outcome mean. The paper's exact
R-loss equivalence assumes a balanced randomized trial. The optional
correction supplies a control variate directly on the Q scale.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### q_approximate_mse

```python
q_approximate_mse(score, plugin)
```

Yu & Sun Remark 3.6, using the same rows as the unweighted Q-score.

- **Returns** — Scalar estimate on the MSE scale using the supplied plug-in.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

### calibration_error

```python
calibration_error(estimated, pseudo_outcome, *, n_groups=4, reference_scores=None)
```

Mahajan §4.3 weighted mean absolute error between group effects.

Supply training scores for the released implementation's bin boundaries.
Its reported calibration score is one minus this error.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/selection.py) · [Definitions and references](../metrics.md)

## `catelib.metrics.decisions`

### policy_value_gap

```python
policy_value_gap(values, reference_values)
```

Subtract reference values row by row and average the differences.

- **Returns** — Scalar mean value minus reference value.
- **Preference** — Depends on which policy is being compared.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### decision_mismatch

```python
decision_mismatch(decisions, reference_decisions)
```

Compute the fraction of coordinates that differ between equal-shaped decision arrays.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### joint_action_support

```python
joint_action_support(training_actions, query_actions)
```

Observed joint-assignment frequency; intended for discrete actions.

- **Returns** — Integer count per query action.
- **Preference** — Diagnostic.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### support_groups

```python
support_groups(counts, n_groups=5)
```

Paper convention: rank(method='first'), then equal-frequency qcut.

Equal support counts may enter different groups according to row order.
Labels start at one, matching the supplementary analysis.

- **Returns** — Integer reporting group per count, starting at one.
- **Preference** — Diagnostic.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### oracle_policy_value

```python
oracle_policy_value(chosen_values)
```

Mean true outcome under the policy, for any declared action space.

- **Returns** — Scalar score.
- **Preference** — Higher.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### policy_regret

```python
policy_regret(chosen_values, optimal_values)
```

Oracle value minus policy value, evaluated on paired rows.

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### policy_risk

```python
policy_risk(value)
```

One minus policy value for a binary favourable outcome (Machlanski Eq. A5).

- **Returns** — Scalar score.
- **Preference** — Lower.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### observed_policy_value

```python
observed_policy_value(y, observed_action, policy_action, policy_probability, *, mean_at_policy=None, clip=None)
```

IPW or AIPW value of a fixed policy on discrete joint actions.

policy_probability is P(A=policy_action|X) for each patient. Encode actions
by discrete labels or pass row-wise vectors of discrete action components.
Held-out mean_at_policy switches to AIPW. Higher is better for rewards.

- **Returns** — Scalar score.
- **Preference** — Higher.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### policy_dr_gain

```python
policy_dr_gain(policy_action, dr_effect)
```

Mahajan App. B DR value contrast against treating nobody, higher is better.

- **Returns** — Scalar score.
- **Preference** — Higher.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

### qini_score

```python
qini_score(estimated, pseudo_outcome, *, variant='paper')
```

Mahajan targeting gain, using DR or targeted effects. Higher is better.

The paper sums cumulative gains over percentile thresholds. The released
benchmark uses 50 interior thresholds and subtracts one standard error.

- **Returns** — Scalar score.
- **Preference** — Higher.

[Source](../../catelib/metrics/decisions.py) · [Definitions and references](../metrics.md)

## `catelib.metrics.holistic`

### evaluate_holistic

```python
evaluate_holistic(full_model, focal_model, data, train, test, *, background=None, mc_samples=50, n_groups=5, fixed_context=0)
```

Compare joint and focal policies against the simulator for the holistic modelling study.

- **Returns** — Dictionary of per-patient selected actions and oracle values for the paper-specific policy comparisons.
- **Preference** — Inspect policy value and regret in the paper workflow.

[Source](../../catelib/metrics/holistic.py) · [Definitions and references](../metrics.md)

## `catelib.metrics.validation`

### grouped_calibration

```python
grouped_calibration(predicted_effect, dr_scores, *, n_groups=4,
                    reference_scores=None, confidence=.95)
```

Group held-out patients by predicted treatment benefit. Pass one finite,
row-aligned vector for each of `predicted_effect` and `dr_scores`, for
the same outcome and intervention contrast. Supply `reference_scores`
to define cut points on a separate set of predictions. Groups with no
evaluation patients are omitted and equal predictions stay together.

Returns a DataFrame with the group index, sample size, mean predicted
effect, mean DR effect, standard error, and pointwise t interval. A
singleton group has no interval. When cut points come from the same
evaluation predictions, the intervals condition on the grouping. Use
independent rows and predictions from learners and nuisance models
that were fit without those rows.

[Source](../../catelib/metrics/validation.py) ·
[Grouped calibration reference](https://www.pywhy.org/EconML/_autosummary/econml.validate.DRTester.html)

### targeting_curve

```python
targeting_curve(predicted_effect, dr_scores, *, comparison=None,
                confidence=.95, n_resamples=500, random_state=0)
```

Rank patients by predicted treatment benefit. The targeting operator
characteristic (TOC) compares mean benefit among the top fraction with the
population mean. AUTOC is the empirical area under the TOC. Higher AUTOC
means the ranking concentrates more benefit at the top. Ties are averaged
within each score block. Pass a second ranking in `comparison` to return
the paired differences using the same patients and resamples.

Returns a `TargetingResult` with the `curve` table, `autoc`,
`standard_error` and `confidence_interval`. Use `n_resamples=0` for point
estimates only. The half-sample interval requires independent evaluation
rows and adequate overlap under the identifying assumptions for the inputs.
It measures evaluation-sample uncertainty for fixed fitted rules. Apply
the function to a supported discrete joint contrast by supplying its
corresponding DR scores.

[Source](../../catelib/metrics/validation.py) · [RATE paper](https://doi.org/10.1080/01621459.2024.2393466)
