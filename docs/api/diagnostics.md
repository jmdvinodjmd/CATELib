# Checking causal assumptions before fitting

[Worked example](../../analyses/causal_identification/causal_identification.ipynb) · [Source](../../catelib/assumptions/checks.py)

Use training data to review a proposed contrast before estimating effects.
Keep the test set for evaluation. A plausible design can still have unmeasured
confounding. No combination of these checks proves a causal interpretation.

## check_assumptions

```python
from catelib.assumptions import check_assumptions

report = check_assumptions(
    train, dag=dag, treatment=["A", "Dose"], outcome="Y",
    treatment_types=["binary", "continuous"],
    actions=[[1, .75], [0, .25]],
    dose_tolerance={"Dose": .10},
    neighbors=50, radius=1.5, min_count=1,
)
print(report.support)
print(report.balance)
print(report.recommendations)
```

### Parameters

- **data** is a numeric DataFrame with one row per independent patient.
  Supply a DAG and names as in [identification](identification.md), reuse
  `identification=result`, or give treatment, outcome and adjustment names.
  For manual designs, specify `baseline` to exclude IDs, later variables and
  other columns unavailable at decision time.
- **actions** has one row per requested intervention. Include the reference
  when comparing effects. **treatment_types** follows the treatment order.
  Binary components match exactly. For continuous components, supply a
  positive half-width in original units for each name in **dose_tolerance**.
  All components must match on the same row.
- **neighbors** limits the number of other patients considered (default 50).
  **radius** limits Euclidean distance after standardising the union of
  personalisation and adjustment columns. The default has no distance cap.
  With no covariates, all other patients are compared. **min_count** is the
  minimum matching neighbours per action (default 1). Choose these settings
  before looking at outcomes. Compare several plausible settings.
- **weights** optionally supplies one nonnegative weight per original row for
  balance and effective sample sizes. Coverage always uses observed rows.

### Returns

An `AssumptionReport` with the identification result, nonfinite counts
(`missing`), requested action counts and local coverage (`support`), per-row
counts (`local_counts`) and the fraction covered for **every** requested action
(`common_support_fraction`). Numerical summaries exclude incomplete rows across
the selected features, treatments and outcomes. Review who is excluded.
Fewer than two complete rows raises ValueError. No rows are removed from the
input. Do not publish patient-level indices without appropriate safeguards.

`balance` compares disjoint action windows containing at least two patients
each. SMD is the difference of means divided by the square root of the
average raw within-group sample variance. The denominator stays fixed after
weighting. A nonzero difference with no variation gives infinite SMD.
An empty table means no eligible comparisons. Effective sample size is
(sum of weights)² / sum of squared weights, reported per window.
`recommendations` and `review` guide follow-up. Document the investigator's
answers, decisions and any changes to the population or intervention.

## Optional screens and explicit remedies

Import the following from `catelib.assumptions`. The default `checks="basic"`
keeps the original coverage and balance summaries. Add any subset of
`["graph", "propensity", "missingness"]` or use `checks="all"`. Review
`recommendations` for checks that cannot be computed. Remedies below always
require a separate call.

### Support and balance

- `check_overlap(data, **options)` returns the support table.
  `feasible_actions(report, min_count=1)` returns a patient-by-action mask
  based on nearby observations. This says nothing about clinical eligibility.
- `propensity_scores(X, treatment, folds=5, estimator=None)` uses stratified
  out-of-fold classification of **observed discrete tuples**. The default
  scales within each fold and fits logistic regression. Columns are ordered
  arm tuples. Alternative estimators must implement predict_proba. For mixed
  interventions, report.propensity covers the discrete part only.
  Inspect report.dose_correlations for marginal linear dependence as well.
- `trim_overlap(probabilities, minimum)` returns an inclusion mask. Applying
  it restricts the population. Keep the original analysis for comparison.
- `check_balance(features, groups, labels=None, weights=None)` accepts one
  boolean column per group. It returns SMD, a ratio of weighted population
  variances and a maximum absolute empirical CDF distance per feature and
  pair. These are descriptive. Zero variance can make ratios undefined.
  Use `plot_balance(report.balance)` and `plot_overlap(probabilities, observed_arm)`
  from catelib.plotting. Use integer column positions for observed_arm.
- `match_groups(features, treated, control, caliper=...)` returns treated
  and control row positions and standardised Euclidean distances. Matching
  uses replacement. Review discarded rows, reuse of controls and balance.
  Use meaningful scales, encode categories and exclude post-treatment data.

### Graph, timing and interference

- `check_dag(data, dag, permutations=499)` tests pairwise local Markov
  implications when all parents are observed. It permutes residuals of
  linear regressions on parents and reports approximate Bonferroni-adjusted
  p-values. Exchangeable residuals and linear conditional means are important.
  Interpret discrete-variable tests cautiously. Constant residuals and too
  few rows yield missing p-values. An empty table means no testable pairs.
  This differs from ranking graph permutations. See the [graph falsification
  paper and code](https://github.com/eeulig/dag-falsification).
- `check_consistency(data, treatment, version=..., start=..., outcome_time=...,
  baseline_times=[...])` flags version variation, missing times and ordering
  issues per row. Supply version or timing metadata explicitly.
- `peer_exposure(data, treatment, cluster=...)` or `network=...` describes
  others' mean treatment by component. Directed edges point toward the
  exposed patient. An isolated patient gets NaN. Review plausible spillovers
  before choosing a cluster or network design. This cannot test no interference.

### Missingness and measurement

- `check_missingness(data)` compares predictor means by missingness indicator.
  These patterns cannot distinguish all missingness mechanisms.
  `observation_weights(features, observed)` returns inverse observation
  probabilities for retained rows and zero elsewhere. Use complete predictors
  and justify conditional missing at random and observation positivity.
- `multiple_imputation(train, evaluation=..., draws=5)` yields pairs of
  imputed continuous tables using posterior iterative regression fitted on
  training rows. Use the same columns, exclude unavailable evaluation outcomes,
  and fit each draw separately. Pool uncertainty using a method appropriate
  for the estimator. Do not apply this continuous model to binary actions.
- `measurement_check(measured, reference)` returns paired bias, RMSE and
  correlation. `regression_calibration(validation_features, reference)` fits
  a linear calibration regression for a continuous measurement in a validation
  sample. Verify that the calibration relationship transfers.
- `simex(measured, estimate, error_sd)` adds Gaussian noise at increasing
  variances and extrapolates a quadratic to zero measurement error. Supply
  a scalar estimator callback and a known independent additive error SD.
  Review the returned curve. The extrapolation can be unstable.

## How to investigate and respond

The table combines implemented screens with study design advice. See the
function list below for the methods CATELib provides. After fitting, use
[robustness checks](robustness.md) to examine sensitivity to assumptions.

| Concern | What to look for | Possible response and consequence |
|---|---|---|
| Consistency and timing | Are intervention versions, dose units, start times and outcome horizons comparable? Does one action affect another? | Define versions, align eligibility and time zero, or use a sequential design for ordered actions. [Hernán and Robins](https://www.hsph.harvard.edu/miguel-hernan/wp-content/uploads/sites/1268/2024/01/hernanrobins_WhatIf_2jan24.pdf) |
| Joint positivity | Compare raw and local counts for the exact contrast. Inspect conditional arm probabilities for discrete treatments and conditional dose distributions for continuous treatments. Marginal ranges can conceal joint gaps. | Distinguish impossible assignments from rare ones using eligibility rules. Collect observations for sparse regions, restrict the population, or choose a feasible intervention. Restriction and intervention changes alter the question. [Petersen et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4107929/) · [Antonelli and Zigler](https://arxiv.org/abs/2401.17385) |
| Dose extrapolation | Check local support at several widths. A point outside the observed dose range can still be close to its edge. Examine joint geometry and dose density separately. | Avoid interpreting nearby observations as direct evidence at the exact dose. Consider feasible dose shifts. [Continuous exposure diagnostics](https://pmc.ncbi.nlm.nih.gov/articles/PMC12279005/) |
| Imbalance and unstable weights | Compare SMDs, distributions, interactions and effective sample sizes before and after weighting. For continuous doses also inspect weighted dose–covariate dependence. | Review treatment models, matching and nonlinear terms. Recheck balance on the same design. Weight clipping can introduce bias. Raw imbalance alone does not imply failed regression adjustment. [cobalt guide](https://cran.r-project.org/web/packages/cobalt/vignettes/cobalt.html) |
| Incorrect graph | Check implied conditional independences when the DAG has testable implications. Account for sample size, multiple tests and latent variables. | Investigate timing, omitted variables and measurement errors with domain experts. Avoid choosing arrows solely to obtain a favourable test. [DoWhy falsification](https://www.pywhy.org/dowhy/v0.11.1/example_notebooks/gcm_falsify_dag.html) |
| Hidden confounding | Use a credible negative-control outcome or exposure sharing the suspected bias mechanism. A null result cannot establish exchangeability. | Seek better measurements, revise the design or report sensitivity bounds. [Negative controls](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/) · [B-Learner for binary CATE bounds](https://proceedings.mlr.press/v202/oprescu23a.html) |
| Interference | Could other patients' treatments affect outcomes through families, clinics or networks? | Define exposure to peers and consider spillover or partial-interference estimands. Clustered errors alone cannot remove spillover bias. [Spillover designs](https://pmc.ncbi.nlm.nih.gov/articles/PMC5837695/) |
| Missingness, selection and measurement | Compare missingness across actions and baseline groups. Review recruitment, follow-up and validation records. | Consider multiple imputation or inverse observation weights under justified assumptions. Assess remaining selection bias and validate measurements. [Missingness weights](https://pmc.ncbi.nlm.nih.gov/articles/PMC9082798/) · [Measurement error](https://pmc.ncbi.nlm.nih.gov/articles/PMC4723683/) |

The neighbourhood screen is a CATELib descriptive heuristic. It does not
implement a formal test from the cited papers. Results depend on scaling,
dimension, covariate choice and local sample size. For personalised policies,
inspect the specific actions offered to each subgroup. A global percentage
can conceal unsupported decisions for a minority of patients.

## overlap_weights

For mutually exclusive **discrete** arms, including observed binary combinations,
supply a positive probability matrix of shape (patients, arms) and zero-based
integer indices for factual arms. Prefer out-of-fold probabilities. All
columns must represent observed arms. Never add a fictitious probability
to an impossible action.

```python
from catelib.assumptions import overlap_weights

w = overlap_weights(probabilities, observed_arm)
weighted = check_assumptions(
    train, identification=result, actions=[[0], [1]],
    treatment_types=["binary"], weights=w,
)
print(weighted.balance)
print(weighted.support)
```

The returned weights are proportional to the reciprocal of the factual
propensity times the reciprocal of the sum of inverse arm probabilities.
This targets the overlap population. It cannot restore missing support for
the original population. The helper does not refit learners, alter the data
or support continuous dose windows. See [Li and Li (2019)](https://doi.org/10.1214/19-AOAS1282).
