# Post-fit robustness and sensitivity

[Worked example](../../analyses/causal_identification/causal_identification.ipynb) · [Source](../../catelib/robustness/)

Use [assumption checks](diagnostics.md) to examine the study design before
fitting. After fitting, hold the evaluation patients and intervention contrast
fixed while varying the analysis. Choose checks and bias budgets before
inspecting final results.

## check_robustness

```python
from catelib.robustness import check_robustness
from catelib.plotting import plot_robustness

report = check_robustness(
    model, data=train, evaluation_data=test,
    treatment=[1, .75], reference=[0, .25],
    checks=["placebo", "subsample", "bootstrap", "sensitivity"],
    repeats=20, random_state=7, max_bias=.25,
)
print(report.summary)
plot_robustness(report)
```

### Inputs and outputs

Use a named, single-outcome backdoor fit, its training table, and a separate
evaluation table containing the fitted baseline features. Treatment and
reference follow the fitted action order. Supply any additional features for
alternative adjustment sets. The model must support the requested contrast.
Original array fits lack the names required by this interface.

Each refit clones the learner's configuration. Any internal validation split
is recreated by the clone. An externally supplied validation set or custom
training procedure is not replayed. Keep evaluation patients independent.
Missing arms or incompatible learners can cause a refit error. Check those
failures before drawing conclusions. No automatic retries or dropped refits.

The returned RobustnessReport holds original patient effects, a summary,
refit predictions in `draws[name]` (runs × patients), pointwise intervals,
sensitivity bounds, trimming summaries and patient-level recommendation
stability. The original estimator remains unchanged. Save patient-level data
only in an appropriate location. For example, export the aggregate summary
with `report.summary.to_csv("robustness.csv", index=False)`.

### Checks

Select checks explicitly. The default runs placebo and subsampling with
10 repeats each. The example uses 20 repeats for speed. Increase repeats
for analysis and assess Monte Carlo stability.

| Name | Calculation and interpretation |
|---|---|
| placebo | Permute whole action vectors across patients, preserving dependencies among components. Inspect deviations from zero. Permutation destroys assignment dependence on covariates and is a descriptive control. |
| negative_control | Refit once with a prespecified `negative_outcome` column excluded from features. Choose a plausible shared bias mechanism, compatible outcome type and no causal effect. Compare against zero on the control's own scale. |
| random_common_cause | Add an independent random feature to training and evaluation data. Large shifts indicate sensitivity to irrelevant features. The feature does not simulate a genuine hidden common cause. |
| subsample | Refit on fraction 0.8 by default without replacement. Assess dependence on the training sample. |
| bootstrap | Resample training rows with replacement. Compute pointwise percentile limits at `confidence=.95` by default. |
| estimators | Pass `estimators={"name": learner}` to compare model specifications on the same rows. |
| adjustment | Pass `adjustment_sets={"name": ["C", "V"]}`. Each proposed set is verified against the original DAG. The alternative learner conditions on that set. Changing conditioning variables may change the CATE itself. |
| trimming | Supply aligned evaluation `support_scores` and `thresholds`. Summarise fixed effects above each cutoff. The target population changes. |
| sensitivity | Specify `max_bias` in outcome units for a pointwise bias envelope. |

For placebo and negative controls the summary uses mean absolute distance
from zero. Agreement is inapplicable. Other refit checks compare predictions
with the original learner. Means can conceal opposite changes across patients.
These checks follow ideas in [DoWhy refutation](https://www.pywhy.org/dowhy/main/user_guide/effect_inference/refute.html)
and [negative controls](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/).
They do not establish causality or produce formal randomisation tests.

### Independent functions

- `refit_effects(model, data, evaluation_data, treatment=..., reference=...,
  method=..., repeats=...)` returns the draw matrix. Use singular method names
  `estimator` and `adjustment` for one alternative. `placebo_test` and
  `negative_control_test` provide direct calls.
- `bootstrap_intervals(draws, confidence=.95)` reuses saved bootstrap draws.
  The ordinary patient bootstrap assumes independent sampling. Establish
  estimator-specific validity before interpreting limits as confidence
  intervals. Nonsmooth estimators, sparse support, clustered observations
  and adaptive selection may require other methods. These limits exclude
  uncertainty from causal assumptions and are not simultaneous bands.
- `trimming_sensitivity(effects, scores, thresholds)` returns retained counts
  and means. Obtain scores without using evaluation outcomes.
- `recommendation_stability(scores, alternatives, feasible=..., maximize=True,
  tolerance=0)` accepts original utilities (patients × actions), alternative
  utilities (runs × patients × actions) and an optional feasibility mask.
  The first optimal action breaks ties. Inspect the tie flag. Agreement counts
  refits where the original choice is within tolerance of optimal. Predicted
  loss is the refit's utility gap, not observed policy regret. For two actions,
  the combined report uses utilities zero and the predicted contrast, in
  reference then treatment order. For many actions use a common utility scale
  including relevant costs.

## Hidden confounding

`sensitivity_bounds(effects, max_bias)` reports effect ± a user-specified
maximum absolute contrast bias. The tipping bias is the absolute fitted
effect. Justify the scale externally. The data cannot identify this budget.

`marginal_sensitivity_bounds(outcome, treated, gamma=..., strata=...)`
accepts binary treatment, a numeric outcome and optional discrete baseline
strata with both arms represented. For a pair of joint discrete actions,
explicitly restrict to those two arms and define the population accordingly.
Within each stratum, assume the treatment odds conditional on hidden factors
differ by at most a factor Gamma from the observed odds. For arm proportion
p, the empirical normalised weights lie between p + (1-p)/Gamma and
p + (1-p)Gamma. Assign the excess weight to each outcome tail in turn.
Subtract opposite arm limits to form a contrast envelope. Gamma one recovers
the unadjusted within-stratum mean difference. Sparse strata give unstable
limits. No sampling uncertainty is included.

This is a discrete-stratum plug-in calculation under the marginal sensitivity
model discussed by [Oprescu et al. (2023)](https://proceedings.mlr.press/v202/oprescu23a.html).
It does not reproduce B-Learner or extend the binary odds formula to continuous
doses. For mixed actions the generic bias envelope remains available.
