# Evaluation metrics

[API reference](api/metrics.md)

Metric functions accept arrays and can be called directly with predictions from
any estimator. For scalar causal scores, pass one outcome and one contrast at
a time. Supply nuisance predictions from a separate fitting split or from
out-of-fold predictions on the scoring split. Reuse the same predictions and
scoring rows across candidates. The functions return scores without training the
candidate or accessing an evaluation dataset implicitly.

| Group | Module | Functions |
| --- | --- | --- |
| Factual prediction | `catelib.metrics.factual` | MSE, MAE, binary log loss, Brier score |
| Effect accuracy | `catelib.metrics.effects` | CATE MSE, root-PEHE, ATE/ATT error, relative excess error |
| Model selection without effect truth | `catelib.metrics.selection` | Plug-in and matching losses, X, IPW, DR, influence, targeted loss, R-loss/R-score, U-risk, weighted factual and R risks, Q, calibration |
| Treatment decisions | `catelib.metrics.decisions` | Oracle value/regret, policy risk, discrete IPW/AIPW value, DR value gain, Qini, decision mismatch |

For ATE error, supply all target-population rows to `average_effect_error`.
For ATT error with known effects, supply the treated rows and their reference
effects. For the Jobs trial definition, use `experimental_att_error` with
experimental treated/control outcomes. Apply
`relative_excess_error` to root-PEHE and the best candidate's root-PEHE to
obtain Mahajan's normalized PEHE. Prediction and effect losses can be used
with mixed treatment vectors. Binary observation-based metrics require a
binary action, or two explicitly defined discrete joint actions and a
scoring population appropriate to that contrast. Discrete policy value uses
the probability of the **joint** recommended action. It requires consistency,
exchangeability and overlap where the policy is evaluated. Exact-match IPW
is unsuitable for a deterministic continuous-dose policy.

For example, score a model using held-out predictions for the two arms:

```python
from catelib.metrics.selection import proxy_loss, weighted_pseudo_outcome

effect = model.effect(X_val, treatment=[1], reference=[0])[:, 0]
dr = weighted_pseudo_outcome(y_val, t_val, propensity, mu0=mu0, mu1=mu1)
score = proxy_loss(effect, dr)
```

The [learner and metric comparison](../analyses/learner_and_metric_comparison/README.md) shows how
these criteria rank the same learners and how the selected learners perform
on held-out test patients.

## Mahajan et al. metric variants

All 34 entries in Table 7 are represented by the following compositions.
S and T variants choose the corresponding set of nuisance outcome predictions.

| Table 7 family | Use | Entries |
| --- | --- | ---: |
| Value, Value DR, Value DR Clip | `observed_policy_value`; for DR, `policy_dr_gain` with ordinary or clipped DR proxy | 3 |
| Match | `proxy_loss(estimate, matching_pseudo_outcome(...))` | 1 |
| S and T | `proxy_loss(estimate, plugin_effect(mu0, mu1))` | 2 |
| X | `proxy_loss(estimate, x_pseudo_outcome(...))` | 1 |
| R | `residual_loss(...)` | 1 |
| Influence and Influence Clip | `influence_loss(...)`, optionally with `trim=.1` | 2 |
| IPW and IPW Clip | `proxy_loss` using `weighted_pseudo_outcome`, optionally with `clip=.1` | 2 |
| IPW Switch/CAB S/T | `proxy_loss` using `adaptive_pseudo_outcome(method="ipw", ...)` | 4 |
| DR S/T, unadjusted or clipped | `proxy_loss` using `weighted_pseudo_outcome` with S/T means | 4 |
| DR Switch/CAB S/T | `proxy_loss` using `adaptive_pseudo_outcome(method="dr", ...)` | 4 |
| TMLE S/T | `proxy_loss(estimate, targeted_effect(...))` | 2 |
| Calibration DR/TMLE S/T | `calibration_error(estimate, proxy)` with DR or targeted proxies | 4 |
| Qini DR/TMLE S/T | `qini_score(estimate, proxy)` with DR or targeted proxies | 4 |

For targeting, pass a held-out fluctuation prediction from the procedure
in §4.2. A weighted regression of factual residual divided by the clever
covariate on X, with squared clever-covariate weights, gives the paper's
fluctuation objective. The released code instead uses the marginal-outcome
residual for its forest fit and updates the effect with the observed-arm
clever covariate. Pass `treatment` to apply that update to a supplied
fluctuation. The library does not fit the benchmark's nuisance models.

X-score defaults to the released code's observed-arm imputation. Passing
propensity gives the printed Appendix B mixture. Calibration returns error
per patient. The printed count-weighted score is this error times the sample
size, and the code's score is one minus the error using training score
quantiles. Qini defaults to the paper formula. Use `variant="benchmark"`
for the released code's percentile integration minus one standard error.
Policy values and Qini are higher-is-better. For a loss-based selector,
negate them when the outcome is a reward. Use `policy_dr_gain` when comparing
gain relative to no treatment and `observed_policy_value(mean_at_policy=...)`
when estimating the absolute AIPW value of the policy.

## Later studies

- Doutreligne and Varoquaux's outcome and effect risks use factual MSE,
  `ipw_factual_loss`, `cate_mse`, `residual_loss` (R, U and IPW R), and
  `proxy_loss` with the IPW pseudo-outcome (W-risk). Their oracle versions
  use the same functions with true nuisances.
- Machlanski et al.'s matching and plug-in variants use `proxy_loss`
  with `loss="rmse"` or `loss="ate"`. Use `r_score` for normalized R-loss
  and pass the baseline predictions explicitly when using a linear baseline.
- Yu and Sun's Q variants use `q_score` with the IPW proxy, the DR proxy,
  or IPW applied to outcomes centred by the location constant or marginal
  outcome mean. `q_approximate_mse` adds the estimated reference term.
- Curth and van der Schaar's plug-in scores for S, T, DR and R use
  `proxy_loss` with predictions from the corresponding validation learner.
  Their pseudo-outcome R and DR scores use `residual_loss` and the DR proxy.

These functions compute per-model evaluation scores. Comparing how well a
selection criterion ranks models across datasets is a separate study-level
analysis.

## Sources

The formulas were implemented independently. The repositories below are
credited as references for benchmark conventions.

- Mahajan, Mitliagkas, Neal and Syrgkanis (ICLR 2024).
  [Paper, §4 and Appendix B](https://arxiv.org/html/2211.01939) ·
  [Reference metrics code](https://github.com/divyat09/cate-estimator-selection/blob/main/causal_estimators/metrics.py)
- Curth and van der Schaar (ICML 2023).
  [Paper](https://proceedings.mlr.press/v202/curth23b.html) ·
  [CATESelection](https://github.com/AliciaCurth/CATESelection)
- Doutreligne and Varoquaux (GigaScience 2025).
  [Paper, Table 1 and Appendix A.4](https://doi.org/10.1093/gigascience/giaf016) ·
  [Caussim reference scores](https://github.com/soda-inria/caussim/blob/main/caussim/estimation/scores.py)
- Yu and Sun (ICLR 2025). [Paper, §3](https://arxiv.org/html/2410.07021)
- Machlanski, Samothrakis and Clarke (Machine Learning 2026).
  [Paper, §4.2 and Appendix A](https://doi.org/10.1007/s10994-026-07140-9) ·
  [Experiment repository](https://github.com/misoc-mml/hyperparam-sensitivity)

## Held-out calibration and ranking

For a discrete contrast with valid, held-out DR scores,
`grouped_calibration` reports group effects and pointwise intervals.
`targeting_curve` reports the TOC curve, AUTOC and its half-sample
interval, with an optional paired ranking comparison. These metrics
complement the Mahajan Qini benchmark. [API reference](api/metrics.md#catelibmetricsvalidation) ·
[RATE paper](https://doi.org/10.1080/01621459.2024.2393466)
