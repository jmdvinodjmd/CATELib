# Compare CATE evaluation metrics

This example asks whether choosing a model by a validation metric also yields
accurate treatment effects on new patients. It uses one setting of CATELib's
composite simulator, three covariates, a binary intervention, a continuous
outcome, and 800 patients in each of five independent replications. The response
and assignment mechanisms are fixed across replications.

Each replication uses a shared 60/20/20 patient split. Four fixed S-learners
(linear, quadratic, shallow tree, and gradient boosting) are fitted once each.
The outcome and propensity models used for scoring are fitted on training
patients and shared across candidates. A separate subset of training patients
fits a small ridge fluctuation for the targeted scores. Matching pairs are
constructed within validation. The candidates compete on validation scores.
Simulation truth on the test split measures root-PEHE, ATE error, policy
value, and policy regret. Candidate ties are broken alphabetically when selecting
one model, and tied scores receive average ranks in the figure.

The comparison includes all 34 score entries mapped from Mahajan et al.'s
Table 7 and several later variants. This small study uses its own nuisance
models and fixed candidates. Its rankings are illustrative and can vary with
the simulation and evaluation protocol. See the [metrics guide](../../docs/metrics.md)
for definitions, attribution and differences from the reference benchmarks.

From the repository root:

```bash
uv sync --extra notebooks
bash analyses/metric_comparison/study.sh
```

Or open [analysis.ipynb](analysis.ipynb) and run its cells. Both workflows
use the same experiment functions, settings and saved results. Change
`--n`, `--seeds`, or `--output` on the command line, or edit the notebook's
settings cell. Matching replications are reused. The script prints the run
folder under `results/metric_comparison/`.

| File | Contents |
| --- | --- |
| `candidate_scores.csv` | Validation scores, rank and test performance for each candidate |
| `selected_models.csv` | Winner by seed and metric, with test performance and excess root-PEHE |
| `metric_summary.csv` | Average test performance and fraction selecting the best root-PEHE candidate |
| `metric_comparison.png` / `.pdf` | Mean ranks and excess test root-PEHE for representative criteria |

Excess test root-PEHE subtracts the best candidate's root-PEHE within the
same replication. This oracle reference describes how much accuracy selection
left on the table. For decision scores, inspect test policy regret as well.
Recreate all reports from saved scores with:

```bash
bash analyses/metric_comparison/study.sh --report-only path/to/run-folder
```
