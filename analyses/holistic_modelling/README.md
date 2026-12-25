# Holistic modelling experiments

CATELib implementation of **Causal AI for Personalised Treatments Needs a Holistic Approach**, [paper](https://openreview.net/forum?id=KPrzYB2IEj), Appendix B and supplementary notebook *Holistic approach - simulation.ipynb*. The experiments use CATELib’s `SklearnSLearner` with linear regression and gradient boosting.

## Research question

The paper studies **omitted intervention bias**: how restricting the actionable
intervention set can change treatment decisions and achievable outcomes, even
when effects for the included interventions are correctly identified. These
experiments compare optimising all interventions jointly with choosing only the
focal intervention under background or fixed co-interventions.

| Experiment | Synthetic | IHDP and ACIC |
|---|---|---|
| Value gap versus interaction strength | Nine scales, 0–2; overlap parameter 2 | Nine scales, 0–2 |
| Focal decision mismatch | Seven overlap settings, 0.5–4; interaction scale 1 | Nine interaction scales, 0–2 |
| Joint-action support | — | Five support groups; interaction scale 1 |
| Replications per setting | 10 | 10 |
| Models | A: engineered linear regression; B: gradient boosting | Same two model families |

Synthetic replications use 25,000 patients and two binary interventions. IHDP
uses five binary interventions and ACIC uses four, with patient counts determined
by their source tables. All experiments maximise a single simulated outcome.
The small `smoke` profile reduces the sample size and sweep grids for checking
execution; the `paper` profile contains the experimental settings above.

## Run

From the repository root:

```bash
uv sync --extra notebooks
bash analyses/holistic_modelling/study.sh
```

The default `paper` profile uses the full experimental settings. An optional `smoke` profile uses 200 synthetic patients, two values per sweep and one repetition for quick execution checks. The script fits both models, saves results, and exports PNG/PDF plots and CSV tables. Progress refreshes in an interactive terminal.

```bash
PROFILE=smoke bash analyses/holistic_modelling/study.sh
```

The default command runs the original synthetic settings: 25,000 patients, ten repetitions, nine interaction scales and seven overlap settings. To include all three datasets, supply the CSVs below and run:

```bash
PROFILE=paper INCLUDE_BENCHMARKS=1 bash analyses/holistic_modelling/study.sh
```

Alternatively open **analysis.ipynb**. Set `PROFILE` and `DATASETS` in the first code cell. The notebook independently generates data, constructs and fits estimators, evaluates decisions, saves results and plots them. It does not require a preceding script run. Both workflows share data, feature, policy, metric and storage implementations. Model parameters and grids are editable in `config.json`.

To regenerate one dataset/model's plots without fitting:

```bash
uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile paper --dataset synthetic --method A --report-only
```

## Comparisons and settings

- **Model A:** linear regression on the paper's engineered interactions, provided by `HolisticFeatures`. For semi-synthetic data, this explicitly uses the known DGP heterogeneity weights. It is an oracle-informed feature specification, not a learned representation.
- **Model B:** gradient boosting on raw patient and intervention features, with sklearn defaults and the replication seed.
- **Joint decision:** maximise predicted response over all binary intervention combinations.
- **B1:** separately fit a focal-only response model. Evaluate its decision under the true synthetic background mechanism or independent fitted logistic background models (50 Monte Carlo draws) for semi-synthetic data.
- **B2:** reuse the joint response model, optimise only the focal intervention. Other interventions are zero for synthetic data and each patient's observed context for IHDP/ACIC.

The paper’s experiments use a 60/40 patient train/test split, fixed hyperparameters and **no tuning or validation split**. The general estimator remains compatible with CATELib tuning; tuning would be a different experiment. Each replication regenerates synthetic data or semi-synthetic response parameters/noise. The seed schedules match the supplement.

Value gaps and focal decision mismatches are computed using simulated response truth. Learned-policy gaps can be negative and should not be described as the theoretical oracle structural OIB. Plots show replicate means and sample standard deviations, not confidence intervals; a single repetition has no SD ribbon. Support groups use training counts of the test patient's observed joint assignment and the supplement's rank-first quantiles, which can split tied counts.

## Required real-covariate files

Paths are configurable; data are not bundled or downloaded automatically.

| Dataset | Default local file | Required content |
|---|---|---|
| IHDP | `data/holistic/ihdp/sim.csv` | Binary `treat, prenatal, cig, booze, drugs`; remaining columns numeric covariates |
| ACIC | `data/holistic/acic/x.csv` | Covariates, including action-source columns `x_15, x_16, x_22` |
| ACIC assignment | `data/holistic/acic/zymu_1.csv` | Binary `z`, with exactly matching patient row order |

The supplement points to `py-why/EconML/econml/data/ihdp/sim.csv` and `BiomedSciAI/causallib/causallib/datasets/data/acic_challenge_2016` on GitHub. These source locations have not been verified as currently downloadable. Use the exact source tables from the study; differently formatted IHDP releases are not interchangeable. ACIC action labels in the supplement are modelling choices, not verified clinical meanings.

To match the supplement, IHDP's listed continuous covariates and ACIC's dummy-encoded covariates are standardised over the full population before splitting. Outcomes are simulated. This is not a claim about effects in the original clinical populations.

## Saved artifacts

`results/holistic_modelling/<profile>/` contains content-addressed caches, dataset/model selection lists and plots. Each replication saves split indices, patient-level actions, policy values, gaps, mismatches, support counts/groups, fit time and a checksum manifest. Cache identity includes data, configuration, estimator parameters, library source and numerical-library versions. Repeat calls reuse verified completed results; interrupted replications restart individually. Do not run two writers for the same configuration simultaneously.

The reporting function accepts explicit selection lists and rejects missing/corrupt results instead of silently mixing caches. The notebook can combine the selections across datasets without refitting. Real benchmark experiments require the source CSVs and have not been validated on those unavailable files.

## Paper reference

*Causal AI for Personalised Treatments Needs a Holistic Approach*.
[OpenReview manuscript](https://openreview.net/forum?id=KPrzYB2IEj).
Experiment specification: Appendix B and the supplementary notebook
*Holistic approach - simulation.ipynb*. The manuscript used for this
implementation is anonymised; author and publication details are not assigned here.

Plot labels follow the supplementary figures: “Holistic vs B1 (background)” and “Holistic vs B2” with the fixed context specified. Blue/orange curves and circular markers are consistent across figures. “OIB (value gap)” is the paper’s plot label; the plotted quantities are empirical learned-policy gaps.


## Dataset credits

The original studies are [IHDP, ICPSR 9795](https://www.icpsr.umich.edu/web/HMCA/studies/9795)
and [ACIC 2016, Dorie et al.](https://doi.org/10.1214/18-STS667).
See the [data and software credits](../../docs/credits.md) for the study-specific
sources. Cite the actual derived tables you obtain as well as the underlying studies.
