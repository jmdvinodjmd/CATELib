# Learner and Metric Comparison

This example compares all compatible methods registered in CATELib. It uses
small simulations with one randomized binary intervention, two simultaneous
continuous doses and a mixed binary/continuous vector. Within each scenario,
all methods use the same patients and splits. The direct forest appears in
the randomized scenario, and DC-Net appears in the joint-dose scenario.

Open [the notebook](learner_and_metric_comparison.ipynb), or run the shell workflow from the repository root:

```bash
bash analyses/learner_and_metric_comparison/study.sh
```

The shell workflow calls the CATELib runner. The notebook shows dataset
construction, the patient splits, estimator constructors, search spaces,
model fitting, validation and test metrics, and plotting in separate cells. It uses CATELib's
shared estimators, tuner, metrics and result storage, and writes its own
outputs under `results/learner_and_metric_comparison/notebook/`. Set `run_fits = False`
to redraw the notebook's last completed selection. The shell workflow installs the locked dependencies before running.
For the notebook, run `bash analyses/learner_and_metric_comparison/setup.sh` from the
repository root and select **Python (CATELib)**. Learners omitted because
of treatment compatibility are listed below the results. In the binary
scenario, PFN trains from scratch by default. Set the notebook's `checkpoint`
or pass `--checkpoint /path/to/causalpfn_v0.pt` to use pretrained weights.
See the [learner guide](../../docs/learners.md) for checkpoint and training details.

The defaults use 240 patients, one evaluation seed and a small tuning search
where a search space and compatible criterion are available. The demo uses
fixed settings for PFN and for numeric forest comparisons.
Use `--n`, `--seeds`, `--methods`, `--scenario` and `--trials` to change the
run. Set `--trials 0` to use fixed settings for all learners. These settings
are intended for checking the workflow. Larger comparisons should vary the
simulation and use independent data replications.

Both workflows save `metric_scores.csv` with per-learner validation and test
scores, `metric_winners.csv` with the validation winners and their test
performance, and PNG and PDF figures. The notebook presents a complete
test and validation table per scenario, with learners as rows, metrics as
columns and fitting time in the test table. The plots compare individual
learners on test root-PEHE, policy regret, factual MSE and ATE error. The
single-binary validation plot compares R-loss, DR loss with T-learner
nuisances and DR-based Qini. See [metric formulas and sources](../../docs/metrics.md).

Within each scenario and seed, eligibility is determined for each metric.
Factual scores require outcome predictions. Binary proxy and discrete
policy scores apply to the single binary intervention. Brier score, binary
log loss and binary policy risk require a binary outcome, so they are
unavailable in these continuous-outcome examples. Oracle policy scores use
the declared finite intervention grid. The winner table keeps ties and
includes each metric's eligible learner count. Validation rankings are
descriptive when the same split was used to select hyperparameters.

To plot a completed shell run again:

```bash
bash analyses/learner_and_metric_comparison/study.sh --report-only path/to/study-folder
```

## Held-out calibration and ranking

The single-binary scenario also exports `binary_calibration.csv`,
`binary_toc.csv`, and `binary_autoc.csv`, with PDF and PNG figures.
The report uses the known randomisation probability and fits outcome
nuisances on the training split. Intervals are reported per fitted seed.
See the [validation API](../../docs/api/metrics.md#catelibmetricsvalidation).
