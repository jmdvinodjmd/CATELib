# ACTG 175 · Personalisation in a randomised clinical trial

Open [the executed notebook](actg175.ipynb) to read the analysis without downloading data.
To rerun from the repository, use `uv sync --extra notebooks`, select the project
kernel and execute the cells in order. Sections 1–5 form the main study. The
supplement explores weighting, matching, missingness, alternative adjustment,
trimming and sensitivity to hidden bias.

The analysis uses the four historical regimens in [Hammer et al. (1996)](https://doi.org/10.1056/NEJM199610103351501).
See the [speff2trial manual](https://cran.r-project.org/web/packages/speff2trial/speff2trial.pdf)
for variable definitions. The first run fetches the [Stanford teaching CSV](https://github.com/stanford-mse-125/book/tree/main/data/clinical-trial)
and verifies its digest before caching it locally. The repository excludes
`data/actg175/`. If the source changes, check the provenance, fields and row counts
before accepting a new digest. Only aggregate outputs are displayed.

The public extract contains 2,139 participants. The main outcome is the CD4
count at 20 ± 5 weeks. This demonstration neither replicates the original
trial's primary endpoint nor makes clinical recommendations. The original
[simulation notebook](../causal_identification/causal_identification.ipynb)
covers checks that require extra information, including measurement validation,
timestamps and peer networks.


## Reproducing the published comparison

[Zhang, Tsiatis and Davidian (2008)](https://doi.org/10.1111/j.1541-0420.2007.00976.x)
report the week-20 group means used for the notebook check. With the downloaded
table loaded as `trial`, use `trial.groupby("arms").cd420.mean().round(2)`.
The [verified CSV revision](https://github.com/stanford-mse-125/book/blob/9d9cdfa3597ca96807549a98d223e088d70376b3/data/clinical-trial/ACTG175.csv)
matches the notebook's SHA-256 digest. Credit the trial team, the
[speff2trial package](https://doi.org/10.32614/CRAN.package.speff2trial)
and the Stanford teaching copy when describing the data.
