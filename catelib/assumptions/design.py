"""Design audits requiring explicit timing, version or cluster information.

See Hernán and Robins, Causal Inference: What If, chapters 1–3.
Spillover definitions: https://pmc.ncbi.nlm.nih.gov/articles/PMC5837695/
The timing flags and peer summaries are descriptive CATELib checks.
"""

import pandas as pd
from ..identification.graph import names


def check_consistency(
    data, treatment, *, version=None, start=None, outcome_time=None, baseline_times=()
):
    """Return flags for mixed treatment versions, unknown times and ordering violations.

    Supply comparable timestamps or numeric times. A flag requires substantive
    review, as two versions can be equivalent for a particular outcome.
    """
    audit = pd.DataFrame(index=data.index)
    if version is not None:
        audit["unknown_version"] = data[version].isna()
        audit["multiple_versions"] = (
            data.groupby(list(names(treatment)), dropna=False)[version].transform(
                "nunique"
            )
            > 1
        )
    if start is not None:
        if outcome_time is None:
            raise ValueError("Supply outcome_time with start.")
        times = list(names(baseline_times))
        audit["missing_time"] = data[[start, outcome_time, *times]].isna().any(axis=1)
        audit["outcome_before_or_at_start"] = data[outcome_time] <= data[start]
        for col in times:
            audit[f"{col}_after_start"] = data[col] > data[start]
    elif outcome_time is not None or baseline_times:
        raise ValueError("Specify start for timing checks.")
    if audit.empty:
        raise ValueError("Supply version or timing columns.")
    return audit


def peer_exposure(data, treatment, *, cluster=None, network=None):
    """Average treatment of other cluster members or incoming network neighbours.

    Graph nodes must be patient index labels. Isolated individuals receive NaN.
    This describes potential exposure pathways without estimating spillovers.
    """
    if (cluster is None) == (network is None) or not data.index.is_unique:
        raise ValueError(
            "Supply unique patient indices and one cluster column or network."
        )
    t = data[list(names(treatment))].astype(float)
    if t.isna().any().any():
        raise ValueError("Treatments must be complete.")
    if cluster is not None:
        if data[cluster].isna().any():
            raise ValueError("Cluster labels must be complete.")
        groups = t.groupby(data[cluster])
        return (groups.transform("sum") - t) / (groups.transform("count") - 1).replace(
            0, float("nan")
        )
    if set(network) != set(data.index):
        raise ValueError("Network nodes must match the patient index.")
    neighbors = network.predecessors if network.is_directed() else network.neighbors
    return pd.DataFrame(
        [t.loc[[j for j in neighbors(i) if j != i]].mean() for i in data.index],
        index=data.index,
    )
