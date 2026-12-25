"""Local Markov implications. Compare https://github.com/eeulig/dag-falsification.
This uses residual permutations, not a graph permutation ranking.

Related paper: Eulig et al., https://arxiv.org/abs/2305.09565
"""

import networkx as nx
import numpy as np
import pandas as pd
from ..identification import read_dag


def check_dag(data, dag, *, permutations=499, alpha=0.05, random_state=0):
    """Screen implied independences by partial correlations with Bonferroni correction.

    Assumes linear conditional means and exchangeable residuals. Approximate
    permutation p-values are exploratory, especially with discrete variables.
    """
    if permutations < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid permutation count or alpha.")
    g = read_dag(dag)
    observed = {n for n in g if not g.nodes[n]["latent"]}
    rng = np.random.default_rng(random_state)
    seen = set()
    rows = []
    for node in sorted(observed):
        parents = set(g.predecessors(node))
        if parents - observed:
            continue
        for other in sorted(observed - parents - nx.descendants(g, node) - {node}):
            key = (frozenset((node, other)), frozenset(parents))
            if key in seen:
                continue
            seen.add(key)
            given = tuple(sorted(parents))
            vals = data.loc[:, [node, other, *given]].to_numpy(float, na_value=np.nan)
            vals = vals[np.isfinite(vals).all(1)]
            design = np.column_stack([np.ones(len(vals)), vals[:, 2:]])
            r = p = np.nan
            if len(vals) > design.shape[1] + 2:
                residual = (
                    vals[:, :2]
                    - design @ np.linalg.lstsq(design, vals[:, :2], rcond=None)[0]
                )
                norms = np.linalg.norm(residual, axis=0)
                if min(norms) > 1e-12:
                    x, y = (residual / norms).T
                    r = x @ y
                    hits = sum(
                        abs(x @ rng.permutation(y)) >= abs(r)
                        for _ in range(permutations)
                    )
                    p = (1 + hits) / (1 + permutations)
            rows.append((node, other, given, len(vals), r, p))
    out = pd.DataFrame(rows, columns=["node", "other", "given", "n", "partial_r", "p"])
    out["adjusted_p"] = (out.p.astype(float) * len(rows)).clip(upper=1)
    out["rejected"] = out.adjusted_p < alpha
    return out
