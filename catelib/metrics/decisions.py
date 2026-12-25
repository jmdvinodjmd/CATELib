"""General policy comparisons and empirical joint-action support.

Added for 'Causal AI for Personalised Treatments Needs a Holistic Approach',
https://openreview.net/forum?id=KPrzYB2IEj, supplementary simulation notebook.
Learned-policy value gaps can be negative; they are not oracle structural OIB.

Doubly robust policy evaluation: Dudík et al., https://arxiv.org/abs/1103.4601
Qini conventions: Mahajan et al., https://arxiv.org/abs/2211.01939
https://github.com/divyat09/cate-estimator-selection/blob/main/causal_estimators/metrics.py
"""
from collections import Counter
import numpy as np
import pandas as pd


def policy_value_gap(values, reference_values):
    a, b = np.asarray(values), np.asarray(reference_values)
    if a.shape != b.shape or a.size == 0:
        raise ValueError('Policy values need matching nonempty shapes.')
    return float(np.mean(a-b))


def decision_mismatch(decisions, reference_decisions):
    a, b = np.asarray(decisions), np.asarray(reference_decisions)
    if a.shape != b.shape or a.size == 0:
        raise ValueError('Decisions need matching nonempty shapes.')
    return float(np.mean(a != b))


def joint_action_support(training_actions, query_actions):
    """Observed joint-assignment frequency; intended for discrete actions."""
    counts = Counter(map(tuple, np.asarray(training_actions)))
    return np.asarray([counts[tuple(a)] for a in query_actions])


def support_groups(counts, n_groups=5):
    """Paper convention: rank(method='first'), then equal-frequency qcut.

    Equal support counts may enter different groups according to row order.
    Labels start at one, matching the supplementary analysis.
    """
    return np.asarray(pd.qcut(pd.Series(counts).rank(method='first'),
                              q=n_groups, labels=False))+1


def oracle_policy_value(chosen_values):
    """Mean true outcome under the policy, for any declared action space."""
    from catelib.metrics.factual import _aligned
    values, = _aligned(chosen_values, vector=True)
    return float(values.mean())


def policy_regret(chosen_values, optimal_values):
    """Oracle value minus policy value, evaluated on paired rows."""
    return policy_value_gap(optimal_values, chosen_values)


def policy_risk(value):
    """One minus policy value for a binary favourable outcome (Machlanski Eq. A5)."""
    if not np.isfinite(value):
        raise ValueError("Policy value must be finite.")
    return float(1 - value)


def observed_policy_value(y, observed_action, policy_action, policy_probability, *,
                          mean_at_policy=None, clip=None):
    """IPW or AIPW value of a fixed policy on discrete joint actions.

    policy_probability is P(A=policy_action|X) for each patient. Encode actions
    by discrete labels or pass row-wise vectors of discrete action components.
    Held-out mean_at_policy switches to AIPW. Higher is better for rewards.
    """
    from catelib.metrics.factual import _aligned
    y, p = _aligned(y, policy_probability, vector=True)
    observed, chosen = np.asarray(observed_action), np.asarray(policy_action)
    if observed.shape != chosen.shape or observed.ndim not in (1, 2) or len(observed) != len(y):
        raise ValueError("Provide aligned observed and policy actions.")
    if observed.ndim == 2 and observed.shape[1] == 0:
        raise ValueError("Provide at least one action component.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Policy probabilities must lie in [0, 1].")
    if clip is not None:
        if not 0 < clip < 1:
            raise ValueError("clip must lie in (0, 1).")
        p = np.maximum(p, clip)
    if np.any(p == 0):
        raise ValueError("The policy requires positive assignment probabilities.")
    match = observed == chosen
    if match.ndim == 2:
        match = match.all(axis=1)
    if mean_at_policy is None:
        return float(np.mean(match*y/p))
    _, mu = _aligned(y, mean_at_policy, vector=True)
    return float(np.mean(mu + match*(y-mu)/p))


def policy_dr_gain(policy_action, dr_effect):
    """Mahajan App. B DR value contrast against treating nobody, higher is better."""
    from catelib.metrics.factual import _aligned
    action, effect = _aligned(policy_action, dr_effect, vector=True)
    if not np.isin(action, [0, 1]).all():
        raise ValueError("The policy must choose 0 or 1.")
    return float(np.mean(action*effect))


def qini_score(estimated, pseudo_outcome, *, variant="paper"):
    """Mahajan targeting gain, using DR or targeted effects. Higher is better.

    The paper sums cumulative gains over percentile thresholds. The released
    benchmark uses 50 interior thresholds and subtracts one standard error.
    """
    from catelib.metrics.factual import _aligned
    tau, proxy = _aligned(estimated, pseudo_outcome, vector=True)
    centred = proxy - proxy.mean()
    if variant == "paper":
        thresholds = np.percentile(tau, np.arange(1, 101))
        return float(sum(centred[tau >= threshold].sum() for threshold in thresholds))
    if variant == "benchmark":
        grid = np.linspace(1, 99, 50)
        influence = np.zeros_like(proxy)
        for threshold, width in zip(np.percentile(tau, grid[:-1]), np.diff(grid)/100):
            selected = tau >= threshold
            influence += width*centred*(selected - selected.mean())
        return float(influence.mean() - influence.std()/np.sqrt(len(tau)))
    raise ValueError("Choose paper or benchmark.")
