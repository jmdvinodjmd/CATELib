"""General policy comparisons and empirical joint-action support.

Added for 'Causal AI for Personalised Treatments Needs a Holistic Approach',
https://openreview.net/forum?id=KPrzYB2IEj, supplementary simulation notebook.
Learned-policy value gaps can be negative; they are not oracle structural OIB.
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
