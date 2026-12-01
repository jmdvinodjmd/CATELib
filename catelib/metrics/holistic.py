"""Paper-specific evaluation of joint, background and fixed-context decisions.

'Causal AI for Personalised Treatments Needs a Holistic Approach', Appendix B,
https://openreview.net/forum?id=KPrzYB2IEj; simulation supplement.
All estimators must already be fitted. Truth is used only for policy evaluation.
"""
from itertools import product
import numpy as np
from catelib.policies import select_joint_policy, select_focal_policy
from catelib.metrics.decisions import joint_action_support, support_groups


def evaluate_holistic(full_model, focal_model, data, train, test, *,
                       background=None, mc_samples=50, n_groups=5, fixed_context=0):
    X, A = data.X[test], data.treatment[test]
    joint = select_joint_policy(full_model, X, list(product([0, 1], repeat=A.shape[1])))
    focal = select_joint_policy(focal_model, X, [[0], [1]])[:, 0]
    context = A.copy() if fixed_context == 'observed' else np.full_like(A, fixed_context)
    fixed = select_focal_policy(full_model, X, context)
    vh = data.truth.predict(X, joint)
    if background is None:
        vb1 = data.truth.background_value(X, focal)
    else:
        rng = np.random.default_rng()
        rng.bit_generator.state = data.background_rng_state
        vb1 = background.expected_value(data.truth, X, focal, rng=rng, n_samples=mc_samples)
    vb2 = data.truth.predict(X, fixed)
    counts = joint_action_support(data.treatment[train], A)
    return dict(test_indices=test, joint_actions=joint, focal_actions=focal,
                fixed_actions=fixed, value_joint=vh, value_b1=vb1, value_b2=vb2,
                gap_b1=vh-vb1, gap_b2=vh-vb2,
                mismatch_b1=(joint[:, 0] != focal).astype(float),
                mismatch_b2=(joint[:, 0] != fixed[:, 0]).astype(float),
                support_count=counts, support_group=support_groups(counts, n_groups))
