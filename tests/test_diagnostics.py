"""Small examples of supported marginals and unsupported joint actions."""

import numpy as np
import pandas as pd

from catelib.diagnostics import check_assumptions, overlap_weights


def test_joint_support():
    data = pd.DataFrame(
        dict(A=[0, 0, 1, 1], B=[0, 0, 1, 1], X=[0, 1, 0, 1], Y=[2, 1, 3, 4])
    )
    report = check_assumptions(
        data,
        treatment=["A", "B"],
        outcome="Y",
        adjustment=["X"],
        treatment_types=["binary", "binary"],
        actions=[[0, 0], [1, 1], [0, 1]],
        weights=np.ones(4),
    )
    assert report.support.observed_near_action.tolist() == [2, 2, 0]
    assert report.support.effective_n.tolist() == [2, 2, 0]
    assert report.common_support_fraction == 0
    assert report.local_counts.iloc[0].tolist() == [1, 2, 0]
    assert report.balance.smd.eq(0).all()


def test_mixed_support():
    data = pd.DataFrame(
        dict(
            A=[0, 0, 1, 1], D=[0.2, 0.2, 0.8, 0.8], X=[1, 1, 2, 2], Y=[2, 1, 3, np.nan]
        )
    )
    report = check_assumptions(
        data,
        treatment=["A", "D"],
        outcome="Y",
        dag="dag { X -> A; X -> Y; A -> Y; D -> Y }",
        treatment_types=["binary", "continuous"],
        actions=[[0, 0.2], [1, 0.8]],
        dose_tolerance={"D": 0.05},
        radius=0.1,
    )
    assert report.missing.loc["Y", "nonfinite"] == 1
    assert report.local_counts.values.tolist() == [[1, 0], [1, 0], [0, 0]]
    np.testing.assert_allclose(
        overlap_weights([[0.3, 0.7], [0.6, 0.4]], [0, 1]), [0.7, 0.6]
    )
