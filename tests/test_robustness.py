"""Cheap checks on individual methods and a joint-action workflow."""

import numpy as np
import pandas as pd
from catelib import assumptions as design
from catelib import robustness as audit
from catelib.methods.static.meta.sklearn_s_learner import SklearnSLearner


def test_refits():
    x = np.linspace(-1, 1, 48)
    t = np.arange(48) % 2
    d = np.random.default_rng(2).uniform(size=len(t))
    data = pd.DataFrame(dict(X=x, T=t, D=d, Y=x + t + d, Control=x))
    train, test = data.iloc[:40], data.iloc[40:]
    model = SklearnSLearner().fit(
        data=train,
        treatment=["T", "D"],
        outcome="Y",
        dag="dag { X -> T; X -> Y; T -> Y; D -> Y }",
    )
    contrast = dict(treatment=[1, 0.75], reference=[0, 0.25])
    report = audit.check_robustness(
        model,
        train,
        test,
        **contrast,
        checks=[
            "placebo",
            "negative_control",
            "random_common_cause",
            "subsample",
            "bootstrap",
            "estimators",
            "adjustment",
            "sensitivity",
            "trimming",
        ],
        negative_outcome="Control",
        estimators={"linear": SklearnSLearner()},
        adjustment_sets={"valid": ["X"]},
        max_bias=0.2,
        support_scores=np.arange(8),
        thresholds=[0, 3],
        repeats=3
    )
    np.testing.assert_allclose(report.effects, 1.5)
    np.testing.assert_allclose(report.draws["negative_control"], 0, atol=1e-10)
    np.testing.assert_allclose(report.intervals.lower, 1.5)
    np.testing.assert_allclose(model.effect(data=test, **contrast), 1.5)
    assert report.trimming.n.tolist() == [8, 5]
    assert not report.sensitivity.includes_zero.any()
    assert report.recommendations["bootstrap"].agreement.eq(1).all()


def test_bounds():
    result = audit.marginal_sensitivity_bounds([0, 2, 1, 3], [0, 0, 1, 1], gamma=1)
    assert result.lower[0] == result.upper[0] == 1
    wide = audit.marginal_sensitivity_bounds([0, 2, 1, 3], [0, 0, 1, 1], gamma=2)
    np.testing.assert_allclose([wide.lower[0], wide.upper[0]], [0.5, 1.5])
    r = audit.recommendation_stability([[1, 2, 3]], [[[3, 2, 1]], [[1, 2, 3]]])
    assert r.agreement[0] == 0.5 and r.mean_predicted_loss[0] == 1


def test_design():
    x = np.arange(20)
    data = pd.DataFrame(dict(X=x, T=x % 2, Y=x**2, group=x // 2))
    assert design.peer_exposure(data, "T", cluster="group").T.values.tolist() == [
        (1 - x % 2).tolist()
    ]
    assert len(design.match_groups(data[["X"]], x % 2 == 0, x % 2 == 1)) == 10
    assert design.check_consistency(data, "T", version="group").multiple_versions.all()
    report = design.check_assumptions(
        data,
        treatment="T",
        outcome="Y",
        dag="dag { X -> Y; T -> Y }",
        checks="all",
        permutations=9,
        treatment_types=["binary"],
        actions=[[0], [1]],
    )
    assert len(report.graph_tests) == 1
    assert design.trim_overlap(report.propensity, 0.01).all()
    assert design.observation_weights(data[["X"]], x % 2)[::2].sum() == 0
    missing = data[["X", "Y"]].astype(float)
    missing.loc[1, "Y"] = np.nan
    for frame, _ in design.multiple_imputation(missing, draws=2):
        assert frame.notna().all().all()
    assert design.measurement_check(x, x)["rmse"] == 0
    np.testing.assert_allclose(
        design.regression_calibration(x[:, None], 2 * x).predict([[3]]), 6
    )
    assert np.isfinite(design.simex(x, np.mean, 1, repeats=2)["corrected"])
