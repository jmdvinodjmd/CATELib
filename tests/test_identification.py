"""Tiny, deterministic checks for static identification and training."""

import inspect
import numpy as np
import pandas as pd
from unittest import TestCase
from catelib.identification import identify, resolve_inputs
from catelib.run import METHODS, HLearner, SklearnSLearner, IndependentOutcomes

DAG = "digraph { C -> A; C -> Y; A -> Y; B -> Y; D -> Y }"


def test_graph():
    assert identify(DAG, ["A", "D"], "Y", personalisation="adjustment").adjustment == (
        "C",
    )
    assert identify("digraph { T -> Y }", "T", "Y").adjustment == ()
    latent = "dag { U [latent]; U -> A; U -> Y; A -> M; M -> Y; Z -> A }"
    r = identify(latent, "A", "Y")
    assert (
        r.strategy == "unresolved" and r.instruments == ("Z",) and r.mediators == ("M",)
    )
    collider = (
        "digraph { U [latent]; V [latent]; U -> A; U -> C; V -> C; V -> Y; A -> Y }"
    )
    assert identify(collider, "A", "Y").strategy == "unresolved"
    assert identify(collider, "A", "Y", personalisation=None).adjustment == ()
    with TestCase().assertRaises(ValueError):
        identify("digraph { A -> Y; Y -> A }", "A", "Y")


def test_named():
    for constructor in METHODS.values():
        assert "data" in inspect.signature(constructor().fit).parameters
    frame = pd.DataFrame(
        np.random.default_rng(3).random((40, 5)), columns=list("ABCYD")
    )
    frame.A = (frame.A > 0.5).astype(float)
    r = identify(DAG, ["A", "D"], "Y")
    for model in (
        SklearnSLearner(),
        HLearner(max_epochs=1),
        IndependentOutcomes(SklearnSLearner()),
    ):
        a = resolve_inputs(model, data=frame, identification=r)
        model.fit(a.X, a.Y, treatment=a.T)
        expected = model.predict(a.X, treatment=[1, 0.5])
        model.fit(data=frame, identification=r)
        np.testing.assert_allclose(
            model.predict(data=frame[["C", "B"]], treatment=[1, 0.5]), expected
        )
        assert model.effect(
            data=frame, treatment=[1, 0.5], reference=[0, 0.2]
        ).shape == (40, 1)
        model.fit(a.X, a.Y, treatment=a.T)
        assert model.input_schema_ is None
    with TestCase().assertRaisesRegex(ValueError, "marginalisation"):
        model.fit(
            data=frame,
            dag=DAG,
            treatment=["A", "D"],
            outcome="Y",
            personalisation=["B"],
        )


def test_effect_only():
    from catelib.methods.static.meta.r_learner import RLearner
    from sklearn.linear_model import LinearRegression

    frame = pd.DataFrame(dict(C=np.linspace(0, 1, 40), A=[0, 1] * 20))
    frame["Y"] = frame.C + frame.A
    model = RLearner(outcome_model=LinearRegression(), effect_model=LinearRegression(), cv=2)
    model.fit(data=frame, treatment="A", outcome="Y", adjustment=["C"])
    assert model.effect(data=frame, treatment=[1], reference=[0]).shape == (40, 1)
