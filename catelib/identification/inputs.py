"""Bind a causal question to a learner without fitting it."""

from dataclasses import dataclass
import numpy as np
from .graph import names
from .identification import Identification, identify


@dataclass
class Inputs:
    X: object
    Y: object
    T: object
    validation_data: object = None
    identification: Identification | None = None
    schema: tuple | None = None
    W: object = None
    Z: object = None
    M: object = None


def columns(data, keys):
    if not data.columns.is_unique or not set(keys) <= set(data.columns):
        raise ValueError(f"Expected unique columns including {keys}.")
    values = data.loc[:, list(keys)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Named inputs must be finite numeric values.")
    return values


def query_features(model, X, data):
    if data is None:
        return X
    if X is not None or getattr(model, "input_schema_", None) is None:
        raise ValueError("Use data alone after a named fit.")
    return columns(data, model.input_schema_)


def resolve_inputs(
    model,
    X=None,
    Y=None,
    *,
    treatment=None,
    data=None,
    outcome=None,
    validation_data=None,
    identification=None,
    dag=None,
    adjustment=None,
    personalisation="all",
    strategy="auto",
    instruments=None,
    mediators=None,
    baseline=None,
    **graph_options,
):
    """Return Inputs for array, analyst-specified or DAG-based training.

    Named inputs use numeric DataFrames. In manual mode supply baseline
    columns explicitly or restrict the table to eligible decision variables.
    """
    if data is None:
        if (
            X is None
            or Y is None
            or treatment is None
            or any(
                x is not None
                for x in (
                    dag,
                    outcome,
                    identification,
                    adjustment,
                    instruments,
                    mediators,
                    baseline,
                )
            )
            or graph_options
            or strategy != "auto"
            or personalisation != "all"
        ):
            raise ValueError("Use X, Y and treatment arrays alone or supply data.")
        return Inputs(X, Y, treatment, validation_data)
    if X is not None or Y is not None:
        raise ValueError("Do not mix arrays and named data.")
    t, y = names(treatment), names(outcome)
    if identification is not None:
        r = identification
        if (
            t
            and t != r.treatment
            or y
            and y != r.outcome
            or dag is not None
            or any(
                a is not None for a in (adjustment, baseline, instruments, mediators)
            )
            or graph_options
            or personalisation != "all"
            or strategy != "auto"
        ):
            raise ValueError("Use saved identification without overriding roles.")
    elif dag is not None:
        r = identify(
            dag,
            t,
            y,
            adjustment=adjustment,
            personalisation=personalisation,
            strategy=strategy,
            instruments=instruments,
            mediators=mediators,
            baseline=baseline,
            **graph_options,
        )
    else:
        if graph_options or not t or not y or set(t) & set(y):
            raise ValueError(
                "Specify distinct treatment and outcome columns. Graph options require a DAG."
            )
        z, m, s = names(instruments), names(mediators), names(adjustment)
        if strategy == "auto":
            strategy = "backdoor"
        if strategy == "backdoor" and (adjustment is None or z or m):
            raise ValueError(
                "Specify adjustment (possibly []) and use a matching strategy."
            )
        excluded = set(t + y + z + m)
        available = (
            names(baseline)
            if baseline is not None
            else tuple(c for c in data if c not in excluded)
        )
        v = (
            available
            if personalisation == "all"
            else s if personalisation == "adjustment" else names(personalisation)
        )
        if excluded & set(v + s) or not set(v + s) <= set(available):
            raise ValueError("Check baseline and adjustment roles.")
        r = Identification(
            t,
            y,
            s,
            v,
            strategy,
            z,
            m,
            reason="Analyst-specified roles, no graph checks.",
        )
    if r.strategy not in getattr(model, "supported_strategies", ("backdoor",)):
        raise ValueError(f"{type(model).__name__} cannot use {r.strategy}. {r.reason}")
    if r.graph is not None:
        missing = {n for n, a in r.graph.nodes(data=True) if not a["latent"]} - set(
            data
        )
        if missing:
            raise ValueError(f"Missing observed nodes: {sorted(missing)}")
    features = r.personalisation
    controls = tuple(n for n in r.adjustment or () if n not in features)
    if r.strategy in ("iv", "frontdoor") and r.graph is not None:
        raise ValueError(
            "Graphical candidates require a strategy-specific estimand before fitting."
        )
    if not features or controls and not getattr(model, "separate_adjustment", False):
        raise ValueError(
            "This learner needs a nonempty CATE feature set including adjustment. "
            "The requested target requires marginalisation."
        )

    def arrays(frame):
        return (
            columns(frame, features),
            columns(frame, r.outcome),
            columns(frame, r.treatment),
        )

    X, Y, T = arrays(data)
    from catelib.methods.static._inputs import validate_treatment

    validate_treatment(model, T)
    if getattr(model, "estimator", None) is not None:
        validate_treatment(model.estimator, T)
    if validation_data is not None and hasattr(validation_data, "columns"):
        validation_data = arrays(validation_data)
    return Inputs(
        X,
        Y,
        T,
        validation_data,
        r,
        features,
        columns(data, controls) if controls else None,
        columns(data, r.instruments) if r.strategy == "iv" else None,
        columns(data, r.mediators) if r.strategy == "frontdoor" else None,
    )


def fit(
    self,
    X=None,
    Y=None,
    *,
    treatment=None,
    validation_data=None,
    data=None,
    outcome=None,
    dag=None,
    adjustment=None,
    personalisation="all",
    strategy="auto",
    identification=None,
    instruments=None,
    mediators=None,
    baseline=None,
    **graph_options,
):
    """Fit arrays or a named table. See catelib.identification.resolve_inputs."""
    inputs = resolve_inputs(
        self,
        X,
        Y,
        treatment=treatment,
        validation_data=validation_data,
        data=data,
        outcome=outcome,
        dag=dag,
        adjustment=adjustment,
        personalisation=personalisation,
        strategy=strategy,
        identification=identification,
        instruments=instruments,
        mediators=mediators,
        baseline=baseline,
        **graph_options,
    )
    extra = {}
    if inputs.W is not None:
        extra["adjustment"] = inputs.W
    if inputs.Z is not None:
        extra["instruments"] = inputs.Z
    if inputs.M is not None:
        extra["mediators"] = inputs.M
    self._train(
        inputs.X,
        inputs.Y,
        treatment=inputs.T,
        validation_data=inputs.validation_data,
        **extra,
    )
    self.identification_ = inputs.identification
    self.input_schema_ = inputs.schema
    return self


def plot_dag(self, **kwargs):
    if (
        getattr(self, "identification_", None) is None
        or self.identification_.graph is None
    ):
        raise ValueError("Fit with a DAG first.")
    from catelib.plotting import plot_dag

    return plot_dag(self.identification_.graph, **kwargs)


def plot_identification(self, **kwargs):
    if (
        getattr(self, "identification_", None) is None
        or self.identification_.graph is None
    ):
        raise ValueError("Fit with a DAG first.")
    from catelib.plotting import plot_identification

    return plot_identification(self.identification_, **kwargs)
