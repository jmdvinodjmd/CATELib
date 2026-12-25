"""Static identification under the supplied DAG and analyst's timing assumptions.

Adjustment, mediation and instruments: Pearl, Causality (2nd ed., 2009).
Conditional adjustment: https://proceedings.mlr.press/v238/laplante24a.html
Graph operations: https://networkx.org/documentation/stable/reference/algorithms/d_separation.html
Optional total-effect report: https://www.pywhy.org/dowhy/v0.14/_modules/dowhy/causal_identifier/auto_identifier.html
"""

from dataclasses import dataclass, field
from itertools import combinations
import networkx as nx
from .graph import names, read_dag


@dataclass(frozen=True)
class Identification:
    treatment: tuple
    outcome: tuple
    adjustment: tuple | None
    personalisation: tuple
    strategy: str
    instruments: tuple = ()
    mediators: tuple = ()
    alternatives: tuple = ()
    reason: str = ""
    graph: object = field(default=None, repr=False)
    backend_report: str = ""

    def metadata(self):
        """Serializable study definition without patient records."""
        record = vars(self).copy()
        record["target"] = self.target
        if self.graph is not None:
            record["graph"] = dict(
                nodes=sorted((n, a["latent"]) for n, a in self.graph.nodes(data=True)),
                edges=sorted(self.graph.edges),
            )
        return record

    @property
    def target(self):
        if self.strategy == "frontdoor":
            return "Unconditional front-door candidate"
        if self.strategy == "unresolved":
            return "Unresolved"
        if self.strategy == "iv":
            return "IV candidate, target requires additional assumptions"
        return "CATE" if self.personalisation else "ATE"


def _dowhy(graph, treatment, outcome):
    """Optional independent total-effect report in an isolated uv environment."""
    import json
    import subprocess

    script = """
import json, sys, networkx as nx
from dowhy.causal_identifier.auto_identifier import identify_effect_auto, EstimandType
nodes, edges, observed, t, y = json.load(sys.stdin)
g = nx.DiGraph()
g.add_nodes_from(nodes)
g.add_edges_from(edges)
print(identify_effect_auto(g, t, y, observed, EstimandType.NONPARAMETRIC_ATE))
"""
    observed = [n for n in graph if not graph.nodes[n]["latent"]]
    payload = json.dumps([list(graph), list(graph.edges), observed, treatment, outcome])
    command = [
        "uv",
        "run",
        "--no-project",
        "--python",
        "3.11",
        "--with",
        "dowhy==0.14",
        "python",
        "-c",
        script,
    ]
    try:
        return subprocess.run(
            command, input=payload, capture_output=True, text=True, check=True
        ).stdout
    except FileNotFoundError as error:
        raise RuntimeError("Install uv to use the isolated DoWhy backend.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"DoWhy identification failed: {error.stderr}") from error


def identify(
    dag,
    treatment,
    outcome,
    *,
    adjustment=None,
    personalisation="all",
    strategy="auto",
    instruments=None,
    mediators=None,
    unobserved=None,
    baseline=None,
    column_map=None,
    backend="networkx",
):
    """Find static adjustment sets or inspect IV and front-door candidates.

    Treatment and outcome accept names or ordered lists. Baseline restricts
    decision-time features. Returns Identification, including failures.
    Conditional adjustment follows LaPlante & Perkovic (AISTATS 2024)
    restricted to baseline covariates in a DAG with simultaneous exposures.
    """
    g = read_dag(dag, unobserved=unobserved, column_map=column_map)
    t, y = names(treatment), names(outcome)
    T, Y = set(t), set(y)
    observed = {n for n in g if not g.nodes[n]["latent"]}
    if not t or not y or T & Y or not T | Y <= observed:
        raise ValueError("Supply distinct observed treatments and outcomes.")
    if strategy not in ("auto", "backdoor", "frontdoor", "iv") or backend not in (
        "networkx",
        "dowhy",
    ):
        raise ValueError("Unknown identification strategy or backend.")
    descendants = set().union(*(nx.descendants(g, n) for n in T))
    if descendants & T or any(nx.descendants(g, n) & T for n in Y):
        raise ValueError(
            "Review timing: expected simultaneous actions before outcomes."
        )
    eligible = observed - T - Y - descendants
    for n, attributes in g.nodes(data=True):
        if str(attributes.get("baseline", True)).strip('"').lower() in (
            "false",
            "0",
            "no",
        ):
            eligible.discard(n)
    for node in Y:
        eligible -= nx.descendants(g, node)
    z, m = names(instruments), names(mediators)
    if not set(z) <= eligible or not set(m) <= observed & descendants - Y:
        raise ValueError("Check instrument or mediator timing.")
    if baseline is not None:
        if not set(names(baseline)) <= eligible:
            raise ValueError("Baseline includes unavailable variables.")
        eligible &= set(names(baseline))
    eligible -= set(z)
    if personalisation == "all":
        v = tuple(sorted(eligible))
    elif personalisation == "adjustment":
        v = ()
    else:
        v = names(personalisation)
    if not set(v) | set(names(adjustment)) <= eligible:
        raise ValueError("Condition only on eligible observed baseline nodes.")

    # Remove outgoing treatment edges to expose noncausal paths.
    back = g.copy()
    back.remove_edges_from(list(g.out_edges(T)))
    candidates = sorted(eligible - set(v))
    if adjustment is not None:
        choices = [names(adjustment)]
    elif len(candidates) <= 12:
        choices = (
            s for k in range(len(candidates) + 1) for s in combinations(candidates, k)
        )
    else:
        minimal = nx.find_minimal_d_separator(
            back, T, Y, included=set(v), restricted=eligible
        )
        choices = [] if minimal is None else [tuple(sorted(minimal - set(v)))]
    valid = []
    for s in choices:
        if valid and len(s) > len(valid[0]):
            break
        if nx.is_d_separator(back, T, Y, set(s) | set(v)):
            valid.append(s)
    selected = valid[0] if valid else None
    if personalisation == "adjustment":
        v = selected or ()
    # Classical single-exposure, single-mediator front-door criterion.
    front, iv = [], []
    if len(t) == len(y) == 1:
        for n in sorted((observed & descendants) - Y):
            reduced = g.copy()
            reduced.remove_node(n)
            cut = g.copy()
            cut.remove_edges_from(list(g.out_edges(n)))
            if (
                nx.has_path(g, n, y[0])
                and not nx.has_path(reduced, t[0], y[0])
                and nx.is_d_separator(back, T, {n}, set())
                and nx.is_d_separator(cut, {n}, Y, T)
            ):
                front.append(n)
        for n in sorted(nx.ancestors(g, t[0]) & observed):
            if nx.is_d_separator(back, {n}, Y, set()):
                iv.append(n)
    if m and (len(m) != 1 or m[0] not in front) or not set(z) <= set(iv):
        raise ValueError(
            "Requested mediator or instrument fails the supported graphical checks."
        )
    if (
        z
        and m
        or z
        and strategy not in ("auto", "iv")
        or m
        and strategy not in ("auto", "frontdoor")
    ):
        raise ValueError("Select one strategy consistent with the specified roles.")
    if strategy == "auto":
        strategy = (
            "iv" if z else "frontdoor" if m else "backdoor" if valid else "unresolved"
        )
    reason = (
        "Baseline adjustment verified given the requested personalisation variables. "
    )
    if adjustment is not None:
        reason += "Analyst-selected set."
    elif len(candidates) <= 12:
        reason += "Minimum additional set, ties ordered by name."
    else:
        reason += (
            "One inclusion-minimal set, exhaustive search limited to 12 candidates."
        )
    if strategy == "backdoor" and not valid or strategy == "unresolved":
        strategy = "unresolved"
        reason = "No verified adjustment. Review conditioning variables and candidate strategies."
    elif strategy in ("iv", "frontdoor"):
        if not (iv if strategy == "iv" else front):
            raise ValueError(
                "No candidate under the supported single-action criterion."
            )
        selected = None
        reason = (
            "Unconditional candidates only. IV requires relevance, exclusion, independence "
            "and target-specific assumptions. No conditional effect certified."
        )
    report = _dowhy(g, t, y) if backend == "dowhy" else ""
    return Identification(
        t,
        y,
        selected,
        v,
        strategy,
        z or tuple(iv),
        m or tuple(front),
        tuple(valid),
        reason,
        g,
        report,
    )
