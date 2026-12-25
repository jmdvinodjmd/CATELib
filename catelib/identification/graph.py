"""Static causal graphs. DAGitty syntax follows https://dagitty.net/manual-3.x.pdf.

Graph handling uses NetworkX and pydot: https://networkx.org/ and
https://github.com/pydot/pydot. DAGitty supplies a syntax reference.
"""

from pathlib import Path
import re
import networkx as nx


def names(value):
    if value is None:
        return ()
    result = (value,) if isinstance(value, str) else tuple(value)
    if len(set(result)) != len(result) or any(
        not isinstance(x, str) or not x for x in result
    ):
        raise ValueError("Use distinct, nonempty column names.")
    return result


def read_dag(dag, *, unobserved=None, column_map=None):
    """Copy a DiGraph or read DOT, simple DAGitty text or a DOT/GML path."""
    if isinstance(dag, nx.Graph):
        graph = dag.copy()
    elif isinstance(dag, (str, Path)) and "{" not in str(dag):
        path = Path(dag)
        graph = (
            nx.read_gml(path) if path.suffix == ".gml" else read_dag(path.read_text())
        )
    else:
        import pydot

        text = re.sub(r"^dag\s*\{", "digraph {", str(dag).strip())
        if (
            "<-" in text
            or "-> {" in text
            or "-> {" in re.sub(r"->\s*", "-> ", text)
            or re.search(r"\bsubgraph\b", text)
        ):
            raise ValueError(
                "Use explicit latent common causes and a plain directed DAG."
            )
        graphs = pydot.graph_from_dot_data(text)
        if not graphs or len(graphs) != 1 or graphs[0].get_type() != "digraph":
            raise ValueError("Expected one directed graph.")
        graph = nx.DiGraph(nx.nx_pydot.from_pydot(graphs[0]))
    if any(
        str(a.get("dir", "")).strip('"') in ("both", "back", "none")
        for _, _, a in graph.edges(data=True)
    ):
        raise ValueError("Encode directed edges explicitly.")
    if not graph.is_directed() or not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Expected a directed acyclic graph.")
    mapping = column_map or {}
    if set(mapping) - set(graph) or len({mapping.get(n, n) for n in graph}) != len(
        graph
    ):
        raise ValueError("Column mapping must be one-to-one over known nodes.")
    graph = nx.relabel_nodes(graph, mapping)
    names(graph)
    latent = set(names(unobserved))
    if latent - set(graph):
        raise ValueError("Unknown latent node.")
    for node, attrs in graph.nodes(data=True):
        for key in ("latent", "unobserved", "u"):
            if key in attrs and str(attrs[key]).strip('"').lower() not in (
                "false",
                "0",
                "no",
            ):
                latent.add(node)
        attrs["latent"] = node in latent
    return graph
