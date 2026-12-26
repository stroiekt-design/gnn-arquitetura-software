"""Análise estrutural do grafo de dependências com networkx."""

from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np

from .extract import ModuleGraph


def to_digraph(g: ModuleGraph) -> nx.DiGraph:
    dg = nx.DiGraph()
    for i, (name, label) in enumerate(zip(g.names, g.labels)):
        dg.add_node(i, name=name, label=label)
    dg.add_edges_from(g.edges)
    return dg


def edge_homophily(g: ModuleGraph) -> float:
    """Fração das arestas entre nós rotulados cujos extremos têm o mesmo rótulo (McPherson et al., 2001)."""
    both = [(u, v) for u, v in g.edges if g.labels[u] and g.labels[v]]
    return sum(g.labels[u] == g.labels[v] for u, v in both) / len(both) if both else float("nan")


def structural_report(g: ModuleGraph) -> dict:
    dg = to_digraph(g)
    ug = dg.to_undirected()
    sccs = [c for c in nx.strongly_connected_components(dg) if len(c) > 1]
    cross = [c for c in sccs if len({g.labels[i] for i in c if g.labels[i]}) > 1]
    labeled = {l for l in g.labels if l}
    partition = [{i for i, l in enumerate(g.labels) if l == lab} for lab in sorted(labeled)]
    covered = set().union(*partition) if partition else set()
    sub = ug.subgraph(covered)
    modularity = nx.community.modularity(sub, partition) if sub.number_of_edges() else float("nan")
    pagerank = nx.pagerank(dg)
    top = sorted(pagerank, key=pagerank.get, reverse=True)[:5]
    degree = dict(ug.degree())
    return {
        "modulos": g.n,
        "arestas": len(g.edges),
        "densidade": nx.density(dg),
        "grau_medio": float(np.mean(list(degree.values()))),
        "componentes_conexas": nx.number_connected_components(ug),
        "scc_com_ciclo": len(sccs),
        "maior_scc": max((len(c) for c in sccs), default=0),
        "scc_entre_subpacotes": len(cross),
        "homofilia_de_arestas": edge_homophily(g),
        "modularidade_da_particao_real": modularity,
        "top_pagerank": [(g.names[i], round(pagerank[i], 4)) for i in top],
        "subpacotes": dict(Counter(l for l in g.labels if l).most_common()),
    }
