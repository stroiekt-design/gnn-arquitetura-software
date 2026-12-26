"""Verdade-terreno independente do diretório: comunidades de co-mudança no histórico git.

Dois módulos co-mudam quando aparecem no mesmo commit. Comunidades (Louvain) do grafo de co-mudança
agrupam módulos que evoluem juntos, sem usar o caminho do arquivo. É um rótulo *funcional* alternativo
ao diretório; não é "a arquitetura verdadeira" (limite declarado em docs/RELATORIO.md).
"""

from __future__ import annotations

import subprocess
from itertools import combinations
from pathlib import Path

import networkx as nx

from .extract import ModuleGraph


def commit_file_sets(repo: str | Path, package: str, max_files: int = 40) -> list[list[str]]:
    """Lista, por commit (sem merges), os arquivos .py do pacote alterados. Usa só metadados (clone sem blobs)."""
    out = subprocess.run(
        ["git", "-C", str(repo), "log", "--no-merges", "--name-only", "--pretty=format:@@%H", "--", f"{package}/"],
        capture_output=True, text=True, check=True,
    ).stdout
    commits: list[list[str]] = []
    cur: list[str] | None = None
    for line in out.splitlines():
        if line.startswith("@@"):
            if cur:
                commits.append(cur)
            cur = []
        elif line.endswith(".py") and cur is not None:
            cur.append(line)
    if cur:
        commits.append(cur)
    return [c for c in commits if 2 <= len(c) <= max_files]


def cochange_graph(g: ModuleGraph, commits: list[list[str]], package: str) -> nx.Graph:
    """Grafo ponderado entre os módulos atuais de `g`; peso de um commit com n arquivos = 1/(n-1)."""
    by_path = {}
    for i, name in enumerate(g.names):
        parts = name.split(".")[1:]
        by_path[f"{package}/" + "/".join(parts) + ".py"] = i
        by_path[f"{package}/" + "/".join(parts + ["__init__"]) + ".py"] = i
    cg = nx.Graph()
    for files in commits:
        ids = sorted({by_path[f] for f in files if f in by_path})
        if len(ids) < 2:
            continue
        w = 1.0 / (len(ids) - 1)
        for u, v in combinations(ids, 2):
            cg.add_edge(u, v, weight=cg.get_edge_data(u, v, {}).get("weight", 0.0) + w)
    return cg


def cochange_labels(g: ModuleGraph, repo: str | Path, package: str, seed: int = 0, min_weight: float = 0.5) -> list[str | None]:
    """Rótulo = comunidade Louvain do grafo de co-mudança (arestas fracas removidas). None = sem histórico suficiente."""
    cg = cochange_graph(g, commit_file_sets(repo, package), package)
    cg.remove_edges_from([(u, v) for u, v, d in cg.edges(data=True) if d["weight"] < min_weight])
    cg.remove_nodes_from(list(nx.isolates(cg)))
    labels: list[str | None] = [None] * g.n
    if cg.number_of_nodes() == 0:
        return labels
    comms = nx.community.louvain_communities(cg, weight="weight", seed=seed)
    for k, comm in enumerate(sorted(comms, key=lambda c: (-len(c), min(c)))):
        for node in comm:
            labels[node] = f"{g.library}.cc{k:02d}"
    return labels
