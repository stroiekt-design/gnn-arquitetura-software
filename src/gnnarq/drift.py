"""Candidatos a deriva de arquitetura: módulos cujo subpacote previsto pela GCN (validação cruzada) difere do real."""

from __future__ import annotations

import numpy as np

from .experiment import label_matrix, tfidf_features
from .extract import ModuleGraph
from .nn import GCN, normalize_adjacency


def drift_candidates(g: ModuleGraph, folds: int = 5, min_conf: float = 0.9, seed: int = 0) -> dict:
    """Validação cruzada em `folds` dobras; um módulo é candidato quando a GCN o prevê em outro subpacote com confiança alta.

    Não prova erro: lista de leitura para um revisor humano (ver docs/RELATORIO.md, limitações).
    """
    y, classes = label_matrix(g)
    labeled = np.flatnonzero(y >= 0)
    if len(classes) < 2 or len(labeled) < 4 * folds:
        return {"avaliavel": False, "motivo": "poucos módulos rotulados ou um único subpacote", "candidatos": []}
    x, a = tfidf_features(g.documents), normalize_adjacency(g.edges, g.n)
    y_fit = np.where(y >= 0, y, 0)
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(labeled), folds)
    found, correct = [], 0
    for k, held in enumerate(parts):
        rest = rng.permutation(np.concatenate([f for j, f in enumerate(parts) if j != k]))
        n_val = max(1, int(0.15 * len(rest)))
        model = GCN(x.shape[1], len(classes), seed=k).fit(a, x, y_fit, rest[n_val:], rest[:n_val])
        proba = model.predict_proba(a, x)
        for i in held:
            pred = int(proba[i].argmax())
            correct += pred == y[i]
            if pred != y[i] and proba[i, pred] >= min_conf:
                found.append({"modulo": g.names[i], "real": classes[y[i]], "previsto": classes[pred], "confianca": round(float(proba[i, pred]), 3)})
    found.sort(key=lambda c: -c["confianca"])
    return {"avaliavel": True, "acuracia_cv": round(correct / len(labeled), 3), "candidatos": found}
