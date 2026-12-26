"""Baselines que usam só o grafo (sem features) ou só regras simples."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def label_spreading(a_norm: sp.csr_matrix, y: np.ndarray, train_idx: np.ndarray, n_classes: int,
                    alpha: float = 0.9, iters: int = 100) -> np.ndarray:
    """Zhou et al. (2004): F ← α Â F + (1 − α) Y0. Só usa estrutura do grafo e os rótulos de treino."""
    y0 = np.zeros((a_norm.shape[0], n_classes))
    y0[train_idx, y[train_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * (a_norm @ f) + (1 - alpha) * y0
    f_sum = f.sum(axis=1, keepdims=True)
    uniform = np.full_like(f, 1.0 / n_classes)
    return np.where(f_sum > 1e-12, f / np.maximum(f_sum, 1e-12), uniform)


def majority_class_proba(y: np.ndarray, train_idx: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    counts = np.bincount(y[train_idx], minlength=n_classes).astype(float)
    return np.tile(counts / counts.sum(), (n, 1))


def directory_rule(names: list[str], y: np.ndarray, train_idx: np.ndarray, n_classes: int) -> np.ndarray:
    """Baseline "regra de diretório" (Jabeen et al. 2026): prediz a classe mais comum entre os módulos
    rotulados de treino da mesma pasta; sem nenhum, sobe para a pasta-mãe; por fim, a classe global mais comum.

    Na tarefa em que o rótulo é o próprio subpacote de 16 nível, esta regra é trivialmente quase perfeita;
    ela existe para tornar esse fato explícito e para servir de piso honesto em rótulos independentes do caminho.
    """
    from collections import Counter, defaultdict

    prefixes = {".".join(n.split(".")[:i]) for n in names for i in range(1, len(n.split(".")))}

    def folder(name: str) -> str:
        return name if name in prefixes else ".".join(name.split(".")[:-1])

    votes: dict[str, Counter] = defaultdict(Counter)
    for i in train_idx:
        parts = folder(names[i]).split(".")
        for depth in range(1, len(parts) + 1):  # voto vale para a pasta e todas as ancestrais
            votes[".".join(parts[:depth])][int(y[i])] += 1
    glob = np.bincount(y[train_idx], minlength=n_classes).argmax()
    proba = np.zeros((len(names), n_classes))
    for i, name in enumerate(names):
        parts = folder(name).split(".")
        pred = glob
        for depth in range(len(parts), 0, -1):
            c = votes.get(".".join(parts[:depth]))
            if c:
                pred = c.most_common(1)[0][0]
                break
        proba[i, pred] = 1.0
    return proba
