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

    Na tarefa em que o rótulo é o próprio subpacote de 1º nível, esta regra é trivialmente quase perfeita;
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


def directory_prior(names: list[str], y: np.ndarray, train_idx: np.ndarray, n_classes: int, alpha: float = 0.3) -> np.ndarray:
    """Versão suave da regra de diretório: P(classe | pasta) com votos das pastas ancestrais (peso cresce com a profundidade)
    e suavização de Laplace `alpha`. Serve de prior para combinar com um modelo de grafo+texto."""
    prefixes = {".".join(n.split(".")[:i]) for n in names for i in range(1, len(n.split(".")))}

    def folder(name: str) -> str:
        return name if name in prefixes else ".".join(name.split(".")[:-1])

    votes: dict[str, np.ndarray] = {}
    for i in train_idx:
        parts = folder(names[i]).split(".")
        for depth in range(1, len(parts) + 1):
            votes.setdefault(".".join(parts[:depth]), np.zeros(n_classes))[int(y[i])] += 1.0
    glob = np.bincount(y[train_idx], minlength=n_classes).astype(float)
    glob = glob / max(glob.sum(), 1.0)
    proba = np.zeros((len(names), n_classes))
    for i, name in enumerate(names):
        parts = folder(name).split(".")
        acc = alpha * glob
        for depth in range(1, len(parts) + 1):  # pastas mais profundas pesam mais
            v = votes.get(".".join(parts[:depth]))
            if v is not None:
                acc = acc + depth * v
        proba[i] = acc / acc.sum()
    return proba


def directory_features(names: list[str], depth: int = 2) -> np.ndarray:
    """One-hot das pastas (até `depth` níveis abaixo do pacote) como features, para o modelo ver a estrutura de pastas."""
    keys = []
    for n in names:
        parts = n.split(".")[:-1]
        keys.append([".".join(parts[: d + 1]) for d in range(1, min(depth, len(parts) - 0) + 1) if d < len(parts) + 1])
    vocab = sorted({k for ks in keys for k in ks})
    idx = {k: j for j, k in enumerate(vocab)}
    out = np.zeros((len(names), max(len(vocab), 1)))
    for i, ks in enumerate(keys):
        for k in ks:
            out[i, idx[k]] = 1.0
    return out
