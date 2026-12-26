"""Protocolo experimental: features, divisões estratificadas, treino de todos os métodos, estatísticas."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

from .baselines import directory_rule, label_spreading
from .extract import ModuleGraph
from .nn import GCN, SoftmaxRegression, normalize_adjacency, sgc_features

METHODS = ["mlp", "sgc", "gcn", "gcn_embaralhado", "label_spreading", "so_estrutura", "regra_diretorio"]
MIN_CLASS_SIZE = 8


def tfidf_features(docs: list[str], max_features: int = 1500) -> np.ndarray:
    vec = TfidfVectorizer(min_df=2, max_df=0.5, max_features=max_features, sublinear_tf=True, norm="l2")
    x = vec.fit_transform(docs).toarray()
    return x


def label_matrix(g: ModuleGraph, min_class_size: int = MIN_CLASS_SIZE):
    """Rótulos inteiros; -1 para sem rótulo (raiz ou classes pequenas demais)."""
    from collections import Counter

    counts = Counter(l for l in g.labels if l)
    classes = sorted(c for c, k in counts.items() if k >= min_class_size)
    cid = {c: i for i, c in enumerate(classes)}
    y = np.array([cid.get(l, -1) if l else -1 for l in g.labels])
    return y, classes


def stratified_split(y: np.ndarray, rate: float, seed: int, test_frac: float = 0.4, val_frac: float = 0.1):
    """Por classe: 40% teste, 10% validação, `rate` treino (mínimo 1), tudo disjunto."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for c in np.unique(y[y >= 0]):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = len(idx)
        n_test, n_val = int(round(test_frac * n)), max(1, int(round(val_frac * n)))
        n_train = max(1, int(round(rate * n)))
        n_train = min(n_train, n - n_test - n_val)
        test += list(idx[:n_test]); val += list(idx[n_test:n_test + n_val]); train += list(idx[n_test + n_val:n_test + n_val + n_train])
    return np.array(train), np.array(val), np.array(test)


def shuffle_edges(edges: list[tuple[int, int]], n: int, seed: int) -> list[tuple[int, int]]:
    """Controle: mantém o número de arestas e destrói a estrutura (alvos sorteados ao acaso)."""
    rng = np.random.default_rng(seed)
    out = set()
    for u, _ in edges:
        while True:
            v = int(rng.integers(0, n))
            if v != u and (u, v) not in out:
                out.add((u, v))
                break
    return sorted(out)


def evaluate(proba: np.ndarray, y: np.ndarray, test_idx: np.ndarray) -> dict:
    pred = proba.argmax(axis=1)
    return {
        "acc": float((pred[test_idx] == y[test_idx]).mean()),
        "f1_macro": float(f1_score(y[test_idx], pred[test_idx], average="macro", zero_division=0)),
    }


def run_seed(g: ModuleGraph, x: np.ndarray, y: np.ndarray, n_classes: int, rate: float, seed: int, methods=METHODS,
             hidden: int = 64) -> dict[str, dict]:
    train, val, test = stratified_split(y, rate, seed)
    a = normalize_adjacency(g.edges, g.n)
    a_shuf = normalize_adjacency(shuffle_edges(g.edges, g.n, seed), g.n)
    y_fit = np.where(y >= 0, y, 0)  # nós sem rótulo nunca entram nos índices de treino/val/teste
    out: dict[str, dict] = {}
    d = x.shape[1]
    if "mlp" in methods:
        m = GCN(d, n_classes, hidden=hidden, seed=seed).fit(None, x, y_fit, train, val)
        out["mlp"] = evaluate(m.predict_proba(None, x), y_fit, test)
    if "gcn" in methods:
        m = GCN(d, n_classes, hidden=hidden, seed=seed).fit(a, x, y_fit, train, val)
        out["gcn"] = evaluate(m.predict_proba(a, x), y_fit, test)
    if "gcn_embaralhado" in methods:
        m = GCN(d, n_classes, hidden=hidden, seed=seed).fit(a_shuf, x, y_fit, train, val)
        out["gcn_embaralhado"] = evaluate(m.predict_proba(a_shuf, x), y_fit, test)
    if "sgc" in methods:
        z = sgc_features(a, x, k=2)
        m = SoftmaxRegression(d, n_classes, seed=seed).fit(z, y_fit, train, val)
        out["sgc"] = evaluate(m.predict_proba(z), y_fit, test)
    if "label_spreading" in methods:
        out["label_spreading"] = evaluate(label_spreading(a, y_fit, train, n_classes), y_fit, test)
    if "regra_diretorio" in methods:
        out["regra_diretorio"] = evaluate(directory_rule(g.names, y_fit, train, n_classes), y_fit, test)
    if "gcn_dir" in methods or "ensemble_dir" in methods:
        from .baselines import directory_features, directory_prior

        xd = np.hstack([x, 0.5 * directory_features(g.names)])
        m = GCN(xd.shape[1], n_classes, hidden=hidden, seed=seed).fit(a, xd, y_fit, train, val)
        p_gd = m.predict_proba(a, xd)
        if "gcn_dir" in methods:
            out["gcn_dir"] = evaluate(p_gd, y_fit, test)
        if "ensemble_dir" in methods:
            prior = directory_prior(g.names, y_fit, train, n_classes)
            m0 = GCN(d, n_classes, hidden=hidden, seed=seed).fit(a, x, y_fit, train, val)
            p_g = m0.predict_proba(a, x)
            best_w, best_acc = 0.5, -1.0  # peso do prior escolhido na validação (nunca no teste)
            for w in (0.0, 0.25, 0.5, 0.75, 1.0):
                mix = w * np.log(prior + 1e-9) + (1 - w) * np.log(p_g + 1e-9)
                acc = float((mix.argmax(1)[val] == y_fit[val]).mean())
                if acc > best_acc:
                    best_w, best_acc = w, acc
            mix = best_w * np.log(prior + 1e-9) + (1 - best_w) * np.log(p_g + 1e-9)
            out["ensemble_dir"] = evaluate(np.exp(mix), y_fit, test)
    if "so_estrutura" in methods:
        # GCN sem features lexicais: só a identidade do nó (matriz identidade), aprende só com a estrutura
        ident = np.eye(g.n)
        m = GCN(g.n, n_classes, hidden=hidden, seed=seed).fit(a, ident, y_fit, train, val)
        out["so_estrutura"] = evaluate(m.predict_proba(a, ident), y_fit, test)
    return out


def mean_ci(values, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
