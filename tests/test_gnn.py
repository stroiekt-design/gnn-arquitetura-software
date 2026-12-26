import numpy as np
import pytest
import scipy.sparse as sp

from gnnarq.baselines import label_spreading
from gnnarq.experiment import label_matrix, mean_ci, shuffle_edges, stratified_split, tfidf_features
from gnnarq.extract import _imports, _split_identifier, build_graph
from gnnarq.nn import GCN, SoftmaxRegression, normalize_adjacency, sgc_features, softmax


def test_adjacency_simetrica_com_autoloops_e_normalizacao():
    a = normalize_adjacency([(0, 1), (1, 2)], 3).toarray()
    assert np.allclose(a, a.T)
    # Â = D^-1/2 (A+I) D^-1/2 ; graus com laço: [2, 3, 2]
    assert a[0, 0] == pytest.approx(1 / 2) and a[0, 1] == pytest.approx(1 / np.sqrt(6))
    assert np.allclose(normalize_adjacency([], 3).toarray(), np.eye(3))


def test_adjacencia_direcionada_nao_simetriza():
    a = normalize_adjacency([(0, 1)], 2, directed=True).toarray()
    assert a[0, 1] > 0 and a[1, 0] == 0


def test_gradientes_da_gcn_batem_com_diferencas_finitas():
    rng = np.random.default_rng(0)
    n, d, c = 12, 7, 3
    a = normalize_adjacency([(i, (i * 3 + 1) % n) for i in range(n)], n)
    x, y, idx = rng.normal(size=(n, d)), rng.integers(0, c, n), np.arange(8)
    m = GCN(d, c, hidden=5, dropout=0.0, weight_decay=1e-3, seed=1)
    ax = np.asarray(a @ x)
    _, grads = m.loss_and_grads(a, ax, y, idx, train=False)
    for w, g in zip([m.w0, m.w1], grads):
        for i in list(np.ndindex(w.shape))[:15]:
            old = w[i]
            w[i] = old + 1e-6; lp = m.loss_and_grads(a, ax, y, idx, False)[0]
            w[i] = old - 1e-6; lm = m.loss_and_grads(a, ax, y, idx, False)[0]
            w[i] = old
            assert (lp - lm) / 2e-6 == pytest.approx(g[i], abs=1e-6)


def test_mlp_e_gcn_sem_grafo_sao_identicos():
    """adj=None e Â=I devem produzir o mesmo modelo: a ablação muda só a propagação."""
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(30, 6)), rng.integers(0, 3, 30)
    tr, va = np.arange(15), np.arange(15, 22)
    p1 = GCN(6, 3, hidden=8, dropout=0.0, seed=2, epochs=40).fit(None, x, y, tr, va).predict_proba(None, x)
    eye = sp.eye(30, format="csr")
    p2 = GCN(6, 3, hidden=8, dropout=0.0, seed=2, epochs=40).fit(eye, x, y, tr, va).predict_proba(eye, x)
    assert np.allclose(p1, p2)


def test_gcn_aprende_um_problema_separavel_e_o_grafo_ajuda_sem_features():
    # duas comunidades densas; features são puro ruído, então só o grafo carrega o sinal
    rng = np.random.default_rng(0)
    n = 60
    y = np.array([0] * 30 + [1] * 30)
    edges = [(i, j) for i in range(n) for j in range(n) if i < j and y[i] == y[j] and rng.random() < 0.3]
    x = rng.normal(size=(n, 10))
    a = normalize_adjacency(edges, n)
    perm = rng.permutation(n)
    tr, va, te = perm[:6], perm[6:16], perm[16:]
    with_graph = GCN(10, 2, hidden=16, seed=0).fit(a, x, y, tr, va).predict_proba(a, x).argmax(1)
    no_graph = GCN(10, 2, hidden=16, seed=0).fit(None, x, y, tr, va).predict_proba(None, x).argmax(1)
    assert (with_graph[te] == y[te]).mean() > 0.9
    assert (with_graph[te] == y[te]).mean() > (no_graph[te] == y[te]).mean() + 0.2


def test_sgc_e_softmax_regression():
    x = np.vstack([np.random.default_rng(0).normal(loc=m, size=(20, 4)) for m in (-2, 2)])
    y = np.array([0] * 20 + [1] * 20)
    idx = np.random.default_rng(1).permutation(40)
    m = SoftmaxRegression(4, 2).fit(x, y, idx[:20], idx[20:30])
    assert (m.predict_proba(x).argmax(1)[idx[30:]] == y[idx[30:]]).mean() > 0.9
    assert np.allclose(sgc_features(None, x, k=2), x)
    assert np.allclose(softmax(np.array([[1000.0, 0.0]])).sum(), 1.0)


def test_label_spreading_propaga_pelo_grafo():
    a = normalize_adjacency([(0, 1), (1, 2), (3, 4), (4, 5)], 6)
    y = np.array([0, 0, 0, 1, 1, 1])
    p = label_spreading(a, y, np.array([0, 3]), 2)
    assert p.argmax(1).tolist() == [0, 0, 0, 1, 1, 1]
    assert np.allclose(p.sum(1), 1.0)


def test_divisao_estratificada_disjunta_e_reproduzivel():
    y = np.repeat([0, 1, 2], 20)
    tr, va, te = stratified_split(y, 0.1, seed=5)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert set(y[tr]) == {0, 1, 2} and len(te) == 24
    assert all(np.array_equal(a, b) for a, b in zip((tr, va, te), stratified_split(y, 0.1, seed=5)))
    assert not np.array_equal(te, stratified_split(y, 0.1, seed=6)[2])


def test_divisao_ignora_nos_sem_rotulo():
    y = np.array([0] * 10 + [1] * 10 + [-1] * 5)
    tr, va, te = stratified_split(y, 0.2, 0)
    assert all(y[i] >= 0 for i in (*tr, *va, *te))


def test_embaralhar_arestas_preserva_contagem_e_destroi_estrutura():
    edges = [(i, i + 1) for i in range(30)]
    shuffled = shuffle_edges(edges, 100, seed=0)
    assert len(shuffled) == len(edges) and set(shuffled) != set(edges)
    assert all(u != v for u, v in shuffled)


def test_ic_bootstrap_contem_a_media():
    m, lo, hi = mean_ci([0.8, 0.82, 0.78, 0.9, 0.7])
    assert lo <= m <= hi


# ---- extração ----
def test_split_identifier():
    assert _split_identifier("fitTransformMatrix_v2") == ["fit", "transform", "matrix"]


def test_resolucao_de_imports_relativos_e_absolutos():
    import ast

    known = {"lib", "lib.a", "lib.b", "lib.b.c", "lib.d"}
    # de dentro de lib.b.c (módulo, não pacote): `..d` aponta para lib.d e `..` para lib
    inner = ast.parse("from ..d import x\nfrom .. import a\nimport numpy")
    assert _imports(inner, "lib.b.c", False, known) == {"lib.d", "lib.a"}
    found = _imports(ast.parse("from . import a\nfrom .b import c\nimport lib.d\nimport numpy"), "lib.z", False, known | {"lib.z"})
    assert found == {"lib.a", "lib.b.c", "lib.d"}


def test_grafo_real_do_networkx_tem_estrutura_plausivel():
    g = build_graph("networkx")
    assert g.n > 200 and len(g.edges) > g.n
    assert all(u != v for u, v in g.edges)
    assert "networkx.algorithms" in set(g.labels)
    x = tfidf_features(g.documents)
    y, classes = label_matrix(g)
    assert x.shape[0] == g.n and "networkx.algorithms" in classes and (y >= 0).sum() > 100
