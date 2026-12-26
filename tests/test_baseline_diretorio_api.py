import numpy as np
from fastapi.testclient import TestClient

from gnnarq.api import app
from gnnarq.baselines import directory_rule


def test_regra_de_diretorio_usa_pasta_e_sobe_para_ancestral():
    names = ["lib.a.x", "lib.a.y", "lib.a.z", "lib.b.p", "lib.b.q", "lib.a.sub.w"]
    y = np.array([0, 0, 0, 1, 1, 0])
    train = np.array([0, 3])
    p = directory_rule(names, y, train, 2)
    assert p.argmax(1).tolist() == [0, 0, 0, 1, 1, 0]  # lib.a.sub.w herda a pasta-mãe lib.a


def test_regra_de_diretorio_cai_na_classe_global_sem_ancestral_rotulado():
    names = ["lib.a.x", "lib.c.k"]
    y = np.array([1, 0])
    p = directory_rule(names, y, np.array([0]), 2)
    assert p.argmax(1).tolist() == [1, 1]


def test_api_health_graph_compare_e_biblioteca_negada():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/graph/os").status_code == 404
    g = c.get("/graph/networkx").json()
    assert g["modulos"] > 100
    r = c.post("/compare", json={"library": "networkx", "label_rate": 0.2, "seed": 0}).json()
    assert set(r["acuracia"]) == {"regra_diretorio", "mlp", "sgc", "gcn", "label_spreading"}
    assert c.post("/compare", json={"library": "networkx", "label_rate": 1.5}).status_code == 422


def test_prior_de_diretorio_e_features_de_pasta():
    import numpy as np

    from gnnarq.baselines import directory_features, directory_prior

    names = ["pk.a.x", "pk.a.y", "pk.b.z", "pk.b.w"]
    y = np.array([0, 0, 1, 1])
    p = directory_prior(names, y, np.array([0, 2]), 2)
    assert np.allclose(p.sum(1), 1) and p[1].argmax() == 0 and p[3].argmax() == 1  # y herda a pasta de x; w herda a de z
    f = directory_features(names)
    assert f.shape[0] == 4 and (f[0] == f[1]).all() and not (f[0] == f[2]).all()


def test_run_seed_inclui_metodos_com_pasta():
    from gnnarq.experiment import label_matrix, run_seed, tfidf_features
    from gnnarq.extract import build_graph

    g = build_graph("networkx")
    y, classes = label_matrix(g)
    out = run_seed(g, tfidf_features(g.documents), y, len(classes), 0.2, 0, methods=["gcn_dir", "ensemble_dir"])
    assert set(out) == {"gcn_dir", "ensemble_dir"} and all(0 <= v["acc"] <= 1 for v in out.values())
