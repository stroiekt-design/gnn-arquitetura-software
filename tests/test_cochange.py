from gnnarq.cochange import cochange_graph, cochange_labels
from gnnarq.extract import ModuleGraph


def _g():
    names = ["lib", "lib.a", "lib.b", "lib.c", "lib.d"]
    return ModuleGraph("lib", "0", names, [None] * 5, [], [""] * 5)


def test_grafo_de_cochange_pesa_commits_pequenos_mais():
    g = _g()
    commits = [["lib/a.py", "lib/b.py"], ["lib/a.py", "lib/b.py", "lib/c.py", "lib/d.py"], ["lib/x.py", "lib/a.py"]]
    cg = cochange_graph(g, commits, "lib")
    assert cg[1][2]["weight"] > cg[1][3]["weight"]  # a-b co-mudam em commit de 2 e de 4 arquivos
    assert cg.number_of_nodes() == 4  # x.py não existe no grafo atual e é ignorado


def test_rotulos_cochange_formam_comunidades(tmp_path, monkeypatch):
    import gnnarq.cochange as cc

    commits = [["lib/a.py", "lib/b.py"]] * 3 + [["lib/c.py", "lib/d.py"]] * 3
    monkeypatch.setattr(cc, "commit_file_sets", lambda repo, package: commits)
    labels = cochange_labels(_g(), tmp_path, "lib", min_weight=0.5)
    assert labels[1] == labels[2] and labels[3] == labels[4] and labels[1] != labels[3]
    assert labels[0] is None
