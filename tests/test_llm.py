from types import SimpleNamespace

from gnnarq.llm_baseline import LLMClassifier, parse_choice, summarize_module

CLASSES = ["networkx.algorithms", "networkx.classes", "networkx.utils"]


def test_parse_choice_prefere_nome_mais_especifico():
    assert parse_choice("networkx.classes", CLASSES) == 1
    assert parse_choice("não sei", CLASSES) is None
    assert parse_choice("sklearn.utils.x", ["sklearn.utils", "sklearn.utils.x"]) == 1


def test_resumo_nao_vaza_o_caminho_do_modulo():
    s = summarize_module("networkx", "networkx.algorithms.shortest_paths.generic")
    assert set(s) == {"doc", "publics", "imports"} and "shortest_path" in s["publics"]


def test_classificador_com_cliente_simulado():
    prompts = []

    def create(**kw):
        prompts.append(kw["messages"][0]["content"])
        return SimpleNamespace(content=[SimpleNamespace(text="networkx.algorithms")])

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    pred = LLMClassifier(CLASSES, client=client).predict("networkx", "networkx.algorithms.shortest_paths.generic")
    assert pred == 0
    assert "shortest_paths.generic" not in prompts[0]
