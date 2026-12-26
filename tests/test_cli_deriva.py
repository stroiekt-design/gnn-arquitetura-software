"""CLI sobre pacote em disco: grafo, deriva e código de saída."""
import json

import pytest

from gnnarq.cli import main
from gnnarq.extract import build_graph_from_path


@pytest.fixture()
def pacote(tmp_path):
    root = tmp_path / "meupkg"
    for sub, words in {"dados": "carregar ler arquivo csv tabela", "modelo": "treinar ajustar perda gradiente"}.items():
        (root / sub).mkdir(parents=True)
        (root / sub / "__init__.py").write_text("")
        for i in range(12):
            body = f"def f{i}():\n    '''{words} {i}'''\n    return {i}\n"
            imp = f"from . import m{(i + 1) % 12}\n" if i < 11 else ""
            (root / sub / f"m{i}.py").write_text(imp + body)
    (root / "__init__.py").write_text("")
    return root


def test_grafo_de_pacote_em_disco(pacote):
    g = build_graph_from_path(pacote)
    assert g.n >= 24 and any(label == "meupkg.dados" for label in g.labels)


def test_pasta_sem_init_e_rejeitada(tmp_path):
    with pytest.raises(ValueError, match="não é um pacote"):
        build_graph_from_path(tmp_path)


def test_cli_gera_json_e_codigo_zero(pacote, tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main([str(pacote), "--json", str(out)]) == 0
    rel = json.loads(out.read_text())
    assert rel["estrutura"]["modulos"] >= 24 and "candidatos" in rel["deriva"]
    assert "módulos" in capsys.readouterr().out


def test_cli_erro_claro_para_caminho_invalido(tmp_path, capsys):
    assert main([str(tmp_path)]) == 2
    assert "erro" in capsys.readouterr().err
