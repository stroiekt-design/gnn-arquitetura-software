"""Baseline com LLM (zero-shot): o Claude escolhe o subpacote de um módulo a partir do resumo dele.

Serve de comparação com a GCN: o LLM não vê o grafo nem os rótulos de treino, só um resumo textual
do módulo (docstring, nomes públicos e nomes dos módulos que ele importa). Precisa de
ANTHROPIC_API_KEY; os testes usam um cliente simulado. Este baseline NÃO foi executado no
desenvolvimento do estudo (sem chave), portanto o repositório não traz números dele.

Cuidado de justiça: o nome do próprio módulo NÃO entra no prompt (revelaria o subpacote).
"""

from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path

PROMPT = """Você classifica módulos de uma biblioteca Python por subpacote.

Subpacotes possíveis: {classes}

Resumo do módulo (o caminho do arquivo foi omitido de propósito):
- Docstring: {doc}
- Funções e classes públicas: {publics}
- Módulos internos que ele importa (sem o subpacote de origem): {imports}

Responda apenas com o nome exato de UM subpacote da lista."""


def summarize_module(library: str, dotted: str, max_publics: int = 25) -> dict:
    """Resumo textual de um módulo, sem o caminho. `dotted` é o nome pontilhado completo."""
    spec = importlib.util.find_spec(library)
    if spec is None or not spec.submodule_search_locations:
        raise ValueError(f"biblioteca não encontrada: {library}")
    root = Path(list(spec.submodule_search_locations)[0])
    rel = Path(*dotted.split(".")[1:]) if dotted != library else Path()
    file = root / rel.with_suffix(".py") if (root / rel.with_suffix(".py")).exists() else root / rel / "__init__.py"
    tree = ast.parse(file.read_text(encoding="utf-8", errors="replace"))
    doc = (ast.get_docstring(tree) or "").strip().split("\n\n")[0][:400]
    publics = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
    imports = sorted({a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level for a in n.names})
    return {"doc": doc or "(sem docstring)", "publics": ", ".join(publics[:max_publics]) or "(nenhum)", "imports": ", ".join(imports[:25]) or "(nenhum)"}


def parse_choice(text: str, classes: list[str]) -> int | None:
    """Índice da classe citada na resposta; None se nenhuma (ou mais de uma) for citada."""
    found = [i for i, c in enumerate(classes) if c in text]
    if len(found) > 1:  # `sklearn.utils` está dentro de `sklearn.utils.x`: prefere a mais longa
        found = [max(found, key=lambda i: len(classes[i]))]
    return found[0] if found else None


class LLMClassifier:
    def __init__(self, classes: list[str], client=None, model: str | None = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.classes, self.client = classes, client
        self.model = model or os.getenv("GNNARQ_MODEL", "claude-sonnet-5-5")

    def predict(self, library: str, dotted: str) -> int | None:
        s = summarize_module(library, dotted)
        prompt = PROMPT.format(classes=", ".join(self.classes), **s)
        resp = self.client.messages.create(model=self.model, max_tokens=30, messages=[{"role": "user", "content": prompt}])
        text = "".join(getattr(b, "text", "") for b in resp.content)
        return parse_choice(text, self.classes)
