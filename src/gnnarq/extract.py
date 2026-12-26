"""Extração do grafo de dependências e das features lexicais de uma biblioteca Python instalada.

Nó  = módulo (.py) da biblioteca, sem testes nem código vendorizado.
Aresta u→v = o módulo u importa o módulo v (resolvido dentro da própria biblioteca).
Rótulo = subpacote de primeiro nível (ex.: `sklearn.ensemble`). Módulos soltos na raiz da
biblioteca ficam sem rótulo: entram no grafo e na propagação, mas não no treino nem no teste.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path

EXCLUDED_PARTS = {"tests", "test", "testing", "_vendor", "_vendored", "vendored", "externals", "conftest", "__pycache__"}
ROOT_LABEL = None


@dataclass
class ModuleGraph:
    library: str
    version: str
    names: list[str]                      # nome pontilhado de cada módulo
    labels: list[str | None]              # subpacote de 1º nível (None = raiz)
    edges: list[tuple[int, int]]          # (importador, importado), sem laços
    documents: list[str]                  # texto lexical de cada módulo
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.names)


def _module_files(root: Path) -> list[Path]:
    files = []
    for f in sorted(root.rglob("*.py")):
        rel_parts = set(f.relative_to(root).parts[:-1]) | {f.stem}
        if rel_parts & EXCLUDED_PARTS or f.stem.startswith("test_") or f.stem.endswith("_test"):
            continue
        files.append(f)
    return files


def _dotted(root: Path, library: str, f: Path) -> str:
    parts = list(f.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join([library, *parts])


def _split_identifier(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [t for t in re.split(r"[_\W\d]+", spaced.lower()) if len(t) >= 3]


def _lexical_document(tree: ast.AST) -> str:
    """Identificadores definidos e usados, mais o texto das docstrings. Ignora nomes de imports."""
    tokens: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            tokens += _split_identifier(node.name)
            doc = ast.get_docstring(node)
            if doc:
                tokens += [t for t in re.findall(r"[a-zA-Z]{4,}", doc.lower())]
        elif isinstance(node, ast.arg):
            tokens += _split_identifier(node.arg)
        elif isinstance(node, ast.Name):
            tokens += _split_identifier(node.id)
        elif isinstance(node, ast.Attribute):
            tokens += _split_identifier(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            tokens += _split_identifier(node.arg)
    if isinstance(tree, ast.Module):
        doc = ast.get_docstring(tree)
        if doc:
            tokens += [t for t in re.findall(r"[a-zA-Z]{4,}", doc.lower())]
    return " ".join(tokens)


def _resolve(target: str, known: set[str]) -> str | None:
    """Maior prefixo pontilhado de `target` que é um módulo conhecido."""
    parts = target.split(".")
    for i in range(len(parts), 0, -1):
        cand = ".".join(parts[:i])
        if cand in known:
            return cand
    return None


def _imports(tree: ast.AST, current: str, is_package: bool, known: set[str]) -> set[str]:
    found: set[str] = set()
    base = current.split(".") if is_package else current.split(".")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _resolve(alias.name, known)
                if hit:
                    found.add(hit)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = base[: len(base) - (node.level - 1)] if node.level - 1 else base
                prefix = ".".join(anchor + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            if not prefix:
                continue
            for alias in node.names:
                # `from pacote import submódulo` aponta para o submódulo, não para o __init__
                hit = _resolve(f"{prefix}.{alias.name}", known) if alias.name != "*" else None
                hit = hit if hit and hit != prefix else _resolve(prefix, known)
                if hit:
                    found.add(hit)
    found.discard(current)
    return found


def build_graph(library: str) -> ModuleGraph:
    spec = importlib.util.find_spec(library)
    if spec is None or not spec.submodule_search_locations:
        raise ValueError(f"biblioteca não encontrada ou não é um pacote: {library}")
    root = Path(list(spec.submodule_search_locations)[0])
    try:
        from importlib.metadata import version

        ver = version(library if library != "sklearn" else "scikit-learn")
    except Exception:
        ver = "desconhecida"
    return _build(root, library, ver)


def build_graph_from_path(path: str | Path, name: str | None = None) -> ModuleGraph:
    """Constrói o grafo de um pacote Python em disco (um checkout do seu repositório), sem instalá-lo.

    `path` é a pasta do pacote (a que contém `__init__.py`). Serve para checar deriva de arquitetura no CI.
    """
    root = Path(path).resolve()
    if not (root / "__init__.py").is_file():
        raise ValueError(f"{root} não é um pacote Python (falta __init__.py)")
    return _build(root, name or root.name, "local")


def _build(root: Path, library: str, ver: str) -> ModuleGraph:
    files = _module_files(root)
    dotted = [_dotted(root, library, f) for f in files]
    known = set(dotted)
    index = {n: i for i, n in enumerate(dotted)}

    trees, keep = [], []
    for i, f in enumerate(files):
        try:
            trees.append(ast.parse(f.read_text(encoding="utf-8", errors="replace")))
            keep.append(i)
        except SyntaxError:
            continue
    names = [dotted[i] for i in keep]
    known = set(names)
    index = {n: i for i, n in enumerate(names)}

    labels, docs, edges = [], [], set()
    for new_i, (old_i, tree) in enumerate(zip(keep, trees)):
        name = names[new_i]
        parts = name.split(".")
        is_pkg = files[old_i].name == "__init__.py"
        labels.append(f"{library}.{parts[1]}" if len(parts) > 2 or (len(parts) == 2 and is_pkg) else ROOT_LABEL)
        docs.append(_lexical_document(tree))
        for target in _imports(tree, name, is_pkg, known):
            edges.add((new_i, index[target]))
    return ModuleGraph(library, ver, names, labels, sorted(edges), docs)
