"""Exploratório: módulos cujo subpacote previsto pela GCN (validação cruzada, 5 dobras) difere do real.

Para cada módulo rotulado, a GCN é treinada com as outras dobras (60% treino, 10% validação) e prevê
o módulo retido. Discordâncias de alta confiança são **candidatos a revisão**, não erros comprovados:
um módulo pode viver num subpacote por razões históricas e depender de outro por design.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnnarq.experiment import label_matrix, tfidf_features  # noqa: E402
from gnnarq.extract import build_graph  # noqa: E402
from gnnarq.nn import GCN, normalize_adjacency  # noqa: E402

LIBS = ["sklearn", "pandas", "networkx", "scipy", "numpy"]


def main() -> None:
    lines = ["# Candidatos a revisão de arquitetura (exploratório)", "",
             "Discordância entre o subpacote real e o previsto pela GCN em validação cruzada de 5 dobras (confiança ≥ 0,9). "
             "**Não são erros comprovados**: servem como lista de leitura para um revisor humano. Ninguém verificou estes casos.", ""]
    for lib in LIBS:
        g = build_graph(lib)
        x = tfidf_features(g.documents)
        y, classes = label_matrix(g)
        a = normalize_adjacency(g.edges, g.n)
        labeled = np.flatnonzero(y >= 0)
        rng = np.random.default_rng(0)
        folds = np.array_split(rng.permutation(labeled), 5)
        y_fit = np.where(y >= 0, y, 0)
        found = []
        agree = 0
        for k, held in enumerate(folds):
            rest = np.concatenate([f for j, f in enumerate(folds) if j != k])
            rest = rng.permutation(rest)
            n_val = max(1, int(0.15 * len(rest)))
            val, train = rest[:n_val], rest[n_val:]
            model = GCN(x.shape[1], len(classes), seed=k).fit(a, x, y_fit, train, val)
            proba = model.predict_proba(a, x)
            for i in held:
                pred = int(proba[i].argmax())
                agree += pred == y[i]
                if pred != y[i] and proba[i, pred] >= 0.9:
                    found.append((proba[i, pred], g.names[i], classes[y[i]], classes[pred]))
        found.sort(reverse=True)
        lines += [f"## {lib} {g.version} — acurácia em validação cruzada: {agree / len(labeled):.3f}; {len(found)} candidatos", "",
                  "| Módulo | Subpacote real | Previsto pela GCN | Confiança |", "|---|---|---|---|"]
        lines += [f"| `{n}` | {t} | {p} | {c:.2f} |" for c, n, t, p in found[:8]]
        lines.append("")
    (ROOT / "resultados" / "CANDIDATOS_DERIVA.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
