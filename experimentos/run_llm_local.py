"""Baseline zero-shot com LLM LOCAL pequeno (sem chave) na tarefa original (subpacote de cada módulo).

Uso: python experimentos/run_llm_local.py [--lib networkx] [--max 200]
O LLM não vê o caminho nem rótulos de treino. Compara com maioria, regra de diretório e GCN (já medidos).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnnarq.experiment import label_matrix  # noqa: E402
from gnnarq.extract import build_graph  # noqa: E402
from gnnarq.llm_baseline import LLMClassifier  # noqa: E402
from gnnarq.local_llm import DEFAULT_MODEL, LocalChatClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="networkx")
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    g = build_graph(a.lib)
    y, classes = label_matrix(g)
    idx = np.flatnonzero(y >= 0)
    rng = np.random.default_rng(0)
    if len(idx) > a.max:
        idx = np.sort(rng.choice(idx, a.max, replace=False))
    clf = LLMClassifier(classes, client=LocalChatClient(a.model))
    t0, ok, none = time.time(), 0, 0
    for i in idx:
        p = clf.predict(a.lib, g.names[i])
        none += p is None
        ok += p == y[i]
    n = len(idx)
    maj = float(np.max(np.bincount(y[idx])) / n)
    lo = (ok / n) - 1.96 * np.sqrt((ok / n) * (1 - ok / n) / n)
    res = {"lib": a.lib, "model": a.model, "n": int(n), "acc": ok / n, "ic95_normal": [max(0.0, lo), min(1.0, 2 * ok / n - lo)],
           "sem_resposta_valida": int(none), "maioria": maj, "s_por_modulo": (time.time() - t0) / n, "classes": len(classes)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / "resultados" / f"llm_local_{a.lib}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
