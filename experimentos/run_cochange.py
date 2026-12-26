"""Estudo com verdade-terreno independente do caminho: rótulo = comunidade de co-mudança no histórico git.

Pré-requisito: clones sem blobs (git clone --filter=blob:none --no-checkout --shallow-since=2021-06-01) em --repos.
Uso: python experimentos/run_cochange.py --repos /tmp/repos [--seeds 10]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnnarq.cochange import cochange_labels  # noqa: E402
from gnnarq.experiment import label_matrix, mean_ci, run_seed, tfidf_features  # noqa: E402
from gnnarq.extract import build_graph  # noqa: E402

REPOS = {"networkx": "networkx", "sklearn": "scikit-learn", "pandas": "pandas", "scipy": "scipy", "numpy": "numpy",
         "matplotlib": "matplotlib", "sympy": "sympy", "statsmodels": "statsmodels"}
METHODS = ["regra_diretorio", "mlp", "sgc", "gcn", "label_spreading", "gcn_dir", "ensemble_dir"]
NAMES = {"regra_diretorio": "Regra de diretório", "mlp": "MLP (só features)", "sgc": "SGC (K=2)", "gcn": "GCN",
         "label_spreading": "Label spreading (só grafo)",
         "gcn_dir": "GCN + pastas como features", "ensemble_dir": "GCN × prior de diretório (peso na validação)"}
RATES = [0.10, 0.20, 0.40]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default="/tmp/repos")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--libs", nargs="+", default=["networkx", "sklearn", "pandas", "scipy", "numpy"])
    ap.add_argument("--saida", default="cochange", help="sufixo dos arquivos em resultados/ (resultados_<saida>.json/.md)")
    args = ap.parse_args()
    t0 = time.time()
    res: dict = {}
    for lib in args.libs:
        repo = Path(args.repos) / REPOS[lib]
        if not repo.is_dir():
            print(f"{lib}: clone ausente em {repo}, pulando", flush=True)
            continue
        g = build_graph(lib)
        g = dataclasses.replace(g, labels=cochange_labels(g, repo, lib))
        x = tfidf_features(g.documents)
        y, classes = label_matrix(g)
        n_lab = int((y >= 0).sum())
        if len(classes) < 3 or n_lab < 60:
            print(f"{lib}: rótulos de co-mudança insuficientes ({len(classes)} classes, {n_lab} nós)", flush=True)
            continue
        print(f"{lib}: {g.n} módulos, {n_lab} rotulados por co-mudança, {len(classes)} comunidades", flush=True)
        res[lib] = {"modulos": g.n, "rotulados": n_lab, "comunidades": len(classes), "taxas": {}}
        for rate in RATES:
            runs = [run_seed(g, x, y, len(classes), rate, s, methods=METHODS) for s in range(args.seeds)]
            cell = {m: list(mean_ci([r[m]["acc"] for r in runs])) for m in METHODS}
            d = np.array([r["gcn"]["acc"] - r["regra_diretorio"]["acc"] for r in runs])
            cell["gcn_menos_regra_diretorio"] = {"diferenca": list(mean_ci(d)), "fracao_gcn_maior": float((d > 0).mean())}
            for m2 in ("gcn_dir", "ensemble_dir"):
                dd = np.array([r[m2]["acc"] - r["regra_diretorio"]["acc"] for r in runs])
                cell[f"{m2}_menos_regra_diretorio"] = {"diferenca": list(mean_ci(dd)), "fracao_maior": float((dd > 0).mean())}
            res[lib]["taxas"][str(rate)] = cell
        print(f"  {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "resultados"
    (out / f"resultados_{args.saida}.json").write_text(json.dumps({"seeds": args.seeds, "resultados": res}, indent=1, ensure_ascii=False))
    L = ["# Resultados com verdade-terreno de co-mudança (independente do caminho)", "",
         f"Rótulo = comunidade Louvain do grafo de co-mudança do histórico git (desde 2021-06). {args.seeds} divisões por célula; acurácia no teste, média [IC95% bootstrap].", ""]
    for lib, r in res.items():
        L += [f"## {lib} — {r['rotulados']} módulos rotulados, {r['comunidades']} comunidades", "",
              "| Método | " + " | ".join(f"{int(float(k)*100)}% rótulos" for k in r["taxas"]) + " |", "|---|" + "---|" * len(r["taxas"])]
        for m, name in NAMES.items():
            L.append(f"| {name} | " + " | ".join(f"{c[m][0]:.3f} [{c[m][1]:.2f}–{c[m][2]:.2f}]" for c in r["taxas"].values()) + " |")
        L.append("")
        L.append("GCN − regra de diretório: " + "; ".join(
            f"{int(float(k)*100)}%: {c['gcn_menos_regra_diretorio']['diferenca'][0]:+.3f} "
            f"[{c['gcn_menos_regra_diretorio']['diferenca'][1]:+.3f}, {c['gcn_menos_regra_diretorio']['diferenca'][2]:+.3f}]"
            for k, c in r["taxas"].items()))
        for m2 in ("gcn_dir", "ensemble_dir"):
            L.append(f"{NAMES[m2]} − regra de diretório: " + "; ".join(
                f"{int(float(k)*100)}%: {c[m2 + '_menos_regra_diretorio']['diferenca'][0]:+.3f} "
                f"[{c[m2 + '_menos_regra_diretorio']['diferenca'][1]:+.3f}, {c[m2 + '_menos_regra_diretorio']['diferenca'][2]:+.3f}]"
                for k, c in r["taxas"].items()))
            L.append("")
        L.append("")
    (out / f"RESULTADOS_{args.saida.upper()}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
