"""Executa o estudo completo e grava resultados/ (JSON, tabelas em Markdown e figuras).

Uso: python experimentos/run_all.py [--seeds 20] [--libs sklearn pandas ...] [--jobs 2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnnarq.analysis import structural_report  # noqa: E402
from gnnarq.experiment import METHODS, label_matrix, mean_ci, run_seed, tfidf_features  # noqa: E402
from gnnarq.extract import build_graph  # noqa: E402

LIBS = ["sklearn", "pandas", "networkx", "scipy", "numpy"]
RATES = [0.05, 0.10, 0.20, 0.40]
NAMES = {
    "mlp": "MLP (só features)", "sgc": "SGC (K=2)", "gcn": "GCN", "gcn_embaralhado": "GCN, arestas embaralhadas",
    "label_spreading": "Label spreading (só grafo)", "regra_diretorio": "Regra de diretório", "so_estrutura": "GCN sem features (só estrutura)",
}


@cache
def prepared(lib: str):
    g = build_graph(lib)
    x = tfidf_features(g.documents)
    y, classes = label_matrix(g)
    return g, x, y, classes


def task(args):
    lib, rate, seed = args
    g, x, y, classes = prepared(lib)
    return lib, rate, seed, run_seed(g, x, y, len(classes), rate, seed)


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    mean, lo, hi = mean_ci(d)
    return {"diferenca": mean, "ic95": [lo, hi], "fracao_seeds_a_maior": float((d > 0).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--libs", nargs="+", default=LIBS)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    out_dir = ROOT / "resultados"
    out_dir.mkdir(exist_ok=True)
    started = time.time()

    graphs = {}
    for lib in args.libs:
        g, x, y, classes = prepared(lib)
        rep = structural_report(g)
        rep.update(biblioteca=lib, versao=g.version, classes=len(classes), nos_rotulados_usados=int((y >= 0).sum()),
                   dimensao_features=int(x.shape[1]), nomes_das_classes=classes)
        graphs[lib] = rep
        print(f"{lib} {g.version}: {g.n} módulos, {len(g.edges)} arestas, {len(classes)} classes, homofilia {rep['homofilia_de_arestas']:.2f}", flush=True)

    tasks = [(lib, r, s) for lib in args.libs for r in RATES for s in range(args.seeds)]
    raw: dict = {}
    with Pool(args.jobs) as pool:
        for i, (lib, rate, seed, res) in enumerate(pool.imap_unordered(task, tasks), 1):
            raw.setdefault(lib, {}).setdefault(str(rate), {})[seed] = res
            if i % 20 == 0:
                print(f"  {i}/{len(tasks)} ({time.time() - started:.0f}s)", flush=True)

    summary: dict = {}
    for lib in args.libs:
        summary[lib] = {}
        for rate in RATES:
            cell = raw[lib][str(rate)]
            seeds = sorted(cell)
            per = {m: {k: mean_ci([cell[s][m][k] for s in seeds]) for k in ("acc", "f1_macro")} for m in METHODS}
            acc = {m: [cell[s][m]["acc"] for s in seeds] for m in METHODS}
            summary[lib][str(rate)] = {
                "metodos": {m: {k: list(v) for k, v in d.items()} for m, d in per.items()},
                "gcn_menos_mlp": paired(acc["gcn"], acc["mlp"]),
                "gcn_menos_gcn_embaralhado": paired(acc["gcn"], acc["gcn_embaralhado"]),
                "gcn_menos_sgc": paired(acc["gcn"], acc["sgc"]),
            }

    result = {"seeds": args.seeds, "taxas_de_rotulos": RATES, "grafos": graphs, "resumo": summary,
              "segundos": round(time.time() - started)}
    (out_dir / "resultados.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    write_markdown(result, out_dir / "RESULTADOS.md")
    write_figures(result, out_dir)
    print(f"pronto em {time.time() - started:.0f}s")
    return 0


def write_markdown(res: dict, path: Path) -> None:
    L = ["# Resultados", "", f"{res['seeds']} divisões aleatórias estratificadas por configuração; média e IC 95% por bootstrap **sobre as divisões** "
         "(a variabilidade entre divisões, não entre bibliotecas). Métrica: acurácia no conjunto de teste (40% dos módulos rotulados).", ""]
    L += ["## Grafos", "", "| Biblioteca | Versão | Módulos | Arestas | Classes | Homofilia | Modularidade da partição real | SCC com ciclo | Maior SCC | SCC entre subpacotes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lib, g in res["grafos"].items():
        L.append(f"| {lib} | {g['versao']} | {g['modulos']} | {g['arestas']} | {g['classes']} | {g['homofilia_de_arestas']:.2f} | "
                 f"{g['modularidade_da_particao_real']:.2f} | {g['scc_com_ciclo']} | {g['maior_scc']} | {g['scc_entre_subpacotes']} |")
    for lib in res["resumo"]:
        L += ["", f"## {lib}", "", "| Método | " + " | ".join(f"{int(r * 100)}% de rótulos" for r in res["taxas_de_rotulos"]) + " |", "|---|" + "---|" * len(res["taxas_de_rotulos"])]
        for m, name in NAMES.items():
            cells = []
            for r in res["taxas_de_rotulos"]:
                mean, lo, hi = res["resumo"][lib][str(r)]["metodos"][m]["acc"]
                cells.append(f"{mean:.3f} [{lo:.2f}–{hi:.2f}]")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L += ["", "Diferença pareada de acurácia (IC 95% sobre as divisões; fração das divisões em que o primeiro vence):", ""]
        for key, label in (("gcn_menos_mlp", "GCN − MLP"), ("gcn_menos_gcn_embaralhado", "GCN − GCN com arestas embaralhadas"), ("gcn_menos_sgc", "GCN − SGC")):
            parts = []
            for r in res["taxas_de_rotulos"]:
                d = res["resumo"][lib][str(r)][key]
                parts.append(f"{int(r * 100)}%: {d['diferenca']:+.3f} [{d['ic95'][0]:+.3f}, {d['ic95'][1]:+.3f}] ({d['fracao_seeds_a_maior']:.0%})")
            L.append(f"- **{label}** — " + "; ".join(parts))
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_figures(res: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    libs = list(res["resumo"])
    rates = res["taxas_de_rotulos"]
    fig, axes = plt.subplots(1, len(libs), figsize=(3.6 * len(libs), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    style = {"mlp": ("C7", "o"), "sgc": ("C2", "s"), "gcn": ("C3", "D"), "gcn_embaralhado": ("C1", "x"), "label_spreading": ("C0", "^")}
    for ax, lib in zip(axes, libs):
        for m, (color, marker) in style.items():
            mean = [res["resumo"][lib][str(r)]["metodos"][m]["acc"][0] for r in rates]
            lo = [res["resumo"][lib][str(r)]["metodos"][m]["acc"][1] for r in rates]
            hi = [res["resumo"][lib][str(r)]["metodos"][m]["acc"][2] for r in rates]
            xs = [r * 100 for r in rates]
            ax.plot(xs, mean, color=color, marker=marker, label=NAMES[m], lw=1.6)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.12)
        ax.set_title(f"{lib} (homofilia {res['grafos'][lib]['homofilia_de_arestas']:.2f})", fontsize=10)
        ax.set_xlabel("% de módulos rotulados no treino"); ax.set_xticks([r * 100 for r in rates]); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Acurácia no teste")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "curvas_taxa_de_rotulos.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for lib in libs:
        gains = [res["resumo"][lib][str(r)]["gcn_menos_mlp"]["diferenca"] * 100 for r in rates]
        ax.plot([res["grafos"][lib]["homofilia_de_arestas"]] * len(rates), gains, "o", alpha=0.6, label=lib)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Homofilia de arestas do grafo"); ax.set_ylabel("Ganho do GCN sobre o MLP (pontos percentuais)")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "ganho_vs_homofilia.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
