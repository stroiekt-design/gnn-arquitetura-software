"""CLI: analisa um pacote Python em disco (ex.: checkout do seu repositório) e aponta deriva de arquitetura.

    gnnarq caminho/do/pacote [--json saida.json] [--max-candidatos 10] [--falhar-se-acima N]

Com `--falhar-se-acima N` o processo termina com código 1 se houver mais de N candidatos, para usar como porta no CI.
Os candidatos são sugestões de leitura, não erros comprovados.
"""

from __future__ import annotations

import argparse
import json
import sys

from .analysis import structural_report
from .drift import drift_candidates
from .extract import build_graph_from_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gnnarq", description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("pacote", help="pasta do pacote (contém __init__.py)")
    ap.add_argument("--json", dest="saida", help="grava o relatório completo em JSON")
    ap.add_argument("--max-candidatos", type=int, default=10)
    ap.add_argument("--falhar-se-acima", type=int, default=None, help="código 1 se houver mais candidatos que isto")
    args = ap.parse_args(argv)
    try:
        g = build_graph_from_path(args.pacote)
    except ValueError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2
    report = {"estrutura": structural_report(g), "deriva": drift_candidates(g)}
    s, d = report["estrutura"], report["deriva"]
    print(f"{g.library}: {s['modulos']} módulos, {s['arestas']} dependências, {s['scc_com_ciclo']} ciclos, "
          f"homofilia de arestas {s['homofilia_de_arestas']:.2f}")
    if not d["avaliavel"]:
        print(f"deriva: não avaliável ({d['motivo']})")
    else:
        print(f"deriva: acurácia em validação cruzada {d['acuracia_cv']:.2f}; {len(d['candidatos'])} candidatos (sugestões de leitura)")
        for c in d["candidatos"][: args.max_candidatos]:
            print(f"  {c['modulo']}: está em {c['real']}, o grafo sugere {c['previsto']} (confiança {c['confianca']})")
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    if args.falhar_se_acima is not None and d["avaliavel"] and len(d["candidatos"]) > args.falhar_se_acima:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
