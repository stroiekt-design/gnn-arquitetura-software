"""Gera as figuras do estudo como SVG leve (texto puro) a partir de resultados/resultados.json.

Uso: python experimentos/figura_svg.py   # escreve resultados/*.svg
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "resultados"
STYLE = {  # método -> (nome, cor)
    "mlp": ("MLP", "#7f7f7f"),
    "sgc": ("SGC", "#2ca02c"),
    "gcn": ("GCN", "#d62728"),
    "gcn_embaralhado": ("GCN, arestas embaralhadas", "#ff7f0e"),
    "label_spreading": ("Label spreading", "#1f77b4"),
}
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def curvas(res: dict) -> str:
    libs, rates = list(res["resumo"]), res["taxas_de_rotulos"]
    pw, ph, left, top, gap = 190, 170, 46, 34, 14
    width = left + len(libs) * (pw + gap) + 6
    height = top + ph + 78
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="10">',
           f'<rect width="{width}" height="{height}" fill="white"/>']
    ymin, ymax = 0.0, 1.0

    def px(i: int, r: float) -> float:
        x0 = left + i * (pw + gap)
        return x0 + 8 + (r - rates[0]) / (rates[-1] - rates[0]) * (pw - 16)

    def py(v: float) -> float:
        return top + ph - (v - ymin) / (ymax - ymin) * ph

    for i, lib in enumerate(libs):
        x0 = left + i * (pw + gap)
        out.append(f'<rect x="{x0}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#bbb"/>')
        hom = res["grafos"][lib]["homofilia_de_arestas"]
        out.append(f'<text x="{x0 + pw / 2}" y="{top - 10}" text-anchor="middle" font-size="11">{lib} (homofilia {hom:.2f})</text>')
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            y = py(v)
            out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eee"/>')
            if i == 0:
                out.append(f'<text x="{x0 - 4}" y="{y + 3:.1f}" text-anchor="end">{v:.2f}</text>')
        for r in rates:
            out.append(f'<text x="{px(i, r):.1f}" y="{top + ph + 12}" text-anchor="middle">{int(r * 100)}</text>')
        for m, (_, color) in STYLE.items():
            pts = " ".join(f"{px(i, r):.1f},{py(res['resumo'][lib][str(r)]['metodos'][m]['acc'][0]):.1f}" for r in rates)
            dash = ' stroke-dasharray="4 3"' if m == "gcn_embaralhado" else ""
            out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8"{dash}/>')
    out.append(f'<text x="{left + (width - left) / 2}" y="{top + ph + 28}" text-anchor="middle">% de módulos rotulados no treino</text>')
    out.append(f'<text transform="translate(12 {top + ph / 2}) rotate(-90)" text-anchor="middle">Acurácia no teste (média das divisões)</text>')
    lx = left
    for m, (name, color) in STYLE.items():
        out.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{top + ph + 50}" y2="{top + ph + 50}" stroke="{color}" stroke-width="2"/>')
        out.append(f'<text x="{lx + 22}" y="{top + ph + 54}">{name}</text>')
        lx += 22 + 6.2 * len(name) + 16
    out.append("</svg>")
    return "\n".join(out) + "\n"


def ganho(res: dict) -> str:
    libs, rates = list(res["resumo"]), res["taxas_de_rotulos"]
    w, h, left, top, bottom = 480, 300, 52, 16, 48
    xs = [res["grafos"][lib]["homofilia_de_arestas"] for lib in libs]
    xmin, xmax = min(xs) - 0.05, max(xs) + 0.05
    gains = {lib: [res["resumo"][lib][str(r)]["gcn_menos_mlp"]["diferenca"] * 100 for r in rates] for lib in libs}
    ymax = max(max(g) for g in gains.values()) + 3
    pw, ph = w - left - 110, h - top - bottom

    def px(v: float) -> float:
        return left + (v - xmin) / (xmax - xmin) * pw

    def py(v: float) -> float:
        return top + ph - v / ymax * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="10">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#bbb"/>']
    for v in range(0, int(ymax) + 1, 5):
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{left - 4}" y="{py(v) + 3:.1f}" text-anchor="end">{v}</text>')
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        if xmin <= t <= xmax:
            out.append(f'<text x="{px(t):.1f}" y="{top + ph + 12}" text-anchor="middle">{t:.1f}</text>')
    for k, lib in enumerate(libs):
        c = PALETTE[k % len(PALETTE)]
        for g in gains[lib]:
            out.append(f'<circle cx="{px(xs[k]):.1f}" cy="{py(g):.1f}" r="4" fill="{c}" fill-opacity="0.6"/>')
        out.append(f'<circle cx="{left + pw + 16}" cy="{top + 14 + 16 * k}" r="4" fill="{c}"/>')
        out.append(f'<text x="{left + pw + 24}" y="{top + 18 + 16 * k}">{lib}</text>')
    out.append(f'<text x="{left + pw / 2}" y="{h - 12}" text-anchor="middle">Homofilia de arestas do grafo</text>')
    out.append(f'<text transform="translate(12 {top + ph / 2}) rotate(-90)" text-anchor="middle">Ganho da GCN sobre o MLP (pontos percentuais)</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    res = json.loads((RES / "resultados.json").read_text(encoding="utf-8"))
    (RES / "curvas_taxa_de_rotulos.svg").write_text(curvas(res), encoding="utf-8")
    (RES / "ganho_vs_homofilia.svg").write_text(ganho(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
