# Resultados com verdade-terreno de co-mudança (independente do caminho)

Rótulo = comunidade Louvain do grafo de co-mudança do histórico git (desde 2021-06). 10 divisões por célula; acurácia no teste, média [IC95% bootstrap].

## sympy — 482 módulos rotulados, 18 comunidades

| Método | 10% rótulos | 20% rótulos | 40% rótulos |
|---|---|---|---|
| Regra de diretório | 0.494 [0.47–0.52] | 0.583 [0.57–0.60] | 0.609 [0.59–0.63] |
| MLP (só features) | 0.486 [0.46–0.51] | 0.577 [0.56–0.60] | 0.628 [0.62–0.64] |
| SGC (K=2) | 0.509 [0.49–0.53] | 0.534 [0.51–0.56] | 0.544 [0.52–0.56] |
| GCN | 0.553 [0.53–0.57] | 0.613 [0.59–0.63] | 0.657 [0.64–0.67] |
| Label spreading (só grafo) | 0.436 [0.41–0.46] | 0.471 [0.44–0.51] | 0.494 [0.47–0.52] |
| GCN + pastas como features | 0.554 [0.53–0.58] | 0.635 [0.62–0.66] | 0.673 [0.66–0.68] |
| GCN × prior de diretório (peso na validação) | 0.556 [0.54–0.58] | 0.616 [0.60–0.64] | 0.663 [0.65–0.68] |

GCN − regra de diretório: 10%: +0.059 [+0.036, +0.078]; 20%: +0.030 [+0.006, +0.047]; 40%: +0.048 [+0.034, +0.061]
GCN + pastas como features − regra de diretório: 10%: +0.060 [+0.037, +0.083]; 20%: +0.052 [+0.033, +0.067]; 40%: +0.064 [+0.047, +0.080]

GCN × prior de diretório (peso na validação) − regra de diretório: 10%: +0.063 [+0.040, +0.079]; 20%: +0.033 [+0.015, +0.050]; 40%: +0.054 [+0.039, +0.068]


## statsmodels — 280 módulos rotulados, 15 comunidades

| Método | 10% rótulos | 20% rótulos | 40% rótulos |
|---|---|---|---|
| Regra de diretório | 0.533 [0.51–0.55] | 0.646 [0.62–0.67] | 0.709 [0.69–0.73] |
| MLP (só features) | 0.373 [0.35–0.39] | 0.495 [0.47–0.52] | 0.581 [0.55–0.61] |
| SGC (K=2) | 0.466 [0.43–0.50] | 0.559 [0.54–0.58] | 0.617 [0.59–0.64] |
| GCN | 0.505 [0.47–0.55] | 0.612 [0.58–0.64] | 0.684 [0.65–0.72] |
| Label spreading (só grafo) | 0.423 [0.39–0.46] | 0.537 [0.52–0.56] | 0.623 [0.59–0.65] |
| GCN + pastas como features | 0.533 [0.50–0.57] | 0.640 [0.61–0.66] | 0.705 [0.67–0.74] |
| GCN × prior de diretório (peso na validação) | 0.511 [0.47–0.55] | 0.621 [0.59–0.64] | 0.696 [0.67–0.72] |

GCN − regra de diretório: 10%: -0.027 [-0.070, +0.015]; 20%: -0.035 [-0.074, +0.005]; 40%: -0.025 [-0.058, +0.008]
GCN + pastas como features − regra de diretório: 10%: +0.000 [-0.034, +0.033]; 20%: -0.006 [-0.049, +0.035]; 40%: -0.004 [-0.035, +0.028]

GCN × prior de diretório (peso na validação) − regra de diretório: 10%: -0.022 [-0.063, +0.018]; 20%: -0.025 [-0.062, +0.010]; 40%: -0.013 [-0.049, +0.024]


