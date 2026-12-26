# Candidatos a revisão de arquitetura (exploratório)

Discordância entre o subpacote real e o previsto pela GCN em validação cruzada de 5 dobras (confiança ≥ 0,9). **Não são erros comprovados**: servem como lista de leitura para um revisor humano. Ninguém verificou estes casos.

## sklearn 1.9.1 — acurácia em validação cruzada: 0.805; 2 candidatos

| Módulo | Subpacote real | Previsto pela GCN | Confiança |
|---|---|---|---|
| `sklearn.preprocessing` | sklearn.preprocessing | sklearn.utils | 1.00 |
| `sklearn.utils.optimize` | sklearn.utils | sklearn.linear_model | 0.91 |

## pandas 3.0.5 — acurácia em validação cruzada: 0.871; 2 candidatos

| Módulo | Subpacote real | Previsto pela GCN | Confiança |
|---|---|---|---|
| `pandas.util._doctools` | pandas.util | pandas.plotting | 0.99 |
| `pandas.util._decorators` | pandas.util | pandas.core | 0.96 |

## networkx 3.7 — acurácia em validação cruzada: 0.967; 0 candidatos

| Módulo | Subpacote real | Previsto pela GCN | Confiança |
|---|---|---|---|

## scipy 1.18.1 — acurácia em validação cruzada: 0.944; 5 candidatos

| Módulo | Subpacote real | Previsto pela GCN | Confiança |
|---|---|---|---|
| `scipy._lib._bunch` | scipy._lib | scipy.stats | 1.00 |
| `scipy._lib.uarray` | scipy._lib | scipy.fft | 0.96 |
| `scipy._lib._sparse` | scipy._lib | scipy.optimize | 0.95 |
| `scipy._lib._public_api` | scipy._lib | scipy.io | 0.93 |
| `scipy._lib._array_api_override` | scipy._lib | scipy._external | 0.90 |

## numpy 2.5.3 — acurácia em validação cruzada: 0.959; 1 candidatos

| Módulo | Subpacote real | Previsto pela GCN | Confiança |
|---|---|---|---|
| `numpy._core.overrides` | numpy._core | numpy.lib | 0.95 |
