# 🕸️ GNN para recuperar a arquitetura de software

[![CI](https://github.com/stroiekt-design/gnn-arquitetura-software/actions/workflows/ci.yml/badge.svg)](https://github.com/stroiekt-design/gnn-arquitetura-software/actions)

> **Estudo de pesquisa, arquivado como referência.** Este repositório registra uma investigação (e a correção de uma tarefa circular que eu mesmo encontrei). Não é um produto e não recebe novas funcionalidades. Os projetos aplicados do portfólio são o [rag-cambio](https://github.com/stroiekt-design/rag-cambio), o [agente-analista-dados](https://github.com/stroiekt-design/agente-analista-dados) e o [llmeval-cambio](https://github.com/stroiekt-design/llmeval-cambio).

## ⚡ Em 30 segundos

- **Pergunta:** o grafo de dependências de um código ajuda a descobrir a que subsistema cada módulo pertence?
- **Resposta honesta: ajuda um pouco.** Com um rótulo independente das pastas (comunidades de co-mudança no histórico git, 7 bibliotecas), a GCN **com a informação de pastas** supera a regra de "olhar a pasta" em **+3,9 pontos percentuais** (IC 95% +1,2 a +6,7). A GCN sozinha **não** supera a regra de forma confiável (tabela na seção "Meta-análise em 7 bibliotecas").
- **Por que isso importa:** meu estudo inicial usava a pasta como rótulo, e uma regra de pasta acertava 100%, ou seja, a tarefa era circular. Detectei isso, refiz o estudo e deixei os dois resultados no repositório.
- **Limite:** rótulos de co-mudança são ruidosos (acurácia 30–79%), as 7 bibliotecas são todas de ciência de dados em Python, o trabalho não foi revisado por pares e o baseline com Claude não foi executado (sem chave de API).
- **Rodar:** `pip install -e ".[dev]" && pytest && python experimentos/run_all.py --seeds 3 --libs networkx`
- **O que o projeto demonstra:** GCN em NumPy com retropropagação verificada por diferenças finitas, controles experimentais, bootstrap, meta-análise, CLI de deriva para CI, API e Docker.

Estudo empírico e replicável: **o grafo de dependências ajuda a prever a que subsistema cada módulo pertence?** Usamos o código real de cinco bibliotecas Python (scikit-learn, pandas, networkx, scipy, numpy), uma **rede neural de grafos (GCN) escrita em NumPy** com retropropagação à mão e um protocolo experimental com controles, várias divisões aleatórias e intervalos de confiança.

📄 **Relatório completo:** [`docs/RELATORIO.md`](docs/RELATORIO.md) · 📊 **Tabelas:** [`resultados/RESULTADOS.md`](resultados/RESULTADOS.md)

## ⚠️ Ressalva metodológica e estudo complementar

Nas tabelas do estudo original (mais abaixo), o rótulo é o subpacote de 1º nível, derivado do caminho: uma **regra de diretório acerta 100%** (`resultados/regra_diretorio_tarefa_original.json`), então esses números medem a reconstrução de pastas sem ver o caminho. O relatório (seção 4.1) repete o estudo com **rótulo independente do caminho (comunidades de co-mudança no histórico git)**: ali a regra de diretório deixa de ser trivial e o ganho da GCN sobre ela é **modesto e heterogêneo** (scikit-learn +7 a +12 pp; scipy −3,4 pp com 10% de rótulos; pandas sem diferença). Tabelas: [`resultados/RESULTADOS_COCHANGE.md`](resultados/RESULTADOS_COCHANGE.md). Motivação: Jabeen et al., arXiv 2610.41628 (2026). Registro de pesquisa: [`docs/research_log.md`](docs/research_log.md).

**Atualização (diagnóstico do gargalo):** a GCN passou a poder usar a pasta do módulo (*GCN + pastas* e *GCN × prior de diretório*, `docs/RELATORIO.md` §4.2). Contra a regra de diretório nos rótulos de co-mudança, o ganho é de +0,4 a +12 p.p. em 14 das 15 células de 5 bibliotecas (a outra é −1,3 p.p., não significativa), e significativo (IC 95% exclui 0) em 11 delas, sem nenhuma célula significativamente negativa; as acurácias absolutas ficam em 30–79% porque os rótulos são ruidosos.

## Estudo original (rótulo = pasta, tarefa circular: ver ressalva acima)

![Curvas por taxa de rótulos](resultados/curvas_taxa_de_rotulos.svg)

20 divisões estratificadas por biblioteca e taxa de rótulos (5% a 40%); acurácia no teste, IC 95% por bootstrap sobre as divisões.

1. **A GCN supera o MLP idêntico (sem propagação) nas 20 configurações**, de **+4,8 a +27,6 pontos percentuais**, com IC 95% sempre acima de zero.
2. **O ganho vem da estrutura real:** com as arestas embaralhadas, a GCN cai muito abaixo do MLP (ex.: scipy, 5%: 0,185 contra 0,397). Um grafo extraído errado é pior do que nenhum grafo.
3. **Surpresa:** uma GCN **sem features lexicais** (só a identidade do nó) fica a 3,3 pp da GCN completa ou menos (em 5% de rótulos, no scipy, é 2,1 pp melhor). Nestas bibliotecas, a estrutura carrega quase o mesmo sinal que o vocabulário do código (com a ressalva do cenário transdutivo, explicada no relatório).
4. **O ganho não segue a homofilia de forma simples** (scikit-learn tem a menor homofilia e o menor ganho, mas pandas ganha menos que scipy e numpy com homofilia parecida). Com 5 bibliotecas, isso é uma observação, não uma conclusão.

| Biblioteca | Módulos | Homofilia | MLP (40%) | **GCN (40%)** | Controle embaralhado |
|---|---|---|---|---|---|
| scikit-learn 1.9.1 | 277 | 0,32 | 0,767 | **0,815** | 0,337 |
| pandas 3.0.5 | 298 | 0,61 | 0,794 | **0,880** | 0,668 |
| networkx 3.7 | 288 | 0,71 | 0,841 | **0,959** | 0,703 |
| scipy 1.18.1 | 601 | 0,63 | 0,680 | **0,930** | 0,286 |
| numpy 2.5.3 | 167 | 0,66 | 0,707 | **0,949** | 0,316 |

## Como funciona

```
código-fonte da biblioteca ──ast──► grafo de imports (nós = módulos, arestas = "importa")
                              └──► features: TF-IDF de identificadores e docstrings
rótulo = subpacote de 1º nível     ┌ GCN (NumPy):  Z = Â · ReLU(Â X W0) · W1
                                   ├ MLP         (mesma classe, Â = I)
                                   ├ SGC         (regressão softmax em Â² X)
                                   ├ Label spreading (só o grafo)
                                   └ controles: arestas embaralhadas, sem features
```

- `extract.py`: extração por `ast`, com resolução de imports relativos e absolutos.
- `nn.py`: GCN, SGC, regressão softmax e Adam em NumPy/SciPy. Os gradientes são verificados contra diferenças finitas nos testes.
- `experiment.py`: divisões estratificadas, treino de todos os métodos, bootstrap.
- `analysis.py`: homofilia, modularidade, componentes fortemente conexos e PageRank com networkx.
- `llm_baseline.py`: baseline zero-shot com Claude (implementado e testado com cliente simulado; **não executado**, sem números neste repositório).

## Como reproduzir

```bash
git clone https://github.com/stroiekt-design/gnn-arquitetura-software.git
cd gnn-arquitetura-software
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                # 35 testes
pip install scikit-learn pandas networkx scipy numpy  # as bibliotecas analisadas (se faltarem)
python experimentos/run_all.py --seeds 20 --jobs 2    # ~15 min em 2 núcleos, sem GPU
python experimentos/figura_svg.py                      # figuras SVG a partir do resultados.json
python experimentos/candidatos_deriva.py              # análise exploratória
# estudo com rótulo de co-mudança (clones sem blobs, ~10 min):
for r in networkx/networkx scikit-learn/scikit-learn pandas-dev/pandas scipy/scipy numpy/numpy; do
  git clone -q --filter=blob:none --no-checkout --shallow-since=2021-06-01 https://github.com/$r /tmp/repos/$(basename $r); done
python experimentos/run_cochange.py --repos /tmp/repos --seeds 10
# API (opcional): pip install -e ".[api]" && uvicorn gnnarq.api:app
```

Os números dependem das **versões** das bibliotecas analisadas, registradas na tabela de grafos de [`resultados/RESULTADOS.md`](resultados/RESULTADOS.md) (o `resultados.json` completo é gerado por `run_all.py` e não é versionado).

## Meta-análise em 7 bibliotecas e uso em CI

O estudo de co-mudança foi ampliado de 5 para **7 bibliotecas** (`sympy` e `statsmodels` entraram; `matplotlib` foi tentado e **excluído**, porque o pacote vive em `lib/matplotlib/` no repositório e o extrator de co-mudança assume `pacote/` na raiz). Diferença de acurácia em relação à regra de diretório, média das 3 taxas de rótulos por biblioteca e combinada por efeito aleatório (DerSimonian-Laird; intervalo de Hartung-Knapp com 6 g.l., o mais conservador), unidade = biblioteca (k = 7):

| Método vs. regra de diretório | Efeito combinado | IC 95% (DL) | IC 95% (Hartung-Knapp) | Por biblioteca (pp) |
|---|---|---|---|---|
| GCN | +2,6 pp | [+0,2, +5,0] | [−0,8, +6,0] | networkx +3,9 · sklearn +9,9 · pandas +1,6 · scipy −0,1 · numpy +2,9 · sympy +4,5 · statsmodels −2,9 |
| **GCN + pastas como features** | **+3,9 pp** | [+1,9, +6,0] | **[+1,2, +6,7]** | +3,9 · +9,7 · +3,6 · +2,1 · +3,0 · +5,9 · −0,3 |
| GCN × prior de diretório | +3,2 pp | [+1,2, +5,3] | [+0,2, +6,3] | +4,1 · +10,0 · +1,8 · +1,4 · +3,7 · +5,0 · −2,0 |

Leitura: a GCN sozinha **não** supera a regra de diretório de forma confiável; a GCN **com a informação de pastas** supera, por pouco (+3,9 pp), de forma consistente em 6 de 7 bibliotecas e sem empatar nem perder em nenhuma significativamente (em `statsmodels` fica empatada). Os rótulos de co-mudança são ruidosos (acurácia absoluta 30–79%), os 7 projetos são todos de ciência de dados em Python e o efeito é pequeno: isto sustenta "ajuda um pouco, de forma robusta", não "recupera a arquitetura". Dados em `resultados/meta_analise_cochange.json` e `resultados/resultados_cochange_extra.json`.

**CLI para o seu repositório** (checagem de deriva de arquitetura no CI):

```bash
gnnarq caminho/do/pacote --json relatorio.json --falhar-se-acima 5
```

Constrói o grafo de imports do pacote em disco, mostra métricas estruturais (ciclos, homofilia) e lista módulos cujo subpacote o grafo contradiz (validação cruzada, confiança ≥ 0,9). Sai com código 1 acima do limite. **Candidatos são sugestões de leitura, não erros**; em pacotes cujos subpacotes já refletem o grafo (como o `networkx`, 0 candidatos, acurácia de CV 0,97) a lista sai vazia, e o rótulo é o próprio diretório, então a acurácia alta é em parte circular (ver ressalva acima).

## Operação em produção

`GNNARQ_LIBS` (bibliotecas permitidas na API), `GNN_API_KEYS` (chaves em `X-API-Key`), `GNN_RATE_LIMIT` (req/min), `X-Request-ID` nos logs JSON, `/metrics` (Prometheus), `HEALTHCHECK` e `docker-compose.yml` endurecido. Ver `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`.

## Docker (verificado)

```bash
docker build -t gnnarq . && docker run --rm -p 8000:8000 gnnarq
```

Build e execução foram testados de verdade (não só escritos): `/health` e `POST /compare` responderam com a imagem de 745 MB. Observação: em ambientes atrás de proxy HTTPS corporativo o `pip` dentro do build pode rejeitar o certificado; nesse caso passe o CA da empresa via `PIP_CERT`. O Dockerfile do repositório não muda.

## Baseline com LLM local (sem chave)

`python experimentos/run_llm_local.py` classifica módulos do networkx por subpacote, zero-shot, com o **Qwen2.5-1.5B-Instruct** em CPU (sem caminho e sem rótulos de treino): **acurácia 23,9% em 276 módulos (IC 95% ≈ 19–29%)**, abaixo da classe majoritária (72,5%) e muito abaixo da GCN e da regra de diretório. É o resultado de um modelo **pequeno**; não permite concluir nada sobre LLMs de fronteira, e o baseline com Claude segue sem execução (exige `ANTHROPIC_API_KEY`).

## Limitações

- O rótulo é a estrutura de diretórios, não uma arquitetura documentada por especialistas.
- Cenário **transdutivo**: propaga rótulos em um grafo conhecido; não classifica módulos novos.
- 5 bibliotecas não formam uma amostra aleatória; os intervalos refletem a variação entre divisões, não entre sistemas.
- Hiperparâmetros fixos (padrões de Kipf & Welling), sem ajuste.
- A extração estática de imports conta importações dentro de funções e reexportações em `__init__`, o que cria componentes fortemente conexos enormes; não leia isso como dívida arquitetural.
- Trabalho independente, **não revisado por pares**. Relaciona-se a Jabeen et al. (2026), que estudam o mesmo problema em 10 sistemas Java e C/C++.

## Estrutura

```
src/gnnarq/      extract, nn, baselines, experiment, analysis, llm_baseline
experimentos/    run_all.py (estudo completo), run_cochange.py, figura_svg.py, candidatos_deriva.py
resultados/      tabelas (.md), figuras (.svg), meta-análise e candidatos a revisão
docs/            RELATORIO.md (relatório no formato de artigo)
tests/           35 testes
```

## Licença

MIT
