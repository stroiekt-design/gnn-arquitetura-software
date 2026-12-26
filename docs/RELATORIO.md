# Quando o grafo de dependências ajuda a recuperar a arquitetura de software? Um estudo com GCN em cinco bibliotecas Python

**Autor:** Tarso José Stroiek · **Escopo:** estudo empírico replicável; não é um artigo revisado por pares.

## Resumo

Recuperar a arquitetura de um sistema (a que subsistema cada módulo pertence) é um problema clássico de engenharia de software. Tratamos o problema como **classificação semissupervisionada de nós** no grafo de dependências de cinco bibliotecas Python reais (scikit-learn 1.9.1, pandas 3.0.5, networkx 3.7, scipy 1.18.1, numpy 2.5.3) e comparamos uma **GCN escrita em NumPy**, com retropropagação à mão e verificada por diferenças finitas, contra um MLP idêntico sem propagação, SGC, label spreading e controles com arestas embaralhadas. Em 20 divisões estratificadas por biblioteca e taxa de rótulos (5% a 40%), a GCN superou o MLP em todas as 20 configurações, entre +4,8 e +27,6 pontos percentuais de acurácia, com intervalos de confiança de 95% sempre acima de zero. O controle com arestas embaralhadas cai muito abaixo do MLP, o que mostra que o ganho vem da **estrutura real** e que um grafo errado prejudica. Um resultado inesperado: uma GCN **sem nenhuma feature lexical**, só com a identidade do nó, iguala a GCN com features, o que indica que, nestas bibliotecas, o grafo de dependências carrega quase todo o sinal que o vocabulário do código carrega. O ganho não acompanha de forma simples a homofilia do grafo.

## 1. Problema e motivação

Arquiteturas degradam: com o tempo, módulos passam a depender de partes às quais não pertencem, e a estrutura de diretórios deixa de refletir a estrutura real. Técnicas de recuperação de arquitetura agrupam módulos por dependências e por vocabulário. Trabalhos recentes aplicam redes neurais de grafos ao problema, por exemplo NEGAR (APSEC 2022), GAER e ClassLAR, e Jabeen et al. (2026) investigam, em 10 sistemas Java e C/C++, **quando** o grafo de dependências ajuda no mapeamento código-arquitetura, ligando o benefício à conectividade e à homofilia do grafo. Este estudo é uma contrapartida pequena e independente: outro ecossistema (Python), bibliotecas conhecidas, código aberto e totalmente replicável, e uma GCN implementada do zero para que cada passo seja inspecionável.

**Pergunta de pesquisa.** Dado o rótulo de uma fração dos módulos, o quanto o grafo de dependências melhora a previsão do subpacote dos demais, em relação a usar só o vocabulário do código?

## 2. Dados

Para cada biblioteca, o extrator (`extract.py`) percorre os arquivos `.py` instalados, exclui testes e código vendorizado, e interpreta o código com `ast`:

- **Nó:** módulo (um `__init__.py` representa o pacote).
- **Aresta u → v:** u importa v, resolvido dentro da biblioteca, incluindo importações relativas e `from pacote import submódulo`. Importações dentro de funções também contam.
- **Rótulo:** subpacote de primeiro nível. Módulos soltos na raiz ficam sem rótulo: participam do grafo e da propagação, mas não do treino nem do teste. Subpacotes com menos de 8 módulos são descartados como classe pelo mesmo motivo.
- **Features:** TF-IDF (até 1500 termos, `min_df=2`) de identificadores definidos e usados (nomes de funções, classes, argumentos, atributos, palavras-chave) separados por `snake_case` e `camelCase`, mais docstrings. Os nomes dos imports e o caminho do módulo ficam de fora para que o vocabulário não entregue o rótulo por vazamento.

| Biblioteca | Módulos | Arestas | Classes | Homofilia de arestas | Modularidade da partição real |
|---|---|---|---|---|---|
| scikit-learn 1.9.1 | 277 | 1622 | 10 | 0,32 | 0,13 |
| pandas 3.0.5 | 298 | 2516 | 5 | 0,61 | 0,13 |
| networkx 3.7 | 288 | 784 | 6 | 0,71 | 0,28 |
| scipy 1.18.1 | 601 | 1883 | 15 | 0,63 | 0,52 |
| numpy 2.5.3 | 167 | 536 | 6 | 0,66 | 0,45 |

A homofilia de arestas é a fração das arestas entre nós rotulados cujos extremos têm o mesmo subpacote (McPherson et al., 2001). A modularidade (Newman, 2006) é a da partição formada pelos subpacotes reais. O matplotlib foi extraído, mas excluído do experimento porque só 2 subpacotes têm 8 módulos ou mais.

## 3. Métodos

Todos os modelos de rede neural estão em `nn.py`, em NumPy e SciPy.

- **GCN** (Kipf & Welling, 2017): Z = Â · ReLU(Â X W₀) · W₁ com Â = D^(-1/2)(A + I)D^(-1/2), onde A é a dependência simetrizada. Dropout 0,5 nas ativações ocultas, 64 unidades, decaimento de peso 5·10⁻⁴ na primeira camada, Adam com taxa 0,01, parada antecipada pela perda de validação. A retropropagação foi escrita à mão e é testada contra diferenças finitas (`tests/test_gnn.py`).
- **MLP:** a mesma classe `GCN` com Â = I (`adj=None`), de modo que a ablação "com grafo vs. sem grafo" muda **somente** a propagação; um teste confirma que `adj=None` e Â = I dão o mesmo modelo.
- **SGC** (Wu et al., 2019): regressão softmax sobre Â² X.
- **Label spreading** (Zhou et al., 2004): só o grafo e os rótulos de treino, sem features.
- **GCN com arestas embaralhadas:** controle. Mantém o número de arestas e sorteia os destinos ao acaso.
- **GCN sem features:** X = I (identidade). O modelo só enxerga a estrutura.

**Protocolo.** Cenário transdutivo: features e arestas de todos os nós são visíveis, só os rótulos de teste e validação ficam ocultos. Por classe: 40% teste, 10% validação e uma fração `r` ∈ {5%, 10%, 20%, 40%} para treino (mínimo 1). 20 divisões aleatórias por (biblioteca, `r`), com as mesmas divisões para todos os métodos, o que permite **diferenças pareadas**. Os intervalos de 95% são por bootstrap sobre as 20 divisões. **Os hiperparâmetros da GCN não foram ajustados**: são os padrões de Kipf & Welling, aplicados igualmente a todas as bibliotecas e a todos os métodos neurais, para não beneficiar nenhum deles.

## 4. Resultados

Tabelas completas, com intervalos, em [`resultados/RESULTADOS.md`](../resultados/RESULTADOS.md) e figuras em [`resultados/`](../resultados). Acurácia no teste (média das 20 divisões):

| Biblioteca | Taxa | MLP | SGC | **GCN** | GCN arestas embaralhadas | Label spreading | GCN sem features |
|---|---|---|---|---|---|---|---|
| sklearn | 5% | 0,451 | 0,580 | **0,558** | 0,249 | 0,426 | 0,541 |
| sklearn | 40% | 0,767 | 0,735 | **0,815** | 0,337 | 0,394 | 0,794 |
| pandas | 5% | 0,702 | 0,792 | **0,808** | 0,652 | 0,640 | 0,797 |
| pandas | 40% | 0,794 | 0,809 | **0,880** | 0,668 | 0,634 | 0,885 |
| networkx | 5% | 0,787 | 0,879 | **0,924** | 0,715 | 0,761 | 0,923 |
| networkx | 40% | 0,841 | 0,862 | **0,959** | 0,703 | 0,739 | 0,957 |
| scipy | 5% | 0,397 | 0,630 | **0,650** | 0,185 | 0,647 | 0,671 |
| scipy | 40% | 0,680 | 0,809 | **0,930** | 0,286 | 0,848 | 0,896 |
| numpy | 5% | 0,545 | 0,783 | **0,821** | 0,275 | 0,749 | 0,827 |
| numpy | 40% | 0,707 | 0,945 | **0,949** | 0,316 | 0,852 | 0,925 |

![Curvas por taxa de rótulos](../resultados/curvas_taxa_de_rotulos.svg)

**R1. O grafo ajuda de forma consistente.** GCN − MLP é positivo nas 20 configurações (5 bibliotecas × 4 taxas), com IC 95% sempre acima de zero: de +4,8 pp (sklearn, 40%) a +27,6 pp (numpy, 5%). Em 17 das 20 configurações, a GCN vence o MLP em pelo menos 95% das divisões; as três exceções são do scikit-learn (5%, 10% e 40% de rótulos), onde isso ocorre em 85%, 85% e 75%.

**R2. O ganho vem da estrutura real.** Com arestas embaralhadas, a GCN fica muito abaixo do MLP (por exemplo, scipy 5%: 0,185 contra 0,397). Propagar sobre vizinhos aleatórios mistura classes e piora a previsão, então um grafo de dependências **incorreto ou mal extraído é pior do que nenhum grafo**.

**R3. A GCN supera o SGC com mais rótulos.** Com 5% de rótulos, GCN − SGC vai de −2,2 pp (scikit-learn, intervalo que inclui zero) a +4,5 pp. Com 20% e 40%, a GCN vence por +5,1 a +12,1 pp em scikit-learn, pandas, networkx e scipy. A exceção é o numpy, onde as duas empatam a partir de 10% (diferenças de +1,4, −1,3 e +0,4 pp, com intervalos que incluem zero ou quase).

**R4. As features lexicais acrescentam pouco ao grafo.** A GCN sem features fica próxima da GCN completa em todas as bibliotecas: a diferença entre as médias é de no máximo 2,4 pp em pandas, networkx e numpy, de 1,6 a 2,9 pp a favor da GCN completa no scikit-learn e de 1,3 a 3,3 pp no scipy a partir de 10% de rótulos (com 5%, o scipy sem features é 2,1 pp melhor). Não calculamos intervalos pareados para esta comparação. Cuidado na leitura: sem features o modelo aprende uma representação livre para cada nó (cenário transdutivo, equivalente a aprender *embeddings* de nós), então ele só funciona porque os rótulos de treino chegam aos vizinhos pelo grafo. Não é um resultado que se transfira a módulos novos que ainda não estão no grafo.

**R5. O ganho não segue a homofilia de forma simples.**

![Ganho vs. homofilia](../resultados/ganho_vs_homofilia.svg)

O scikit-learn tem a menor homofilia (0,32) e o menor ganho (+4,8 a +11,6 pp), coerente com a hipótese de que um grafo menos homofílico ajuda menos. Mas pandas (0,61) tem ganho menor (+8,3 a +10,7 pp) do que scipy (0,63) e numpy (0,66), que ficam entre +24 e +27,6 pp. Com 5 bibliotecas não dá para separar os efeitos; uma explicação plausível, **não testada aqui**, é que o ganho também depende de quão fraco é o MLP (o scipy tem 15 classes e o MLP chega a 0,40 com 5% de rótulos).

**R6. Label spreading estagna.** No scikit-learn e no pandas, a acurácia do label spreading quase não melhora quando há mais rótulos. A hipótese mais provável é que módulos de utilidade (`utils`, `_lib`, `exceptions`), importados por muitos subpacotes, concentram a propagação, mas isso **não foi verificado**.

### Análise estrutural

O maior componente fortemente conexo cobre de 20% (scipy: 119 de 601) a 97% (networkx: 279 de 288) dos módulos. Isso é em parte um artefato da extração: contamos importações dentro de funções e os `__init__` que reexportam o pacote, que criam ciclos que não são dependências de projeto. Por isso o número de ciclos entre subpacotes (1 a 2 por biblioteca) não deve ser lido como uma medida de dívida arquitetural.

### Candidatos a revisão (exploratório)

Com validação cruzada de 5 dobras, listamos módulos cuja classe prevista pela GCN difere da real com confiança ≥ 0,9 ([`resultados/CANDIDATOS_DERIVA.md`](../resultados/CANDIDATOS_DERIVA.md)). A acurácia em validação cruzada vai de 0,805 (scikit-learn) a 0,967 (networkx). Os candidatos são sobretudo módulos transversais, como `pandas.util._decorators` (previsto como `pandas.core`) e `scipy._lib._bunch` (previsto como `scipy.stats`). Isso é esperado: utilidades vivem num subpacote comum por design e dependem de muitos outros. **Ninguém revisou estes casos**, então a lista mostra o que um revisor poderia olhar, não problemas comprovados.

## 4.1 Verdade-terreno independente do caminho (adendo metodológico, dez/2026)

**Problema identificado.** Na tarefa acima, o rótulo é o subpacote de 1º nível, uma função do caminho do arquivo. A *regra de diretório* (prever a classe mais comum entre os módulos rotulados da mesma pasta) atinge **100,0% de acurácia em todas as 20 configurações** (`resultados/regra_diretorio_tarefa_original.json`). Portanto a tarefa original mede o quanto a GCN reconstrói pastas **sem ver o caminho**, e não é evidência de que o grafo recupera a *arquitetura*. A literatura recente chama atenção para isso: Jabeen et al. (arXiv 2610.41628, 2026) mostram que uma regra de diretório alcança 89–100% de acurácia mediana em sistemas reais e pedem que se avalie esse piso antes de creditar o ganho a uma GNN. As conclusões das seções 4 e 5 continuam válidas para a pergunta "o grafo ajuda a reconstruir a organização de pastas?", e não para "o grafo recupera a arquitetura?".

**Rótulo alternativo.** Rótulo = comunidade Louvain do grafo de **co-mudança** do histórico git (commits sem merge, de 2 a 40 arquivos `.py` do pacote, desde 2021-06; peso 1/(n−1) por commit; arestas com peso < 0,5 removidas; semente 0). Não usa o caminho para construir o rótulo. Código: `src/gnnarq/cochange.py`; execução: `experimentos/run_cochange.py`; tabelas completas: `resultados/RESULTADOS_COCHANGE.md`. 10 divisões por célula; mesmo MLP, SGC, GCN e label spreading; a regra de diretório entra como baseline.

**Resultado (GCN − regra de diretório, pontos de acurácia; IC 95% pareado sobre as divisões):**

| Biblioteca (módulos rotulados / comunidades) | 10% de rótulos | 20% | 40% |
|---|---|---|---|
| networkx (114 / 9) | +0,7 [−2,7; +3,8] | +2,9 [−0,2; +6,2] | **+8,0 [+5,3; +10,9]** |
| scikit-learn (205 / 12) | **+7,4 [+1,0; +13,7]** | **+12,0 [+7,3; +17,6]** | **+10,4 [+6,2; +14,9]** |
| pandas (244 / 7) | +2,1 [−1,8; +5,9] | +2,2 [−1,0; +5,9] | +0,4 [−1,9; +3,0] |
| scipy (337 / 13) | **−3,4 [−5,5; −1,2]** | +0,2 [−2,1; +2,7] | **+2,9 [+1,4; +4,4]** |
| numpy (140 / 8) | +3,0 [−0,7; +6,8] | +2,1 [−1,4; +5,4] | **+3,7 [+1,1; +6,5]** |

**Leitura honesta.** Com rótulo independente do caminho, a regra de diretório deixa de ser trivial (29% a 74% de acurácia) e **o ganho da GCN sobre ela é modesto e heterogêneo**: significativo e relevante em scikit-learn (+7 a +12 pp), significativo em 4 de 5 bibliotecas com 40% de rótulos (+0,4 a +10,4 pp, com pandas sem diferença), inconclusivo para a maioria das células com 10–20%, e **negativo em scipy com 10%**. Isto contradiz a leitura otimista da seção 4 e é coerente com o achado de Jabeen et al. de que o grafo ajuda quando há conectividade e homofilia suficientes. Em scipy, o SGC fica 5,7, 2,1 e 0,9 pp abaixo da regra de diretório (10%, 20%, 40% de rótulos) e supera o MLP em 11,7, 10,2 e 6,9 pp: a estrutura carrega muito sinal, mas boa parte dele a regra de pastas já captura.

**Limites deste adendo.** (i) Só 114 a 337 módulos por biblioteca recebem rótulo de co-mudança (módulos pouco modificados ficam sem rótulo): o conjunto rotulado é viesado para código ativo. (ii) Os arquivos do histórico são mapeados pelo caminho atual instalado; renomeações antigas se perdem e as versões instaladas diferem do HEAD clonado. (iii) Louvain é determinístico por semente, mas o número de comunidades depende do corte de peso (0,5), escolhido a priori e não ajustado. (iv) Comunidades de co-mudança medem evolução conjunta, que é um proxy de acoplamento e não "a arquitetura verdadeira". (v) O baseline LLM continua não executado.

### 4.2 Diagnóstico do gargalo e modelos que usam a pasta

**Gargalo diagnosticado.** A GCN original ignorava a melhor informação disponível em produção, a pasta do módulo, e por isso perdia da regra de diretório em casos como scipy a 10% de rótulos (−3,4 p.p.). Dois modelos novos a incorporam: (a) *GCN + pastas como features* (one-hot das pastas concatenado ao TF-IDF) e (b) *GCN × prior de diretório* (média geométrica das probabilidades, com o peso escolhido **na validação**, nunca no teste). Rodados nas mesmas 10 divisões por célula (`experimentos/run_cochange.py`), veja `resultados/RESULTADOS_COCHANGE.md`:

- Diferença do *GCN + pastas* para a regra de diretório (acurácia): networkx +1,1/+4,0/+6,7 p.p.; sklearn +5,7/+12,3/+11,0; pandas +5,3/+4,9/+0,7; scipy −1,3 (n.s.)/+2,8/+4,9; numpy +1,2/+4,6/+3,3 (10/20/40% de rótulos).
- Na maioria das 15 células o intervalo de 95% exclui zero a favor do modelo; o caso negativo de scipy a 10% deixou de ser significativo. Em pandas a 40% e em várias células a 10% não há diferença estatística.
- **Limite.** As acurácias absolutas (30–79%) mostram que os rótulos de co-mudança são ruidosos: o teto é baixo para qualquer método, e o ganho de poucos pontos sobre uma regra trivial é o resultado honesto, não um salto.

## 5. Ameaças à validade

- **Rótulo = estrutura de diretórios.** Na tarefa principal, a regra de diretório acerta 100% (seção 4.1): medimos a capacidade de reproduzir a organização de pastas sem ver o caminho, não uma arquitetura documentada por especialistas. A seção 4.1 repete o estudo com rótulo de co-mudança. Subpacotes podem ser uma divisão histórica e não coincidir com o desenho lógico.
- **Poucas bibliotecas.** As 5 bibliotecas não são uma amostra aleatória; os intervalos de confiança refletem a variação entre divisões de treino e teste dentro de cada biblioteca, não a variação entre sistemas.
- **Cenário transdutivo.** Os resultados valem para propagar rótulos em um grafo já conhecido, não para classificar um módulo novo.
- **Python é dinâmico.** A resolução estática de imports perde importações dinâmicas (`importlib`) e conta importações condicionais ou dentro de funções.
- **Hiperparâmetros fixos.** Evitam o ajuste favorecendo um método, mas podem subestimar métodos que se beneficiariam de ajuste (por exemplo, o SGC).
- **Versões.** O extrator lê o código instalado; os números dependem das versões listadas.
- **LLM.** O baseline com LLM (`llm_baseline.py`) está implementado e testado com cliente simulado, mas **não foi executado** (sem chave de API); este relatório não traz números dele.

## 6. Trabalhos futuros

GraphSAGE (Hamilton et al., 2017) e GAT para o cenário indutivo (módulos novos); arestas tipadas e direcionadas; features de código por *embeddings* de modelos de código; comparação com o baseline LLM; sistemas com arquitetura documentada por especialistas como verdade de referência; relação formal entre ganho e homofilia com mais sistemas.

## Reprodutibilidade

`pip install -e ".[dev]" && python experimentos/run_all.py` (cerca de 15 minutos em 2 núcleos, sem GPU). Os resultados dependem das versões das bibliotecas analisadas, registradas na tabela de grafos de `resultados/RESULTADOS.md` (o `resultados.json` completo é gerado por `run_all.py` e não é versionado).

## Referências

- Kipf, T. N. & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR.
- Wu, F. et al. (2019). *Simplifying Graph Convolutional Networks.* ICML.
- Zhou, D. et al. (2004). *Learning with Local and Global Consistency.* NIPS.
- Hamilton, W., Ying, R. & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* NIPS.
- McPherson, M., Smith-Lovin, L. & Cook, J. M. (2001). *Birds of a Feather: Homophily in Social Networks.* Annual Review of Sociology.
- Newman, M. E. J. (2006). *Modularity and community structure in networks.* PNAS.
- Allamanis, M. et al. (2018). *A Survey of Machine Learning for Big Code and Naturalness.* ACM Computing Surveys.
- Jabeen, G. et al. (2026). *When Does the Dependency Graph Help Code-to-Architecture Mapping?* arXiv:2610.19769.
