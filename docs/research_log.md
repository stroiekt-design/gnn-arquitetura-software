# Registro de pesquisa (research log)

Registro metodológico da revisão que embasa o escopo da v2 deste estudo. Datas de busca: 22/12/2026. Ferramenta: busca web + leitura das páginas de resumo (arXiv/DOI). **Limite honesto:** li resumos e páginas de abstract, não os PDFs completos; números de citação não foram coletados (artigos de 2026 ainda têm pouca citação, então "impacto" foi avaliado por venue e autoria, não por contagem).

## 1. Critérios de seleção (aplicados a cada artigo)

| Critério | Pergunta | Peso |
|---|---|---|
| Relevância | Trata de mapeamento código→arquitetura, recuperação de arquitetura ou grafos de código + LLM? | alto |
| Recência | 2024–2026 | alto |
| Impacto/venue | Venue revisado (ICSA, ESEM, PACMSE, ESANN, APSEC) ou grupo com linha de pesquisa contínua | médio |
| Reprodutibilidade | Dados/código declarados na página? | alto |
| Aderência a problema real | Sistemas reais (Chrome, microsserviços, legado), não só toy | médio |

## 2. Termos de busca e filtros

- "GNN software architecture recovery 2025" · "code-to-architecture mapping graph neural network"
- "LLM software architecture recovery from source code evaluation 2025 agents"
- "repository-level code graph LLM retrieval" · "change impact analysis co-change graph LLM"
- Filtros: 2024–2026; cs.SE / cs.LG; descartados blogs sem método e resultados sem resumo acessível.

## 3. Referências selecionadas e síntese crítica

| # | Referência | Método | Decisão e motivo |
|---|---|---|---|
| R1 | Jabeen, Ericsson, Nordqvist, Wingkvist. *When Does the Dependency Graph Help Code-to-Architecture Mapping?* arXiv 2610.19769 (out/2026) | Classificação semissupervisionada de nós; GCN vs GAT vs MLP vs Naive Bayes; 10 sistemas Java/C/C++; F1 macro/micro; 100 execuções | **Base principal.** Mesmo enquadramento do meu estudo. Achado-chave: o ganho do grafo acompanha conectividade e homofilia, MLP é competitivo em vários sistemas. Meu resultado (ganho não segue homofilia de forma simples) é uma divergência a investigar. Código/dados: não declarado na página. |
| R2 | Jabeen, Ericsson, Duan, Wingkvist. *What Carries Architectural Signal?* arXiv 2610.41628 (nov/2026) | HGT em grafos de arquivos; representações lexical/estrutural/contextual; baseline de regra de diretório | **Selecionado e decisivo.** A regra de diretório alcança 89–100% de acurácia mediana; os autores pedem avaliar primeiro o que diretórios já fornecem antes de creditar a GNN. **Isso invalida o desenho atual do meu estudo** (rótulo = subpacote de primeiro nível). Código/dados: não declarado. |
| R3 | Pan et al. *ArchAgent: Scalable Legacy Software Architecture Recovery with LLMs* arXiv 2601.13007 (jan/2026) | Agente: análise estática + segmentação adaptativa + síntese por LLM; ablação de contexto de dependência | **Selecionado** como baseline LLM/agente. Benchmark público: github.com/panrusheng/arch-eval-benchmark. Limite: avaliação com legado proprietário e estudo de caso. |
| R4 | *Can Agents Reconstruct Microservice Architecture?* ESEM 2026 (LIPIcs 394, art. 62) | Agente mínimo (MVA) com navegação em repositório; 17 sistemas Java de microsserviços; GPT-4o vs modelo aberto | **Selecionado** como referência de protocolo de avaliação de agentes (venue revisado, sistemas reais). |
| R5 | arXiv 2603.21178 (mar/2026), avaliação empírica de LLMs/agentes gerando visões de arquitetura em 340 repositórios, 13 configurações | Prompting vs agente genérico vs agente customizado | **Selecionado** como evidência de escala; conclusão: LLM como assistente, não arquiteto autônomo. Página de avaliação referenciada (sa4s-serc.github.io). |
| R6 | Yan et al. *Combining Transformers and Program Dependence Graphs for Impact Analysis* (ATHENA, 2024) | Embeddings neurais + grafo de chamadas para análise de impacto | **Selecionado como inspiração** para a tarefa alternativa (impacto de mudança). |
| R7 | arXiv 2606.18855 (jun/2026), *Semantically-Seeded, Graph-Propagated Impact Analysis: A Vision* | Prior semântico + propagação em grafo, com agenda de verificação por LLM | **Discutido, não replicado:** é visão, o autor declara que os números são ilustrativos. |
| R8 | Ver itens do dossiê anterior: CGM (2505.16901), RANGER (2509.25257), GRACE (2509.05980), CodexGraph (2408.03910), arXiv 2601.08773 (KG determinístico por AST vs KG por LLM) | Recuperação sobre grafos de código para LLM | **Selecionado 2601.08773** (custo ~2x vs 20–45x, argumento de engenharia). Demais: contexto. |
| R9 | Stengg et al. *GPT-5 for Code-change Impact Analysis* arXiv 2512.19481 (dez/2025) | Dataset + estudo preliminar | **Descartado:** preliminar e fora do foco de arquitetura. |
| R10 | Jabeen et al., GAER (PACMSE 2026), ICSA-C 2025, ESANN 2026 | GNN para arquitetura | **Contexto:** mesma linha de R1/R2; não lidos além do resumo. |

## 4. Mercado: o que as vagas pedem

Amostra: ~15 vagas "AI Engineer" em agregadores (WeAreDevelopers, Dice, Techstars, LangChain) e snippets de vagas brasileiras (LinkedIn/Indeed/Jooble, coletados na sessão anterior). **Viés declarado:** a maioria é internacional/remota; vagas BR vieram só como trechos de busca.

Requisitos recorrentes, por frequência aproximada:
1. Avaliação de LLM/RAG: golden datasets, testes de regressão, grounding, alucinação, LLM-as-judge, RAGAS.
2. Observabilidade: logs, tracing, latência, custo/tokens (Langfuse, LangSmith, OpenTelemetry).
3. Serviço: Python + FastAPI, Docker, CI/CD, testes.
4. Orquestração e agentes: LangGraph/LangChain, tool calling, multiagente.
5. Retrieval: busca híbrida, pgvector/FAISS/Pinecone, reranking, GraphRAG.
6. Guardrails, segurança, conformidade (LGPD no Brasil), custo/latência.

## 5. Cruzamento artigos × mercado → escopo proposto (v2)

**Título de trabalho:** *Recuperação de arquitetura de código com baselines honestos: regra de diretório × GNN × agente LLM, com harness de avaliação, tracing e serviço.*

- Pergunta: quando o grafo de dependências e/ou um LLM agregam algo além da estrutura de pastas? (lacuna explícita em R2.)
- Correção metodológica obrigatória: a verdade-terreno **não pode ser o próprio diretório**. Opções: (a) co-change de histórico git como rótulo independente; (b) arquitetura documentada de sistemas com referência; (c) manter o desenho atual mas reportar como "predizer pastas" com a regra de diretório como baseline trivial.
- Braços: regra de diretório; GCN/SGC/MLP (já existem); baseline LLM com orçamento de tokens (existe em esqueleto, nunca executado); grafo AST determinístico + recuperação (R8).
- Engenharia que as vagas pedem: harness de avaliação em CI, tracing de tokens/custo/latência, API FastAPI, Dockerfile, resultados reprodutíveis.

## 6. Atualização (22/12/2026): resultado da v2 parcial

Implementado: baseline de regra de diretório (`baselines.directory_rule`), rótulo de co-mudança (`cochange.py`), `experimentos/run_cochange.py`, API FastAPI e Dockerfile. Resultado: a tarefa original é circular (regra de diretório = 100%); com rótulo de co-mudança, o ganho da GCN é modesto (ver `RELATORIO.md`, seção 4.1). **Ainda não feito:** baseline LLM/agente (R3, R4) e grafo AST determinístico para recuperação (R8), que exigem chave de API do usuário ou escopo adicional.
