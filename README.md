# Assistente do CDC

RAG com avaliação sobre o Código de Defesa do Consumidor (Lei 8.078/1990).

## Etapas

1. Ingestão: ler `data/cdc.html`, limpar e dividir por artigo, com testes.
2. Conjunto de avaliação: 30 perguntas (`data/avaliacao.jsonl`).
3. Baseline BM25 (`k1=1.5`, `b=0.75`, tokenização `\w+` minúsculo sem stemming).

## Métricas

| Etapa | Configuração                                        | recall@5 | MRR@5 |
|-------|-----------------------------------------------------|----------|-------|
| 3     | BM25 (total, 25)                                    | 0.420    | 0.343 |
| 3     | BM25 (simples, 20)                                  | 0.450    | 0.350 |
| 3     | BM25 (multi, 5)                                     | 0.300    | 0.317 |
| 4a    | BM25 + stemming pt (total, 25)                      | 0.460    | 0.427 |
| 4b    | Embeddings e5-small (total, 25)                     | 0.600    | 0.530 |
| 4c    | Híbrida BM25-stem + embeddings, RRF k=60 (total, 25) | 0.620    | 0.601 |
| 4d    | Híbrida com longos em pedaços, RRF k=60 (total, 25)   | 0.600    | 0.578 |
| 4e    | Reranker bge-reranker-v2-m3 sobre a 4c (total, 25)    | 0.880    | 0.723 |

No 4b, 5 artigos passam de 512 tokens (limite do `multilingual-e5-small`): 6, 18, 39, 51 e 104-A.
No 4e, o reranker reordena os 20 primeiros da 4c (50/500 pares truncados) e entra pela
regra de ganho ≥ 0,08 de recall@5 (ganho de 0,26), ao custo de ~2,8 s por pergunta
(vs ~10 ms da 4c).

## Avaliação final

Conjunto `data/avaliacao_final.jsonl` (15 perguntas: 10 simples, 3 multi, 2 fora; 13 com artigo esperado).

| Etapa      | recall@5 | MRR@5 |
|------------|----------|-------|
| 3 BM25     | 0.423    | 0.301 |
| 4e Reranker| 0.731    | 0.769 |
