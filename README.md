# CDC Assistant

RAG with evaluation over the Consumer Defense Code (Law 8.078/1990).

## Stages

1. Ingestion: read `data/cdc.html`, clean it, and split by article, with tests.
2. Evaluation set: 30 questions (`data/evaluation.jsonl`).
3. BM25 baseline (`k1=1.5`, `b=0.75`, `\w+` lowercase tokenization without stemming).

## Metrics

| Stage | Configuration                                       | recall@5 | MRR@5 |
|-------|-----------------------------------------------------|----------|-------|
| 3     | BM25 (total, 25)                                    | 0.420    | 0.343 |
| 3     | BM25 (simple, 20)                                   | 0.450    | 0.350 |
| 3     | BM25 (multi, 5)                                     | 0.300    | 0.317 |
| 4a    | BM25 + pt stemming (total, 25)                      | 0.460    | 0.427 |
| 4b    | Embeddings e5-small (total, 25)                     | 0.600    | 0.530 |
| 4c    | Hybrid BM25-stem + embeddings, RRF k=60 (total, 25) | 0.620    | 0.601 |
| 4d    | Hybrid with long articles in chunks, RRF k=60 (total, 25) | 0.600    | 0.578 |
| 4e    | Reranker bge-reranker-v2-m3 over the 4c (total, 25) | 0.880    | 0.723 |

In 4b, 5 articles exceed 512 tokens (the `multilingual-e5-small` limit): 6, 18, 39, 51, and 104-A.
In 4e, the reranker reorders the top 20 of the 4c (50/500 truncated pairs) and enters via the
recall@5 gain ≥ 0.08 rule (gain of 0.26), at a cost of ~2.8 s per question (vs ~10 ms for the 4c).

## Final evaluation

Set `data/final_evaluation.jsonl` (15 questions: 10 simple, 3 multi, 2 out of scope; 13 with an expected article).

| Stage       | recall@5 | MRR@5 |
|-------------|----------|-------|
| 3 BM25      | 0.423    | 0.301 |
| 4e Reranker | 0.731    | 0.769 |
