# cdc-assistant

**Retrieval over the Brazilian Consumer Defense Code (Lei 8.078/1990), built and measured one step at a time.**

[![CI](https://github.com/kellyleticia/cdc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/kellyleticia/cdc-assistant/actions/workflows/ci.yml)

People ask "the store only sells me the phone if I buy the insurance too". The law says *venda casada*. This project is about closing that gap: every change to the retrieval pipeline is evaluated against labeled questions, and the changes that did not help stay in the results table.

| | recall@5 | MRR@5 |
|---|---:|---:|
| BM25 baseline, held-out questions | 0.423 | 0.301 |
| **Hybrid + reranker, held-out questions** | **0.731** | **0.769** |

The held-out set was run exactly once, after the configuration was chosen. The reranker costs about 2.8 s per query versus about 10 ms for the hybrid without it; see [what I learned](#what-i-learned).

The corpus and the questions are in **Portuguese on purpose**. Code, tests, docs and commits are in English.

## Contents

- [Results](#results)
- [Failure analysis](#failure-analysis)
- [What I learned](#what-i-learned)
- [Limitations](#limitations)
- [Method](#method)
- [Run it](#run-it)
- [Continuous evaluation](#continuous-evaluation)
- [Roadmap](#roadmap)

## Results

### Development set

25 answerable questions in `data/evaluation.jsonl` (20 single-article, 5 multi-article). Another 5 questions have no answer in the CDC and are kept for a future refusal test. Metrics are recall@5 and MRR@5.

| Step | Configuration | recall@5 | MRR@5 |
|------|---------------|---------:|------:|
| 3  | BM25 baseline (k1=1.5, b=0.75, no stemming) | 0.420 | 0.343 |
| 4a | BM25 + Portuguese stemming | 0.460 | 0.427 |
| 4b | Embeddings (multilingual-e5-small) | 0.600 | 0.530 |
| 4c | Hybrid 4a + 4b, Reciprocal Rank Fusion (k=60, top 20 each) | 0.620 | 0.601 |
| 4d | 4c with long articles split into chunks | 0.600 | 0.578 |
| 4e | 4c + bge-reranker-v2-m3 on the top 20 | **0.880** | **0.723** |

The reranker was accepted under a rule written **before** running it: it had to gain at least +0.08 recall@5 over 4c (two questions). It gained +0.26: 8 questions improved and none got worse. The cost is latency, about 2.8 s per query versus about 10 ms.

### Held-out set

`data/final_evaluation.jsonl` has 15 questions, 13 of them answerable (10 single-article, 3 multi-article) and 2 with no answer in the CDC. It was run once on the baseline and on 4e, with no change to code or parameters in between.

| Configuration | recall@5 | MRR@5 |
|---------------|---------:|------:|
| 3  BM25 baseline | 0.423 | 0.301 |
| 4e Hybrid + reranker | **0.731** | **0.769** |

The 0.88 above was measured on the same questions used to choose the configuration, so it is optimistic. **0.73 is the number to trust.** With 13 questions, one question is worth about 7.7 points, so small differences are noise.

## Failure analysis

Questions that every configuration from BM25 to 4d missed, and what the reranker did with them. The "rank in 4c" column is the position of the expected article in the hybrid's ranking.

| Question (Portuguese) | Plain meaning | Article | Rank in 4c | With reranker |
|---|---|:-:|:-:|:-:|
| A loja só me vende o celular se eu levar o seguro junto. Ela pode fazer isso? | Tied sale | 39 | 19 | in top 5 |
| Uma dívida de sete anos atrás ainda pode sujar meu nome? | Old debt in credit registries | 43 | 7 | in top 5 |
| Meu fogão está na assistência há mais de um mês e nada. Posso pedir o dinheiro de volta? | Refund after repair delay | 18 | 14 | in top 5 |
| Me machuquei com um liquidificador com defeito faz três anos. Ainda dá pra pedir indenização? | Injury from a defective product | 27 | 18 | in top 5 |
| O influenciador fez propaganda como se fosse opinião dele e não avisou. Isso pode? | Disguised advertising | 36 | 19 | in top 5 |

Still failing after the reranker on the development set: arts. 2 and 3 (who counts as a consumer, and whether banks are covered) and art. 30, plus one of the two articles in the "used part in the repair" question. Their expected articles do not even reach the top 20, so no reranker can fix them.

On the held-out set, 4e still misses arts. 23, 28 and 54-F, and finds art. 64 but not art. 10 in the dangerous-toy question. These are questions where the law is abstract and the question is concrete.

## What I learned

- **Vocabulary mismatch is the main failure.** BM25 returned nothing useful for 13 of 25 development questions (recall 0). Stemming helped a little; embeddings helped much more.
- **A reranker can only reorder its candidates.** The hybrid's recall@20 is 0.88, exactly what the reranker reached at 5. Everything inside the top 20 moved up, and nothing outside it was recovered.
- **Latency is the price.** About 2.8 s per query versus about 10 ms. Whether +0.26 recall@5 is worth that depends on the product, and I decided the acceptance rule in advance so I would not pick by feel.
- **What did not work.** Step 4d (splitting long articles into chunks) lowered recall from 0.620 to 0.600 because it broke art. 39, a long article the hybrid had been retrieving correctly. It stays in the table.
- **A measurement bug.** My first token count said no article exceeded the 512-token limit of e5. The count had been made with truncation on, which makes it always pass. Recounted without truncation, five articles exceed the limit: 51 (727 tokens), 104-A (586), 18 (549), 6 (533) and 39 (524). That bug is why step 4d exists.
- **Small samples need humility.** With 25 questions, each one is worth 4 points. I kept a separate held-out set and reported its lower number.

## Limitations

- **Small evaluation sets** (25 and 13 answerable questions). Differences of one or two questions are noise.
- **One law, one language.** Results may not transfer to other codes or domains.
- **Gold labels are my own reading of the law**, not a legal opinion. Some questions could reasonably be answered by another article.
- **The development set was used to pick the configuration**, so its numbers are optimistic. The held-out set is the honest estimate, and it was used once.
- **Retrieval only.** There is no answer generation yet, so faithfulness and refusal behavior are not measured.

## Method

- **Ingestion.** The compiled text from [Planalto](https://planalto.gov.br/ccivil_03/leis/l8078compilado.htm) is parsed into 130 articles (1 to 119, plus 42-A, 54-A to 54-G and 104-A to 104-C), each with title, chapter, section, amendment notes and a `vetoed` flag. Text quoted from other laws inside arts. 110 to 117 is not treated as new articles. 12 articles are fully vetoed.
- **Index.** Article text only, vetoed articles excluded.
- **Metrics.** recall@5 is the fraction of expected articles found in the top 5. MRR@5 uses the first correct hit. Questions with no answer in the CDC are excluded from both.
- **Hybrid.** BM25 with Portuguese stemming and e5 embeddings (`query: ` and `passage: ` prefixes), fused with Reciprocal Rank Fusion.
- **Reranker.** `BAAI/bge-reranker-v2-m3` reorders the hybrid's top 20 (`max_length=512`). 50 of 500 query-passage pairs were truncated.
- **Per-question results** for every configuration are saved as JSON in `results/`, and `scripts/recall_table.py` builds the per-question recall table from them.

### Project layout

```
data/        CDC text and the two evaluation sets
src/cdc_assistant/
             ingestion, search (BM25), stemming, embeddings, fusion (RRF),
             chunks, metrics, evaluation, report
scripts/     one evaluate_*.py per step, plus compare_results.py and recall_table.py
results/     per-question outputs of each configuration
tests/       unit tests, including a guard that keeps CI away from the held-out set
```

## Run it

```bash
uv sync
uv run pytest
uv run python scripts/recall_table.py
```

| Step | Script |
|------|--------|
| 3  | `scripts/evaluate_bm25.py` |
| 4a | `scripts/evaluate_stemming.py` |
| 4b | `scripts/evaluate_embeddings.py` |
| 4c | `scripts/evaluate_hybrid.py` |
| 4d | `scripts/evaluate_hybrid_chunks.py` |
| 4e | `scripts/evaluate_reranker.py` |

Run them with `uv run python scripts/<name>.py`. Every script accepts `--output-dir` (default `results/`). The first embedding run downloads the model; the reranker is about 2 GB.

## Continuous evaluation

Every push and pull request runs two jobs on GitHub Actions:

- `tests`: `uv sync` then `pytest` (no model downloads, so it stays fast).
- `retrieval-eval`: recomputes the BM25 baseline, 4a, 4b and 4c on `data/evaluation.jsonl` into a temporary directory, then compares recall@5 and MRR@5 with the committed numbers in `results/`. The per-configuration table is written to the run summary.

The build fails when recall@5 or MRR@5 drops for the deterministic configurations (BM25 and stemming, tolerance 0), or by more than 0.04 (one answerable question) for embeddings and hybrid, which can float slightly across machines. That also means a loss of a single question in those two configurations is not caught. The committed `results/` files are never overwritten, and `data/final_evaluation.jsonl` is never used in CI (a test enforces it).

The reranker (4e) downloads a ~2 GB model and takes minutes, so it does not run on push or pull requests. It is a manual workflow ("Reranker evaluation" under Actions).

### Example of a failing build

To check that the CI catches regressions, I opened a deliberately worse change as a pull request: removing stemming from the tokenization. It was **intentionally not merged**, and its branch is kept so the links keep working.

The CI caught it twice:

- `retrieval-eval`: recall@5 for 4a (stemming) dropped from 0.460 to 0.420, and the hybrid (4c), which uses stemming internally, dropped from 0.620 to 0.520.
- `tests`: the unit test for stemming failed.

Pull request: https://github.com/kellyleticia/cdc-assistant/pull/1
Failed run: https://github.com/kellyleticia/cdc-assistant/actions/runs/48689622983

## Roadmap

- **Answer generation with citations**, using only the 5 retrieved articles.
- **Refusal test** on questions the CDC does not cover (7 are already labeled in the two sets), reported together with the false-refusal rate so that "always refuse" cannot look perfect.
- **More out-of-scope questions** that look like consumer problems but are not covered by the CDC, such as lost luggage or rental contracts.
- **A third, untouched evaluation set** for the final configuration.

These need an LLM, so they are not done yet.
