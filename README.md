# cdc-assistant: retrieval over the Brazilian Consumer Defense Code

A retrieval pipeline over the Brazilian Consumer Defense Code (Lei 8.078/1990),
built and measured step by step. Every change is evaluated, and the ones that did
not help stay in the table.

The corpus and the questions are in **Portuguese on purpose**. The questions are
written the way people actually ask ("a store only sells me the phone if I buy the
insurance too"), while the law uses formal vocabulary ("venda casada"). Closing that
gap is the whole problem.

## Results

Development set: 25 answerable questions (`data/evaluation.jsonl`).
Metrics are recall@5 and MRR@5.

| Step | Configuration | recall@5 | MRR@5 |
|------|---------------|---------:|------:|
| 3  | BM25 baseline (k1=1.5, b=0.75, no stemming) | 0.420 | 0.343 |
| 4a | BM25 + Portuguese stemming | 0.460 | 0.427 |
| 4b | Embeddings (multilingual-e5-small) | 0.600 | 0.530 |
| 4c | Hybrid 4a + 4b, RRF (k=60, top 20 each) | 0.620 | 0.601 |
| 4d | 4c with long articles split into chunks | 0.600 | 0.578 |
| 4e | 4c + bge-reranker-v2-m3 on the top 20 | **0.880** | **0.723** |

### Held-out evaluation

`data/final_evaluation.jsonl` has 15 questions, 13 of them answerable. It was run
once on the baseline and on 4e, with no changes to code or parameters in between.

| Configuration | recall@5 | MRR@5 |
|---------------|---------:|------:|
| BM25 baseline | 0.423 | 0.301 |
| 4e reranker   | **0.731** | **0.769** |

The 0.88 above was measured on the same questions used to pick the configuration, so
it is optimistic. **0.73 is the number to trust.** With 13 questions, one question is
worth about 7.7 points, so small differences are noise.

## What I learned

- **Vocabulary mismatch is the main failure.** BM25 missed 13 of 25 questions
  completely. Stemming helped a little; embeddings helped much more.
- **The reranker only helps if the right article is a candidate.** The hybrid's
  recall@20 is 0.88, exactly what the reranker reached at 5. Everything inside the top
  20 moved up; nothing outside it was recovered.
- **Latency trade-off.** The reranker costs about 2.8 s per query versus about 10 ms
  for the hybrid. I set the acceptance rule (at least +0.08 recall@5) before running
  it; the gain was +0.26.
- **What did not work.** Step 4d (splitting long articles) lowered recall because it
  broke art. 39, a long article the hybrid was already retrieving.
- **A measurement bug.** My first token count said no article exceeded the 512-token
  limit of e5, because the count was made with truncation on. Recounted without it,
  five articles exceed the limit: 51 (727 tokens), 104-A (586), 18 (549), 6 (533)
  and 39 (524).
- **Remaining failures** on the held-out set (arts. 23, 28, 54-F and 10/64) are
  questions where the law is abstract and the question is concrete.

## Method

- **Ingestion:** the compiled text from Planalto is parsed into 130 articles with
  title, chapter, section, amendment notes and a `vetoed` flag. Quoted articles of
  other laws inside arts. 110-117 are not treated as new articles.
- **Evaluation:** each question has expected articles. Some have none and are
  reserved for a future refusal test. recall@5 is the fraction of expected articles in
  the top 5, and MRR@5 uses the first hit.
- **Index:** article text only, vetoed articles excluded.
- **Per-question results** are saved in `results/`.

## Run it

```bash
uv sync
uv run pytest
uv run python scripts/recall_table.py
```

The evaluation scripts are in `scripts/` (`evaluate_*.py`, one per step).
The first embedding run downloads the models (the reranker is about 2 GB).

## Continuous evaluation

[![CI](https://github.com/kellyleticia/cdc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/kellyleticia/cdc-assistant/actions/workflows/ci.yml)

Every push and pull request runs two jobs on GitHub Actions:

- `tests`: `uv sync` then `pytest` (no model downloads, so it stays fast).
- `retrieval-eval`: recomputes the BM25 baseline, 4a (stemming), 4b
  (embeddings) and 4c (hybrid) on `data/evaluation.jsonl` into a temporary
  directory, then compares recall@5 and MRR@5 against the committed numbers in
  `results/`. The per-configuration table is written to the run summary.

The build fails when recall@5 or MRR@5 drops for the deterministic
configurations (BM25 and stemming, tolerance 0), or by more than 0.04 — one
answerable question — for embeddings and hybrid, which can float slightly across
machines. The committed `results/` files are never overwritten and
`data/final_evaluation.jsonl` is never used in CI.

The reranker (4e) downloads a ~2 GB model and takes minutes, so it does not run
on push or pull requests. It is available as a manual workflow ("Reranker
evaluation" under Actions) that runs only when triggered by hand.

### Example of a failing build

To check that the CI catches regressions, I opened a deliberately worse change as a
pull request: removing stemming from the tokenization. It was **intentionally not
merged**, and its branch is kept so the links keep working.

The CI caught it twice:

- `retrieval-eval`: recall@5 for 4a (stemming) dropped from 0.460 to 0.420, and the
  hybrid (4c), which uses stemming internally, dropped from 0.620 to 0.520.
- `tests`: the unit test for stemming failed.

Pull request: https://github.com/kellyleticia/cdc-assistant/pull/1
Failed run: https://github.com/kellyleticia/cdc-assistant/actions/runs/48689622983

## Roadmap

Answer generation grounded in the retrieved articles, with citations, and a refusal
test on questions the CDC does not cover.
