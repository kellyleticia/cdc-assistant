"""Evaluates stage 4e: reranking of the 4c top 20 with BAAI/bge-reranker-v2-m3.

Also measures recall@5, MRR@5, recall@20, and mean time per question for 4c and 4e.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from FlagEmbedding import FlagReranker

from cdc_assistant.embeddings import EmbeddingsSearcher
from cdc_assistant.evaluation import load_evaluation
from cdc_assistant.fusion import rrf
from cdc_assistant.ingestion import load_articles
from cdc_assistant.metrics import mean, mrr_at_k, recall_at_k
from cdc_assistant.search import BM25
from cdc_assistant.stemming import tokenize_with_stemming

K = 5
MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 512
RRF_K = 60
TOP = 20
ROOT = Path(__file__).parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory to write the JSON result (default: results/).",
    )
    args = parser.parse_args()

    articles = load_articles(ROOT / "data" / "cdc.html")
    evaluation = load_evaluation(ROOT / "data" / "evaluation.jsonl")

    documents = [(a.number, a.text) for a in articles if not a.vetoed]
    text_by_number = dict(documents)

    bm25 = BM25(tokenizer=tokenize_with_stemming)
    bm25.fit(documents)

    embeddings = EmbeddingsSearcher(model=MODEL)
    embeddings.fit(documents)

    reranker = FlagReranker(RERANKER_MODEL, use_fp16=False)

    def search_4c(query: str) -> list[str]:
        return rrf(
            [bm25.search(query, k=TOP), embeddings.search(query, k=TOP)],
            k=RRF_K,
        )

    def search_4e(query: str) -> list[str]:
        candidates = search_4c(query)[:TOP]
        pairs = [[query, text_by_number[c]] for c in candidates]
        scores = reranker.compute_score(pairs)
        ranking = [c for c, _ in sorted(zip(candidates, scores), key=lambda x: -x[1])]
        return ranking[:K]

    # warm-up (outside the measurement)
    first = next(p for p in evaluation if p.articles)
    search_4c(first.question)
    search_4e(first.question)

    questions: list[dict] = []
    times_4c: list[float] = []
    times_4e: list[float] = []
    pairs_4c: list[tuple[list[str], list[str]]] = []
    pairs_4e: list[tuple[list[str], list[str]]] = []
    total_pairs = 0
    truncated_pairs = 0

    for p in evaluation:
        if not p.articles:
            continue

        t0 = time.perf_counter()
        ranking_4c = search_4c(p.question)
        times_4c.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        retrieved_4e = search_4e(p.question)
        times_4e.append(time.perf_counter() - t0)

        pairs_4c.append((p.articles, ranking_4c))
        pairs_4e.append((p.articles, retrieved_4e))

        candidates = ranking_4c[:TOP]
        for c in candidates:
            total_pairs += 1
            n_tokens = len(
                reranker.tokenizer(
                    p.question, text_by_number[c], truncation=False
                )["input_ids"]
            )
            if n_tokens > RERANKER_MAX_LENGTH:
                truncated_pairs += 1

        questions.append(
            {
                "question": p.question,
                "type": p.type,
                "expected": p.articles,
                "retrieved_4c": ranking_4c[:K],
                "retrieved_4e": retrieved_4e,
                "recall_at_5": recall_at_k(p.articles, retrieved_4e, K),
                "mrr_at_5": mrr_at_k(p.articles, retrieved_4e, K),
            }
        )

    def _summary(pairs, times, k=K):
        r = mean(pairs, k)
        r["mean_time_ms"] = sum(times) / len(times) * 1000
        return r

    summary_4c = _summary(pairs_4c, times_4c)
    summary_4e = _summary(pairs_4e, times_4e)

    # recall@20 of the 4c (for reference)
    r20 = [
        recall_at_k(expected, ranking, k=20)
        for expected, ranking in pairs_4c
    ]
    summary_4c["recall_at_20"] = sum(r20) / len(r20)

    summary_4e["truncated_pairs"] = truncated_pairs
    summary_4e["total_pairs"] = total_pairs

    result = {
        "summary": {
            "config": {
                "base_4c": {
                    "bm25": {"k1": 1.5, "b": 0.75, "stemming": "pystemmer/portuguese"},
                    "embeddings": {"model": MODEL, "prefixes": ["query: ", "passage: "]},
                    "rrf": {"k": RRF_K, "top_per_ranking": TOP},
                },
                "reranker": {
                    "model": RERANKER_MODEL,
                    "max_length": RERANKER_MAX_LENGTH,
                    "candidates": TOP,
                },
                "k": K,
            },
            "before_4c": summary_4c,
            "after_4e": summary_4e,
        },
        "questions": questions,
    }

    output = args.output_dir / "reranker.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for label, r in [("4c (before)", summary_4c), ("4e (after)", summary_4e)]:
        print(
            f"{label}: recall@5 = {r['recall_at_5']:.3f}  MRR@5 = {r['mrr_at_5']:.3f}  "
            f"mean time = {r['mean_time_ms']:.1f} ms"
        )
    print(f"\npairs truncated in the reranker: {truncated_pairs}/{total_pairs}")
    print(f"results saved to {output}")


if __name__ == "__main__":
    main()
