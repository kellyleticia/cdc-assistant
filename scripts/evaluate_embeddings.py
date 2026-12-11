"""Evaluates embedding search (4b) and writes results/embeddings.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cdc_assistant.embeddings import EmbeddingsSearcher
from cdc_assistant.evaluation import load_evaluation
from cdc_assistant.ingestion import load_articles
from cdc_assistant.report import evaluate

K = 5
MODEL = "intfloat/multilingual-e5-small"
TOKEN_LIMIT = 512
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

    searcher = EmbeddingsSearcher(model=MODEL)
    searcher.fit(documents)
    over = searcher.articles_over_token_limit(documents, TOKEN_LIMIT)

    def search(query: str, k: int) -> list[str]:
        return searcher.search(query, k)

    result = evaluate(search, evaluation, K)
    result["summary"]["config"] = {
        "model": MODEL,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "normalize": True,
        "k": K,
    }
    result["above_512_tokens"] = {"n": len(over), "articles": over}

    output = args.output_dir / "embeddings.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = result["summary"]
    print(f"recall@{K} / MRR@{K}")
    for key in ["total", "simple", "multi"]:
        r = summary[key]
        print(f"{key:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\narticles with more than {TOKEN_LIMIT} tokens: {len(over)}")
    print(f"results saved to {output}")


if __name__ == "__main__":
    main()
