"""Evaluates BM25 with Portuguese stemming (4a) and writes results/bm25_stemming.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cdc_assistant.evaluation import load_evaluation
from cdc_assistant.ingestion import load_articles
from cdc_assistant.report import evaluate
from cdc_assistant.search import BM25
from cdc_assistant.stemming import tokenize_with_stemming

K = 5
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

    bm25 = BM25(tokenizer=tokenize_with_stemming)
    bm25.fit([(a.number, a.text) for a in articles if not a.vetoed])

    def search(query: str, k: int) -> list[str]:
        return bm25.search(query, k)

    result = evaluate(search, evaluation, K)
    result["summary"]["config"] = {
        "k1": 1.5,
        "b": 0.75,
        "k": K,
        "stemming": "pystemmer/portuguese",
    }

    output = args.output_dir / "bm25_stemming.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = result["summary"]
    print(f"recall@{K} / MRR@{K}")
    for key in ["total", "simple", "multi"]:
        r = summary[key]
        print(f"{key:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\nresults saved to {output}")


if __name__ == "__main__":
    main()
