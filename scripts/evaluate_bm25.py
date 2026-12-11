"""Evaluates the BM25 baseline (recall@5 and MRR@5) and writes results/bm25.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cdc_assistant.evaluation import load_evaluation
from cdc_assistant.ingestion import load_articles
from cdc_assistant.metrics import mean, mrr_at_k, recall_at_k
from cdc_assistant.search import BM25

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

    bm25 = BM25()
    bm25.fit([(a.number, a.text) for a in articles if not a.vetoed])

    questions: list[dict] = []
    by_type: dict[str, list[tuple[list[str], list[str]]]] = {}
    for p in evaluation:
        if not p.articles:
            continue
        retrieved = bm25.search(p.question, k=K)
        recall = recall_at_k(p.articles, retrieved, K)
        mrr = mrr_at_k(p.articles, retrieved, K)
        questions.append(
            {
                "question": p.question,
                "type": p.type,
                "expected": p.articles,
                "retrieved": retrieved,
                f"recall_at_{K}": recall,
                f"mrr_at_{K}": mrr,
            }
        )
        by_type.setdefault(p.type, []).append((p.articles, retrieved))

    with_answers = [pair for listing in by_type.values() for pair in listing]

    summary = {
        "config": {"k1": 1.5, "b": 0.75, "k": K},
        "total": mean(with_answers, K),
        "simple": mean(by_type.get("simple", []), K),
        "multi": mean(by_type.get("multi", []), K),
    }
    result = {"summary": summary, "questions": questions}

    output = args.output_dir / "bm25.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"recall@{K} / MRR@{K}")
    for key in ["total", "simple", "multi"]:
        r = summary[key]
        print(f"{key:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\nresults saved to {output}")


if __name__ == "__main__":
    main()
