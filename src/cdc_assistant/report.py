"""Evaluation of a searcher over the evaluation set and report assembly."""

from __future__ import annotations

from typing import Callable

from cdc_assistant.evaluation import Question
from cdc_assistant.metrics import mean, mrr_at_k, recall_at_k


def evaluate(
    search: Callable[[str, int], list[str]],
    evaluation: list[Question],
    k: int = 5,
) -> dict:
    """Runs the searcher over the questions and returns the results dictionary."""
    questions: list[dict] = []
    by_type: dict[str, list[tuple[list[str], list[str]]]] = {}
    for p in evaluation:
        if not p.articles:
            continue
        retrieved = search(p.question, k)
        recall = recall_at_k(p.articles, retrieved, k)
        mrr = mrr_at_k(p.articles, retrieved, k)
        questions.append(
            {
                "question": p.question,
                "type": p.type,
                "expected": p.articles,
                "retrieved": retrieved,
                f"recall_at_{k}": recall,
                f"mrr_at_{k}": mrr,
            }
        )
        by_type.setdefault(p.type, []).append((p.articles, retrieved))

    with_answers = [pair for listing in by_type.values() for pair in listing]

    summary = {
        "total": mean(with_answers, k),
        "simple": mean(by_type.get("simple", []), k),
        "multi": mean(by_type.get("multi", []), k),
    }
    return {"summary": summary, "questions": questions}
