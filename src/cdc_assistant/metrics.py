"""Search evaluation metrics: recall@k and MRR@k."""

from __future__ import annotations


def recall_at_k(expected: list[str], retrieved: list[str], k: int = 5) -> float:
    """Fraction of the expected articles that appeared among the first k."""
    target = set(expected)
    if not target:
        return 0.0
    hits = len(target & set(retrieved[:k]))
    return hits / len(target)


def mrr_at_k(expected: list[str], retrieved: list[str], k: int = 5) -> float:
    """1 / position of the first hit (1-indexed); 0 if none among the first k."""
    target = set(expected)
    for i, number in enumerate(retrieved[:k]):
        if number in target:
            return 1.0 / (i + 1)
    return 0.0


def mean(pairs: list[tuple[list[str], list[str]]], k: int = 5) -> dict:
    """Mean of recall@k and MRR@k over a list of (expected, retrieved)."""
    if not pairs:
        return {"n": 0, f"recall_at_{k}": 0.0, f"mrr_at_{k}": 0.0}
    recalls = [recall_at_k(e, r, k) for e, r in pairs]
    mrrs = [mrr_at_k(e, r, k) for e, r in pairs]
    return {
        "n": len(pairs),
        f"recall_at_{k}": sum(recalls) / len(recalls),
        f"mrr_at_{k}": sum(mrrs) / len(mrrs),
    }
