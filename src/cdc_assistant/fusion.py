"""Ranking fusion with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Fuses ranked lists via RRF and returns the final ordered list.

    `rankings` are lists of identifiers in order of relevance (implicitly
    1-indexed). An item's score is the sum of 1 / (k + position) over the
    lists in which it appears.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, number in enumerate(ranking, start=1):
            scores[number] = scores.get(number, 0.0) + 1.0 / (k + position)

    sorted_items = sorted(scores, key=lambda n: scores[n], reverse=True)
    return sorted_items
