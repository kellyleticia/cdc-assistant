"""Fusão de rankings com Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Funde listas ranqueadas pelo RRF e devolve a lista final ordenada.

    `rankings` são listas de identificadores em ordem de relevância (1-indexado
    implicitamente). O escore de um item é a soma de 1 / (k + posição) sobre as
    listas em que ele aparece.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for posicao, numero in enumerate(ranking, start=1):
            scores[numero] = scores.get(numero, 0.0) + 1.0 / (k + posicao)

    ordenados = sorted(scores, key=lambda n: scores[n], reverse=True)
    return ordenados
