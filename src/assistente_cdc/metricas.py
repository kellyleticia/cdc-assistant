"""Métricas de avaliação da busca: recall@k e MRR@k."""

from __future__ import annotations


def recall_at_k(esperados: list[str], recuperados: list[str], k: int = 5) -> float:
    """Fração dos artigos esperados que apareceu entre os k primeiros."""
    alvo = set(esperados)
    if not alvo:
        return 0.0
    acertos = len(alvo & set(recuperados[:k]))
    return acertos / len(alvo)


def mrr_at_k(esperados: list[str], recuperados: list[str], k: int = 5) -> float:
    """1 / posição do primeiro acerto (1-indexada); 0 se nenhum entre os k."""
    alvo = set(esperados)
    for i, numero in enumerate(recuperados[:k]):
        if numero in alvo:
            return 1.0 / (i + 1)
    return 0.0


def media(pares: list[tuple[list[str], list[str]]], k: int = 5) -> dict:
    """Média de recall@k e MRR@k sobre uma lista de (esperados, recuperados)."""
    if not pares:
        return {"n": 0, f"recall_at_{k}": 0.0, f"mrr_at_{k}": 0.0}
    recalls = [recall_at_k(e, r, k) for e, r in pares]
    mrrs = [mrr_at_k(e, r, k) for e, r in pares]
    return {
        "n": len(pares),
        f"recall_at_{k}": sum(recalls) / len(recalls),
        f"mrr_at_{k}": sum(mrrs) / len(mrrs),
    }
