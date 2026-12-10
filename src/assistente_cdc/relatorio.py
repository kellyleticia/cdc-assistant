"""Avaliação de um buscador sobre o conjunto de avaliação e montagem do relatório."""

from __future__ import annotations

from typing import Callable

from assistente_cdc.avaliacao import Pergunta
from assistente_cdc.metricas import media, mrr_at_k, recall_at_k


def avaliar(
    buscar: Callable[[str, int], list[str]],
    avaliacao: list[Pergunta],
    k: int = 5,
) -> dict:
    """Roda o buscador nas perguntas e devolve o dicionário de resultados."""
    perguntas: list[dict] = []
    por_tipo: dict[str, list[tuple[list[str], list[str]]]] = {}
    for p in avaliacao:
        if not p.artigos:
            continue
        recuperados = buscar(p.pergunta, k)
        recall = recall_at_k(p.artigos, recuperados, k)
        mrr = mrr_at_k(p.artigos, recuperados, k)
        perguntas.append(
            {
                "pergunta": p.pergunta,
                "tipo": p.tipo,
                "esperados": p.artigos,
                "recuperados": recuperados,
                f"recall_at_{k}": recall,
                f"mrr_at_{k}": mrr,
            }
        )
        por_tipo.setdefault(p.tipo, []).append((p.artigos, recuperados))

    com_resposta = [par for lista in por_tipo.values() for par in lista]

    resumo = {
        "total": media(com_resposta, k),
        "simples": media(por_tipo.get("simples", []), k),
        "multi": media(por_tipo.get("multi", []), k),
    }
    return {"resumo": resumo, "perguntas": perguntas}
