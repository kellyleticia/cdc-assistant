"""Divisão de artigos longos em pedaços, repetindo o caput em cada um."""

from __future__ import annotations


def dividir_em_pedacos(texto: str) -> list[str]:
    """Divide o texto por parágrafo/inciso e repete o caput em cada pedaço.

    O primeiro parágrafo é o caput. Cada parágrafo/inciso seguinte vira um
    pedaço formado por "caput + trecho", para que nenhum pedaço perca o
    contexto do enunciado do artigo.
    """
    linhas = [linha.strip() for linha in texto.split("\n") if linha.strip()]
    if not linhas:
        return []
    caput = linhas[0]
    if len(linhas) == 1:
        return [caput]
    return [caput, *(f"{caput}\n{linha}" for linha in linhas[1:])]
