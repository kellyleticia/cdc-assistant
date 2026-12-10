"""Carregamento do conjunto de avaliação (data/avaliacao.jsonl)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Pergunta:
    pergunta: str
    artigos: list[str]
    tipo: str


def carregar_avaliacao(caminho: str | Path) -> list[Pergunta]:
    itens: list[Pergunta] = []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            obj = json.loads(linha)
            itens.append(
                Pergunta(
                    pergunta=obj["pergunta"],
                    artigos=obj["artigos"],
                    tipo=obj["tipo"],
                )
            )
    return itens
