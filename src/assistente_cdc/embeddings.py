"""Busca por similaridade de embeddings com sentence-transformers.

Usa o modelo intfloat/multilingual-e5-small, que exige os prefixos "query: "
nas perguntas e "passage: " nos artigos.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

PREFIXO_PASSAGEM = "passage: "
PREFIXO_QUERY = "query: "


def contar_tokens(tokenizer, texto: str) -> int:
    """Conta os tokens de `texto` sem truncamento."""
    enc = tokenizer([texto], add_special_tokens=True, truncation=False)
    return len(enc["input_ids"][0])


def artigos_acima_de_tokens(tokenizer, documentos, limite: int = 512) -> list[str]:
    """Números dos artigos cujo texto (com prefixo "passage: ") passa do limite."""
    return [
        numero
        for numero, texto in documentos
        if contar_tokens(tokenizer, PREFIXO_PASSAGEM + texto) > limite
    ]


class BuscadorEmbeddings:
    def __init__(self, modelo: str = "intfloat/multilingual-e5-small"):
        self._modelo = SentenceTransformer(modelo)
        self._numeros: list[str] = []
        self._embeddings: np.ndarray | None = None

    def fit(self, documentos: list[tuple[str, str]]) -> None:
        self._numeros = [n for n, _ in documentos]
        textos = [PREFIXO_PASSAGEM + t for _, t in documentos]
        self._embeddings = self._modelo.encode(
            textos, normalize_embeddings=True, show_progress_bar=False
        )

    def buscar(self, consulta: str, k: int = 5) -> list[str]:
        q = self._modelo.encode(
            [PREFIXO_QUERY + consulta],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        assert self._embeddings is not None
        sims = self._embeddings @ q[0]
        ranking = np.argsort(-sims)
        return [self._numeros[i] for i in ranking[:k]]

    def artigos_acima_de_tokens(
        self, documentos: list[tuple[str, str]], limite: int = 512
    ) -> list[str]:
        return artigos_acima_de_tokens(self._modelo.tokenizer, documentos, limite)
