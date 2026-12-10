"""Busca por similaridade de embeddings com sentence-transformers.

Usa o modelo intfloat/multilingual-e5-small, que exige os prefixos "query: "
nas perguntas e "passage: " nos artigos.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

PREFIXO_PASSAGEM = "passage: "
PREFIXO_QUERY = "query: "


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
        """Números dos artigos cujo texto (com prefixo) passa de `limite` tokens."""
        textos = [PREFIXO_PASSAGEM + t for _, t in documentos]
        tokenizado = self._modelo.preprocess(textos)
        ids = tokenizado["input_ids"]
        return [n for (n, _), seq in zip(documentos, ids) if len(seq) > limite]
