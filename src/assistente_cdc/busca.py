"""Busca lexical BM25 sobre os artigos do CDC.

Implementação própria, sem dependências, para servir de baseline. Não ajuste
k1/b/tokenização para melhorar as métricas: este é o ponto de partida.
"""

from __future__ import annotations

import math
import re
from typing import Callable


def tokenizar(texto: str) -> list[str]:
    return re.findall(r"\w+", texto.lower())


class BM25:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizador: Callable[[str], list[str]] = tokenizar,
    ):
        self.k1 = k1
        self.b = b
        self._tokenizador = tokenizador
        self._numeros: list[str] = []
        self._docs: list[list[str]] = []
        self._tf: list[dict[str, int]] = []
        self._df: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._n = 0
        self._avgdl = 0.0

    def fit(self, documentos: list[tuple[str, str]]) -> None:
        """Indexa pares (número do artigo, texto)."""
        self._numeros = [n for n, _ in documentos]
        self._docs = [self._tokenizador(t) for _, t in documentos]
        self._n = len(self._docs)
        self._avgdl = sum(len(d) for d in self._docs) / self._n if self._n else 0.0

        self._tf = []
        self._df = {}
        for doc in self._docs:
            tf: dict[str, int] = {}
            for tok in doc:
                tf[tok] = tf.get(tok, 0) + 1
            self._tf.append(tf)
            for tok in tf:
                self._df[tok] = self._df.get(tok, 0) + 1

        self._idf = {}
        for tok, df in self._df.items():
            self._idf[tok] = math.log((self._n - df + 0.5) / (df + 0.5) + 1)

    def buscar(self, consulta: str, k: int = 5) -> list[str]:
        """Retorna os números dos k artigos mais relevantes, em ordem."""
        tokens = self._tokenizador(consulta)
        scores: list[float] = []
        for i in range(self._n):
            score = 0.0
            doc_len = len(self._docs[i])
            tf = self._tf[i]
            for tok in tokens:
                idf = self._idf.get(tok)
                if idf is None:
                    continue
                f = tf.get(tok, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * doc_len / self._avgdl)
                score += idf * (f * (self.k1 + 1)) / denom
            scores.append(score)

        ranking = sorted(range(self._n), key=lambda i: scores[i], reverse=True)
        return [self._numeros[i] for i in ranking[:k]]
