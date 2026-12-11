"""Lexical BM25 search over the CDC articles.

Own implementation, with no dependencies, to serve as a baseline. Do not tune
k1/b/tokenization to improve the metrics: this is the starting point.
"""

from __future__ import annotations

import math
import re
from typing import Callable


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ):
        self.k1 = k1
        self.b = b
        self._tokenizer = tokenizer
        self._numbers: list[str] = []
        self._docs: list[list[str]] = []
        self._tf: list[dict[str, int]] = []
        self._df: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._n = 0
        self._avgdl = 0.0

    def fit(self, documents: list[tuple[str, str]]) -> None:
        """Indexes (article number, text) pairs."""
        self._numbers = [n for n, _ in documents]
        self._docs = [self._tokenizer(t) for _, t in documents]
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

    def search(self, query: str, k: int = 5) -> list[str]:
        """Returns the numbers of the k most relevant articles, in order."""
        tokens = self._tokenizer(query)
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
        return [self._numbers[i] for i in ranking[:k]]
