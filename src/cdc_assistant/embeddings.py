"""Embedding similarity search with sentence-transformers.

Uses the intfloat/multilingual-e5-small model, which requires the "query: "
prefix on questions and "passage: " on articles.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from cdc_assistant.chunks import split_into_chunks

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


def count_tokens(tokenizer, text: str) -> int:
    """Counts the tokens in `text` without truncation."""
    enc = tokenizer([text], add_special_tokens=True, truncation=False)
    return len(enc["input_ids"][0])


def articles_over_token_limit(tokenizer, documents, limit: int = 512) -> list[str]:
    """Numbers of the articles whose text (with "passage: " prefix) exceeds the limit."""
    return [
        number
        for number, text in documents
        if count_tokens(tokenizer, PASSAGE_PREFIX + text) > limit
    ]


class EmbeddingsSearcher:
    def __init__(self, model: str = "intfloat/multilingual-e5-small"):
        self._model = SentenceTransformer(model)
        self._numbers: list[str] = []
        self._embeddings: np.ndarray | None = None

    def fit(self, documents: list[tuple[str, str]]) -> None:
        self._numbers = [n for n, _ in documents]
        texts = [PASSAGE_PREFIX + t for _, t in documents]
        self._embeddings = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )

    def search(self, query: str, k: int = 5) -> list[str]:
        q = self._model.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        assert self._embeddings is not None
        sims = self._embeddings @ q[0]
        ranking = np.argsort(-sims)
        return [self._numbers[i] for i in ranking[:k]]

    def articles_over_token_limit(
        self, documents: list[tuple[str, str]], limit: int = 512
    ) -> list[str]:
        return articles_over_token_limit(self._model.tokenizer, documents, limit)


class ChunkedEmbeddingsSearcher:
    """Embeddings in which long articles are split into chunks.

    Articles with more than `token_limit` tokens (counting the "passage: "
    prefix) are split by paragraph/clause, repeating the caput. An article's
    score is the score of its best chunk.
    """

    def __init__(
        self,
        model: str = "intfloat/multilingual-e5-small",
        token_limit: int = 512,
    ):
        self._model = SentenceTransformer(model)
        self._token_limit = token_limit
        self._numbers: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._indices_by_article: dict[str, list[int]] = {}

    def fit(self, documents: list[tuple[str, str]]) -> None:
        self._numbers = [n for n, _ in documents]

        chunks: list[tuple[str, str]] = []
        for number, text in documents:
            n_tokens = count_tokens(
                self._model.tokenizer, PASSAGE_PREFIX + text
            )
            parts = split_into_chunks(text) if n_tokens > self._token_limit else [text]
            chunks.extend((number, part) for part in parts)

        self._indices_by_article = {}
        for index, (number, _) in enumerate(chunks):
            self._indices_by_article.setdefault(number, []).append(index)

        texts = [PASSAGE_PREFIX + part for _, part in chunks]
        self._embeddings = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )

    def search(self, query: str, k: int = 5) -> list[str]:
        q = self._model.encode(
            [QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        assert self._embeddings is not None
        sims = self._embeddings @ q[0]
        scores = {
            number: float(sims[indices].max())
            for number, indices in self._indices_by_article.items()
        }
        ranking = sorted(scores, key=scores.get, reverse=True)
        return ranking[:k]
