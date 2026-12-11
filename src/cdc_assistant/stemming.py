"""Tokenization with Portuguese stemming (PyStemmer)."""

from __future__ import annotations

from Stemmer import Stemmer

from cdc_assistant.search import tokenize

_STEMMER = Stemmer("portuguese")


def tokenize_with_stemming(text: str) -> list[str]:
    """Tokenizes with the same rule as the baseline and applies Portuguese stemming."""
    return [_STEMMER.stemWord(tok) for tok in tokenize(text)]
