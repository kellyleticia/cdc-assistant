"""Tokenização com stemming em português (PyStemmer)."""

from __future__ import annotations

from Stemmer import Stemmer

from assistente_cdc.busca import tokenizar

_STEMMER = Stemmer("portuguese")


def tokenizar_com_stem(texto: str) -> list[str]:
    """Tokeniza com a mesma regra do baseline e aplica stemming português."""
    return [_STEMMER.stemWord(tok) for tok in tokenizar(texto)]
