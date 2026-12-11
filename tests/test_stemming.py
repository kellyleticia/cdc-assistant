"""Tests for Portuguese stemming (PyStemmer)."""

from cdc_assistant.stemming import tokenize_with_stemming


def test_stem_reduces_plural():
    assert tokenize_with_stemming("Consumidores adquirem produtos") == [
        "consumidor",
        "adqu",
        "produt",
    ]


def test_stem_lowercase_like_baseline():
    assert tokenize_with_stemming("FÍSICA Pessoa") == ["físic", "pesso"]
