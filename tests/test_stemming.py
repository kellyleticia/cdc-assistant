"""Testes do stemming em português (PyStemmer)."""

from assistente_cdc.stemming import tokenizar_com_stem


def test_stem_reduz_plural():
    assert tokenizar_com_stem("Consumidores adquirem produtos") == [
        "consumidor",
        "adqu",
        "produt",
    ]


def test_stem_minusculo_como_baseline():
    assert tokenizar_com_stem("FÍSICA Pessoa") == ["físic", "pesso"]
