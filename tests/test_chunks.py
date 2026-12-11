"""Tests for the splitting of long articles into chunks."""

from cdc_assistant.chunks import split_into_chunks


def test_short_text_becomes_a_single_chunk():
    assert split_into_chunks("Artigo único, sem parágrafo.") == [
        "Artigo único, sem parágrafo."
    ]


def test_caput_repeated_in_each_chunk():
    text = "São nulas as cláusulas que:\nI - primeiro inciso;\nII - segundo inciso."
    assert split_into_chunks(text) == [
        "São nulas as cláusulas que:",
        "São nulas as cláusulas que:\nI - primeiro inciso;",
        "São nulas as cláusulas que:\nII - segundo inciso.",
    ]


def test_paragraphs_and_clauses_become_chunks():
    text = "Caput.\n§ 1º parágrafo.\n§ 2º outro parágrafo."
    chunks = split_into_chunks(text)
    assert chunks[0] == "Caput."
    assert all(c.startswith("Caput.\n") for c in chunks[1:])


def test_empty_lines_ignored():
    assert split_into_chunks("Caput.\n\n\nI - inciso.") == [
        "Caput.",
        "Caput.\nI - inciso.",
    ]
