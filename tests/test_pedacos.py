"""Testes da divisão de artigos longos em pedaços."""

from assistente_cdc.pedacos import dividir_em_pedacos


def test_texto_curto_vira_um_pedaco():
    assert dividir_em_pedacos("Artigo único, sem parágrafo.") == [
        "Artigo único, sem parágrafo."
    ]


def test_caput_repetido_em_cada_pedaco():
    texto = "São nulas as cláusulas que:\nI - primeiro inciso;\nII - segundo inciso."
    assert dividir_em_pedacos(texto) == [
        "São nulas as cláusulas que:",
        "São nulas as cláusulas que:\nI - primeiro inciso;",
        "São nulas as cláusulas que:\nII - segundo inciso.",
    ]


def test_paragrafos_e_incisos_viram_pedacos():
    texto = "Caput.\n§ 1º parágrafo.\n§ 2º outro parágrafo."
    pedacos = dividir_em_pedacos(texto)
    assert pedacos[0] == "Caput."
    assert all(p.startswith("Caput.\n") for p in pedacos[1:])


def test_linhas_vazias_ignoradas():
    assert dividir_em_pedacos("Caput.\n\n\nI - inciso.") == [
        "Caput.",
        "Caput.\nI - inciso.",
    ]
