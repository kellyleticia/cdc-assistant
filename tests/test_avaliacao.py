"""Validação do conjunto de avaliação (data/avaliacao.jsonl)."""

from pathlib import Path

import pytest

from assistente_cdc.avaliacao import carregar_avaliacao
from assistente_cdc.ingestao import carregar_artigos

DATA_HTML = Path(__file__).parent.parent / "data" / "cdc.html"
DATA_AVALIACAO = Path(__file__).parent.parent / "data" / "avaliacao.jsonl"


@pytest.fixture(scope="module")
def avaliacao():
    return carregar_avaliacao(DATA_AVALIACAO)


def test_30_perguntas(avaliacao):
    assert len(avaliacao) == 30


def test_campos_presentes(avaliacao):
    for p in avaliacao:
        assert p.pergunta.strip()
        assert isinstance(p.artigos, list)
        assert p.tipo in {"simples", "multi", "fora"}


def test_cinco_com_lista_vazia(avaliacao):
    vazias = [p for p in avaliacao if not p.artigos]
    assert len(vazias) == 5


def test_artigos_existentes_e_nao_vetados(avaliacao):
    artigos = carregar_artigos(DATA_HTML)
    numeros = {a.numero for a in artigos}
    vetados = {a.numero for a in artigos if a.vetado}
    for p in avaliacao:
        for numero in p.artigos:
            assert numero in numeros, f"artigo inexistente: {numero}"
            assert numero not in vetados, f"artigo vetado: {numero}"


def test_consistencia_tipo_e_artigos(avaliacao):
    for p in avaliacao:
        if p.tipo == "fora":
            assert p.artigos == []
        elif p.tipo == "simples":
            assert len(p.artigos) == 1
        else:
            assert len(p.artigos) > 1


def test_perguntas_unicas(avaliacao):
    assert len({p.pergunta for p in avaliacao}) == 30
