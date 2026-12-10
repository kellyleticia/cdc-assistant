"""Testes da etapa 1: ingestão e divisão por artigo do CDC."""

import re
from pathlib import Path

import pytest

from assistente_cdc.ingestao import carregar_artigos

CABECALHO_RE = re.compile(r"^(TÍTULO|CAPÍTULO|SEÇÃO) [IVXLC]+(?:-[A-Z])? .+$")

DATA = Path(__file__).parent.parent / "data" / "cdc.html"


@pytest.fixture(scope="module")
def artigos():
    return carregar_artigos(DATA)


def _numeros_esperados():
    extras = {
        "42": ["42-A"],
        "54": ["54-A", "54-B", "54-C", "54-D", "54-E", "54-F", "54-G"],
        "104": ["104-A", "104-B", "104-C"],
    }
    numeros = []
    for n in range(1, 120):
        numero = str(n)
        numeros.append(numero)
        numeros.extend(extras.get(numero, []))
    return numeros


def test_total_de_artigos(artigos):
    assert len(artigos) == 130


def test_artigos_sem_repeticao(artigos):
    numeros = [a.numero for a in artigos]
    assert len(numeros) == len(set(numeros))


def test_numeros_esperados(artigos):
    assert [a.numero for a in artigos] == _numeros_esperados()


def test_vetados_por_inteiro(artigos):
    vetados = [a.numero for a in artigos if a.vetado]
    assert vetados == [
        "11",
        "15",
        "16",
        "45",
        "54-E",
        "62",
        "85",
        "86",
        "89",
        "96",
        "108",
        "109",
    ]


def test_artigo_2_texto(artigos):
    a = next(a for a in artigos if a.numero == "2")
    assert "Consumidor é toda pessoa física ou jurídica" in a.texto
    assert "destinatário final" in a.texto


def test_artigo_54_e_vetado_com_nota(artigos):
    a = next(a for a in artigos if a.numero == "54-E")
    assert a.vetado is True
    assert any("14.181" in n for n in a.notas)


def test_cabecalho_nao_vaza_para_texto(artigos):
    for a in artigos:
        assert "TÍTULO" not in a.texto
        assert "CAPÍTULO" not in a.texto
        assert "SEÇÃO" not in a.texto


def test_texto_sem_tags_html(artigos):
    for a in artigos:
        assert "<" not in a.texto
        assert "&nbsp;" not in a.texto


def test_campos_obrigatorios_preenchidos(artigos):
    for a in artigos:
        assert a.numero
        assert a.texto
        assert a.titulo


def test_artigos_110_a_117_citam_outra_lei(artigos):
    citados = {a.numero for a in artigos if "7.347" in a.texto}
    assert {"110", "111", "112", "113", "114", "115", "116", "117"} <= citados


def test_notas_extraidas_para_fora_do_texto(artigos):
    a = next(a for a in artigos if a.numero == "39")
    assert any("Redação dada" in n for n in a.notas)
    assert "Redação dada" not in a.texto


def test_notas_incluem_vigencia(artigos):
    a = next(a for a in artigos if a.numero == "6")
    assert any("Vigência" in n for n in a.notas)


def test_cabecalhos_tem_numero_e_nome(artigos):
    for a in artigos:
        assert CABECALHO_RE.match(a.titulo)
        if a.capitulo:
            assert CABECALHO_RE.match(a.capitulo)
        if a.secao:
            assert CABECALHO_RE.match(a.secao)


def test_vide_fora_do_cabecalho(artigos):
    for a in artigos:
        assert "Vide" not in a.titulo
        assert "Vide" not in a.capitulo
        assert "Vide" not in a.secao


def test_vide_nas_notas_do_bloco(artigos):
    cap_vii = [a for a in artigos if a.capitulo.startswith("CAPÍTULO VII")]
    assert {a.numero for a in cap_vii} == {"55", "56", "57", "58", "59", "60"}
    for a in cap_vii:
        assert "(Vide Lei nº 8.656, de 1993)" in a.notas


def test_artigos_54_e_e_57_sao_titulo_i(artigos):
    titulo_i = "TÍTULO I Dos Direitos do Consumidor"
    assert next(a for a in artigos if a.numero == "54-E").titulo == titulo_i
    assert next(a for a in artigos if a.numero == "57").titulo == titulo_i


def test_artigo_119_sem_rodape(artigos):
    a = next(a for a in artigos if a.numero == "119")
    assert a.texto == "Revogam-se as disposições em contrário."
    assert "Brasília" not in a.texto
    assert "FERNANDO" not in a.texto
    assert "não substitui" not in a.texto
