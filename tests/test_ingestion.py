"""Tests for stage 1: ingestion and article splitting of the CDC."""

import re
from pathlib import Path

import pytest

from cdc_assistant.ingestion import load_articles

HEADER_RE = re.compile(r"^(TÍTULO|CAPÍTULO|SEÇÃO) [IVXLC]+(?:-[A-Z])? .+$")

DATA = Path(__file__).parent.parent / "data" / "cdc.html"


@pytest.fixture(scope="module")
def articles():
    return load_articles(DATA)


def _expected_numbers():
    extras = {
        "42": ["42-A"],
        "54": ["54-A", "54-B", "54-C", "54-D", "54-E", "54-F", "54-G"],
        "104": ["104-A", "104-B", "104-C"],
    }
    numbers = []
    for n in range(1, 120):
        number = str(n)
        numbers.append(number)
        numbers.extend(extras.get(number, []))
    return numbers


def test_total_articles(articles):
    assert len(articles) == 130


def test_articles_without_repetition(articles):
    numbers = [a.number for a in articles]
    assert len(numbers) == len(set(numbers))


def test_expected_numbers(articles):
    assert [a.number for a in articles] == _expected_numbers()


def test_fully_vetoed(articles):
    vetoed = [a.number for a in articles if a.vetoed]
    assert vetoed == [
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


def test_article_2_text(articles):
    a = next(a for a in articles if a.number == "2")
    assert "Consumidor é toda pessoa física ou jurídica" in a.text
    assert "destinatário final" in a.text


def test_article_54_e_vetoed_with_note(articles):
    a = next(a for a in articles if a.number == "54-E")
    assert a.vetoed is True
    assert any("14.181" in n for n in a.notes)


def test_header_does_not_leak_into_text(articles):
    for a in articles:
        assert "TÍTULO" not in a.text
        assert "CAPÍTULO" not in a.text
        assert "SEÇÃO" not in a.text


def test_text_without_html_tags(articles):
    for a in articles:
        assert "<" not in a.text
        assert "&nbsp;" not in a.text


def test_required_fields_filled(articles):
    for a in articles:
        assert a.number
        assert a.text
        assert a.title


def test_articles_110_to_117_cite_another_law(articles):
    cited = {a.number for a in articles if "7.347" in a.text}
    assert {"110", "111", "112", "113", "114", "115", "116", "117"} <= cited


def test_notes_extracted_out_of_text(articles):
    a = next(a for a in articles if a.number == "39")
    assert any("Redação dada" in n for n in a.notes)
    assert "Redação dada" not in a.text


def test_notes_include_effectiveness(articles):
    a = next(a for a in articles if a.number == "6")
    assert any("Vigência" in n for n in a.notes)


def test_headers_have_number_and_name(articles):
    for a in articles:
        assert HEADER_RE.match(a.title)
        if a.chapter:
            assert HEADER_RE.match(a.chapter)
        if a.section:
            assert HEADER_RE.match(a.section)


def test_vide_outside_header(articles):
    for a in articles:
        assert "Vide" not in a.title
        assert "Vide" not in a.chapter
        assert "Vide" not in a.section


def test_vide_in_block_notes(articles):
    chapter_vii = [a for a in articles if a.chapter.startswith("CAPÍTULO VII")]
    assert {a.number for a in chapter_vii} == {"55", "56", "57", "58", "59", "60"}
    for a in chapter_vii:
        assert "(Vide Lei nº 8.656, de 1993)" in a.notes


def test_articles_54_e_and_57_are_title_i(articles):
    title_i = "TÍTULO I Dos Direitos do Consumidor"
    assert next(a for a in articles if a.number == "54-E").title == title_i
    assert next(a for a in articles if a.number == "57").title == title_i


def test_article_119_without_footer(articles):
    a = next(a for a in articles if a.number == "119")
    assert a.text == "Revogam-se as disposições em contrário."
    assert "Brasília" not in a.text
    assert "FERNANDO" not in a.text
    assert "não substitui" not in a.text
