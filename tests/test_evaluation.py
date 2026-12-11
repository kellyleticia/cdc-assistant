"""Validation of the evaluation set (data/evaluation.jsonl)."""

from pathlib import Path

import pytest

from cdc_assistant.evaluation import load_evaluation
from cdc_assistant.ingestion import load_articles

DATA_HTML = Path(__file__).parent.parent / "data" / "cdc.html"
DATA_EVALUATION = Path(__file__).parent.parent / "data" / "evaluation.jsonl"


@pytest.fixture(scope="module")
def evaluation():
    return load_evaluation(DATA_EVALUATION)


def test_30_questions(evaluation):
    assert len(evaluation) == 30


def test_fields_present(evaluation):
    for p in evaluation:
        assert p.question.strip()
        assert isinstance(p.articles, list)
        assert p.type in {"simple", "multi", "out_of_scope"}


def test_five_with_empty_list(evaluation):
    empty = [p for p in evaluation if not p.articles]
    assert len(empty) == 5


def test_articles_exist_and_are_not_vetoed(evaluation):
    articles = load_articles(DATA_HTML)
    numbers = {a.number for a in articles}
    vetoed = {a.number for a in articles if a.vetoed}
    for p in evaluation:
        for number in p.articles:
            assert number in numbers, f"nonexistent article: {number}"
            assert number not in vetoed, f"vetoed article: {number}"


def test_type_and_articles_consistency(evaluation):
    for p in evaluation:
        if p.type == "out_of_scope":
            assert p.articles == []
        elif p.type == "simple":
            assert len(p.articles) == 1
        else:
            assert len(p.articles) > 1


def test_unique_questions(evaluation):
    assert len({p.question for p in evaluation}) == 30
