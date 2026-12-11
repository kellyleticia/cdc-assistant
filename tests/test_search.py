"""Smoke tests for BM25, with synthetic documents (not using evaluation.jsonl)."""

from cdc_assistant.search import BM25, tokenize


def _bm25():
    bm25 = BM25()
    bm25.fit(
        [
            ("a", "consumidor adquire produto com defeito"),
            ("b", "fornecedor responde pela qualidade do serviço"),
            ("c", "crédito juros dívida financiamento"),
        ]
    )
    return bm25


def test_tokenize():
    assert tokenize("Consumidor é toda pessoa FÍSICA") == [
        "consumidor",
        "é",
        "toda",
        "pessoa",
        "física",
    ]


def test_search_finds_direct_term():
    top = _bm25().search("produto", k=1)
    assert top == ["a"]


def test_search_returns_k_without_repetition():
    top = _bm25().search("consumidor fornecedor", k=3)
    assert len(top) == 3
    assert len(top) == len(set(top))
    assert set(top) <= {"a", "b", "c"}


def test_search_limits_to_k():
    assert len(_bm25().search("consumidor", k=2)) == 2
