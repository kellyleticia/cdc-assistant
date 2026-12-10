"""Testes de fumaça do BM25, com documentos sintéticos (sem usar o avaliacao.jsonl)."""

from assistente_cdc.busca import BM25, tokenizar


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


def test_tokenizar():
    assert tokenizar("Consumidor é toda pessoa FÍSICA") == [
        "consumidor",
        "é",
        "toda",
        "pessoa",
        "física",
    ]


def test_busca_encontra_termo_direto():
    top = _bm25().buscar("produto", k=1)
    assert top == ["a"]


def test_busca_retorna_k_sem_repeticao():
    top = _bm25().buscar("consumidor fornecedor", k=3)
    assert len(top) == 3
    assert len(top) == len(set(top))
    assert set(top) <= {"a", "b", "c"}


def test_busca_limita_a_k():
    assert len(_bm25().buscar("consumidor", k=2)) == 2
