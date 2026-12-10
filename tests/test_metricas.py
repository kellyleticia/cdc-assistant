"""Testes das métricas recall@k e MRR@k."""

from assistente_cdc.metricas import media, mrr_at_k, recall_at_k


def test_recall_fração_dos_esperados():
    assert recall_at_k(["2", "3"], ["5", "3", "2"], k=5) == 1.0
    assert recall_at_k(["2", "3"], ["5", "3", "6"], k=5) == 0.5
    assert recall_at_k(["2"], ["5", "3"], k=5) == 0.0


def test_recall_respeita_k():
    assert recall_at_k(["2", "3", "4"], ["2", "3", "5", "4"], k=3) == 2 / 3


def test_recall_lista_vazia():
    assert recall_at_k([], ["2", "3"], k=5) == 0.0


def test_mrr_primeiro_acerto():
    assert mrr_at_k(["2", "3"], ["5", "3", "2"], k=5) == 0.5
    assert mrr_at_k(["2"], ["2", "3"], k=5) == 1.0
    assert mrr_at_k(["2"], ["5", "3"], k=5) == 0.0


def test_mrr_respeita_k():
    assert mrr_at_k(["2"], ["5", "6", "2"], k=2) == 0.0


def test_media():
    pares = [(["2"], ["2", "3"]), (["3"], ["5", "6"])]
    res = media(pares, k=5)
    assert res["n"] == 2
    assert res["recall_at_5"] == 0.5
    assert res["mrr_at_5"] == 0.5


def test_media_vazia():
    res = media([], k=5)
    assert res["n"] == 0
    assert res["recall_at_5"] == 0.0
    assert res["mrr_at_5"] == 0.0
