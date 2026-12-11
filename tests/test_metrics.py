"""Tests for the recall@k and MRR@k metrics."""

from cdc_assistant.metrics import mean, mrr_at_k, recall_at_k


def test_recall_fraction_of_expected():
    assert recall_at_k(["2", "3"], ["5", "3", "2"], k=5) == 1.0
    assert recall_at_k(["2", "3"], ["5", "3", "6"], k=5) == 0.5
    assert recall_at_k(["2"], ["5", "3"], k=5) == 0.0


def test_recall_respects_k():
    assert recall_at_k(["2", "3", "4"], ["2", "3", "5", "4"], k=3) == 2 / 3


def test_recall_empty_list():
    assert recall_at_k([], ["2", "3"], k=5) == 0.0


def test_mrr_first_hit():
    assert mrr_at_k(["2", "3"], ["5", "3", "2"], k=5) == 0.5
    assert mrr_at_k(["2"], ["2", "3"], k=5) == 1.0
    assert mrr_at_k(["2"], ["5", "3"], k=5) == 0.0


def test_mrr_respects_k():
    assert mrr_at_k(["2"], ["5", "6", "2"], k=2) == 0.0


def test_mean():
    pairs = [(["2"], ["2", "3"]), (["3"], ["5", "6"])]
    result = mean(pairs, k=5)
    assert result["n"] == 2
    assert result["recall_at_5"] == 0.5
    assert result["mrr_at_5"] == 0.5


def test_mean_empty():
    result = mean([], k=5)
    assert result["n"] == 0
    assert result["recall_at_5"] == 0.0
    assert result["mrr_at_5"] == 0.0
