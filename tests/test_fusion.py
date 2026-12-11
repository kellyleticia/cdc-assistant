"""Tests for ranking fusion with Reciprocal Rank Fusion."""

from cdc_assistant.fusion import rrf


def test_rrf_orders_by_presence_and_position():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[0] in {"a", "b"}
    assert fused[1] in {"a", "b"}
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_values_who_appears_in_both_lists():
    fused = rrf([["a", "b"], ["a", "c"]], k=60)
    assert fused[0] == "a"


def test_rrf_without_repetition():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"], ["a", "b", "c"]], k=60)
    assert len(fused) == len(set(fused)) == 4
