"""Tests for the shared evaluation report."""

from cdc_assistant.evaluation import Question
from cdc_assistant.report import evaluate


def _searcher(mapping: dict[str, list[str]]):
    def search(query: str, k: int) -> list[str]:
        return mapping[query][:k]

    return search


def test_evaluate_ignores_out_of_scope_and_aggregates_types():
    evaluation = [
        Question("question a", ["2"], "simple"),
        Question("question b", ["3", "4"], "multi"),
        Question("out of scope", [], "out_of_scope"),
    ]
    search = _searcher({"question a": ["2", "9"], "question b": ["3", "5"], "out of scope": ["1"]})

    result = evaluate(search, evaluation, k=5)
    assert result["summary"]["total"]["n"] == 2
    assert result["summary"]["simple"]["recall_at_5"] == 1.0
    assert result["summary"]["multi"]["recall_at_5"] == 0.5
    assert len(result["questions"]) == 2
