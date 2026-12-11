"""Tests for token counting without truncation (does not download the model)."""

from cdc_assistant.embeddings import articles_over_token_limit, count_tokens


class _FakeTokenizer:
    """One character becomes one token, plus one special token."""

    def __init__(self):
        self.calls: list[tuple[bool, ...]] = []

    def __call__(self, texts, add_special_tokens=True, truncation=False):
        self.calls.append((truncation,))
        return {"input_ids": [[0] * (len(t) + 1) for t in texts]}


def test_count_tokens_without_truncation():
    tokenizer = _FakeTokenizer()
    assert count_tokens(tokenizer, "abc") == 4
    assert tokenizer.calls == [(False,)]


def test_articles_over_limit_counts_prefix():
    tokenizer = _FakeTokenizer()
    # "passage: " prefix = 9 chars. "1" has 10 chars => 20 tokens.
    # "2" has 2 chars => 12 tokens.
    over = articles_over_token_limit(
        tokenizer, [("1", "x" * 10), ("2", "x" * 2)], limit=15
    )
    assert over == ["1"]
