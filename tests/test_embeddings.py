"""Testes da contagem de tokens sem truncamento (não baixam o modelo)."""

from assistente_cdc.embeddings import artigos_acima_de_tokens, contar_tokens


class _TokenizerFake:
    """Um caractere vira um token, mais um token especial."""

    def __init__(self):
        self.chamadas: list[tuple[bool, ...]] = []

    def __call__(self, textos, add_special_tokens=True, truncation=False):
        self.chamadas.append((truncation,))
        return {"input_ids": [[0] * (len(t) + 1) for t in textos]}


def test_contar_tokens_sem_truncamento():
    tokenizer = _TokenizerFake()
    assert contar_tokens(tokenizer, "abc") == 4
    assert tokenizer.chamadas == [(False,)]


def test_artigos_acima_do_limite_conta_prefixo():
    tokenizer = _TokenizerFake()
    # prefixo "passage: " = 9 chars. "1" tem 10 chars => 20 tokens.
    # "2" tem 2 chars => 12 tokens.
    acima = artigos_acima_de_tokens(
        tokenizer, [("1", "x" * 10), ("2", "x" * 2)], limite=15
    )
    assert acima == ["1"]
