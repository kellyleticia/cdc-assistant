"""Testes do relatório de avaliação compartilhado."""

from assistente_cdc.avaliacao import Pergunta
from assistente_cdc.relatorio import avaliar


def _buscador(mapa: dict[str, list[str]]):
    def buscar(consulta: str, k: int) -> list[str]:
        return mapa[consulta][:k]

    return buscar


def test_avaliar_ignora_fora_e_agrega_tipos():
    avaliacao = [
        Pergunta("pergunta a", ["2"], "simples"),
        Pergunta("pergunta b", ["3", "4"], "multi"),
        Pergunta("fora", [], "fora"),
    ]
    buscar = _buscador({"pergunta a": ["2", "9"], "pergunta b": ["3", "5"], "fora": ["1"]})

    resultado = avaliar(buscar, avaliacao, k=5)
    assert resultado["resumo"]["total"]["n"] == 2
    assert resultado["resumo"]["simples"]["recall_at_5"] == 1.0
    assert resultado["resumo"]["multi"]["recall_at_5"] == 0.5
    assert len(resultado["perguntas"]) == 2
