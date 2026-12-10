"""Testes da fusão de rankings com Reciprocal Rank Fusion."""

from assistente_cdc.fusao import rrf


def test_rrf_ordena_por_presenca_e_posicao():
    fundidos = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fundidos[0] in {"a", "b"}
    assert fundidos[1] in {"a", "b"}
    assert set(fundidos) == {"a", "b", "c", "d"}


def test_rrf_valoriza_quem_aparece_nas_duas_listas():
    fundidos = rrf([["a", "b"], ["a", "c"]], k=60)
    assert fundidos[0] == "a"


def test_rrf_sem_repeticoes():
    fundidos = rrf([["a", "b", "c"], ["b", "a", "d"], ["a", "b", "c"]], k=60)
    assert len(fundidos) == len(set(fundidos)) == 4
