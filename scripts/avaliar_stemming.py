"""Avalia BM25 com stemming em português (4a) e grava resultados/bm25_stemming.json."""

from __future__ import annotations

import json
from pathlib import Path

from assistente_cdc.avaliacao import carregar_avaliacao
from assistente_cdc.busca import BM25
from assistente_cdc.ingestao import carregar_artigos
from assistente_cdc.relatorio import avaliar
from assistente_cdc.stemming import tokenizar_com_stem

K = 5
RAIZ = Path(__file__).parent.parent


def main() -> None:
    artigos = carregar_artigos(RAIZ / "data" / "cdc.html")
    avaliacao = carregar_avaliacao(RAIZ / "data" / "avaliacao.jsonl")

    bm25 = BM25(tokenizador=tokenizar_com_stem)
    bm25.fit([(a.numero, a.texto) for a in artigos if not a.vetado])

    def buscar(consulta: str, k: int) -> list[str]:
        return bm25.buscar(consulta, k)

    resultado = avaliar(buscar, avaliacao, K)
    resultado["resumo"]["config"] = {
        "k1": 1.5,
        "b": 0.75,
        "k": K,
        "stemming": "pystemmer/portuguese",
    }

    saida = RAIZ / "resultados" / "bm25_stemming.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    resumo = resultado["resumo"]
    print(f"recall@{K} / MRR@{K}")
    for chave in ["total", "simples", "multi"]:
        r = resumo[chave]
        print(f"{chave:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\nresultados salvos em {saida}")


if __name__ == "__main__":
    main()
