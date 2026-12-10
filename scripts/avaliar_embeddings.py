"""Avalia busca por embeddings (4b) e grava resultados/embeddings.json."""

from __future__ import annotations

import json
from pathlib import Path

from assistente_cdc.avaliacao import carregar_avaliacao
from assistente_cdc.embeddings import BuscadorEmbeddings
from assistente_cdc.ingestao import carregar_artigos
from assistente_cdc.relatorio import avaliar

K = 5
MODELO = "intfloat/multilingual-e5-small"
LIMITE_TOKENS = 512
RAIZ = Path(__file__).parent.parent


def main() -> None:
    artigos = carregar_artigos(RAIZ / "data" / "cdc.html")
    avaliacao = carregar_avaliacao(RAIZ / "data" / "avaliacao.jsonl")

    documentos = [(a.numero, a.texto) for a in artigos if not a.vetado]

    buscador = BuscadorEmbeddings(modelo=MODELO)
    buscador.fit(documentos)
    acima = buscador.artigos_acima_de_tokens(documentos, LIMITE_TOKENS)

    def buscar(consulta: str, k: int) -> list[str]:
        return buscador.buscar(consulta, k)

    resultado = avaliar(buscar, avaliacao, K)
    resultado["resumo"]["config"] = {
        "modelo": MODELO,
        "prefixo_query": "query: ",
        "prefixo_passagem": "passage: ",
        "normalizar": True,
        "k": K,
    }
    resultado["acima_de_512_tokens"] = {"n": len(acima), "artigos": acima}

    saida = RAIZ / "resultados" / "embeddings.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    resumo = resultado["resumo"]
    print(f"recall@{K} / MRR@{K}")
    for chave in ["total", "simples", "multi"]:
        r = resumo[chave]
        print(f"{chave:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\nartigos com mais de {LIMITE_TOKENS} tokens: {len(acima)}")
    print(f"resultados salvos em {saida}")


if __name__ == "__main__":
    main()
