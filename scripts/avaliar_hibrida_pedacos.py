"""Avalia híbrida 4d: BM25-stem + embeddings com artigos longos divididos em pedaços."""

from __future__ import annotations

import json
from pathlib import Path

from assistente_cdc.avaliacao import carregar_avaliacao
from assistente_cdc.busca import BM25
from assistente_cdc.embeddings import BuscadorEmbeddingsPorPedacos, artigos_acima_de_tokens
from assistente_cdc.fusao import rrf
from assistente_cdc.ingestao import carregar_artigos
from assistente_cdc.relatorio import avaliar
from assistente_cdc.stemming import tokenizar_com_stem

K = 5
MODELO = "intfloat/multilingual-e5-small"
RRF_K = 60
TOP = 20
LIMITE_TOKENS = 512
RAIZ = Path(__file__).parent.parent


def main() -> None:
    artigos = carregar_artigos(RAIZ / "data" / "cdc.html")
    avaliacao = carregar_avaliacao(RAIZ / "data" / "avaliacao.jsonl")

    documentos = [(a.numero, a.texto) for a in artigos if not a.vetado]

    bm25 = BM25(tokenizador=tokenizar_com_stem)
    bm25.fit(documentos)

    embeddings = BuscadorEmbeddingsPorPedacos(modelo=MODELO, limite_tokens=LIMITE_TOKENS)
    embeddings.fit(documentos)
    longos = artigos_acima_de_tokens(embeddings._modelo.tokenizer, documentos, LIMITE_TOKENS)

    def buscar(consulta: str, k: int) -> list[str]:
        ranking_bm25 = bm25.buscar(consulta, k=TOP)
        ranking_emb = embeddings.buscar(consulta, k=TOP)
        return rrf([ranking_bm25, ranking_emb], k=RRF_K)[:k]

    resultado = avaliar(buscar, avaliacao, K)
    resultado["resumo"]["config"] = {
        "bm25": {"k1": 1.5, "b": 0.75, "stemming": "pystemmer/portuguese"},
        "embeddings": {
            "modelo": MODELO,
            "prefixos": ["query: ", "passage: "],
            "longos_divididos": longos,
            "caput_repetido": True,
            "nota_do_artigo": "melhor pedaço",
        },
        "rrf": {"k": RRF_K, "top_por_ranque": TOP},
        "k": K,
    }

    saida = RAIZ / "resultados" / "hibrida_pedacos.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    resumo = resultado["resumo"]
    print(f"recall@{K} / MRR@{K}")
    for chave in ["total", "simples", "multi"]:
        r = resumo[chave]
        print(f"{chave:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\nartigos longos divididos em pedaços: {longos}")
    print(f"resultados salvos em {saida}")


if __name__ == "__main__":
    main()
