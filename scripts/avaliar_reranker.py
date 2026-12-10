"""Avalia a etapa 4e: reranking dos 20 primeiros da 4c com BAAI/bge-reranker-v2-m3.

Mede também recall@5, MRR@5, recall@20 e tempo médio por pergunta da 4c e da 4e.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from FlagEmbedding import FlagReranker

from assistente_cdc.avaliacao import carregar_avaliacao
from assistente_cdc.busca import BM25
from assistente_cdc.embeddings import BuscadorEmbeddings
from assistente_cdc.fusao import rrf
from assistente_cdc.ingestao import carregar_artigos
from assistente_cdc.metricas import media, mrr_at_k, recall_at_k
from assistente_cdc.stemming import tokenizar_com_stem

K = 5
MODELO = "intfloat/multilingual-e5-small"
RERANKER_MODELO = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 512
RRF_K = 60
TOP = 20
RAIZ = Path(__file__).parent.parent


def main() -> None:
    artigos = carregar_artigos(RAIZ / "data" / "cdc.html")
    avaliacao = carregar_avaliacao(RAIZ / "data" / "avaliacao.jsonl")

    documentos = [(a.numero, a.texto) for a in artigos if not a.vetado]
    texto_por_numero = dict(documentos)

    bm25 = BM25(tokenizador=tokenizar_com_stem)
    bm25.fit(documentos)

    embeddings = BuscadorEmbeddings(modelo=MODELO)
    embeddings.fit(documentos)

    reranker = FlagReranker(RERANKER_MODELO, use_fp16=False)

    def busca_4c(consulta: str) -> list[str]:
        return rrf(
            [bm25.buscar(consulta, k=TOP), embeddings.buscar(consulta, k=TOP)],
            k=RRF_K,
        )

    def busca_4e(consulta: str) -> list[str]:
        candidatos = busca_4c(consulta)[:TOP]
        pares = [[consulta, texto_por_numero[c]] for c in candidatos]
        scores = reranker.compute_score(pares)
        ranking = [c for c, _ in sorted(zip(candidatos, scores), key=lambda x: -x[1])]
        return ranking[:K]

    # warm-up (fora da medição)
    primeira = next(p for p in avaliacao if p.artigos)
    busca_4c(primeira.pergunta)
    busca_4e(primeira.pergunta)

    perguntas: list[dict] = []
    tempos_4c: list[float] = []
    tempos_4e: list[float] = []
    pares_4c: list[tuple[list[str], list[str]]] = []
    pares_4e: list[tuple[list[str], list[str]]] = []
    total_pares = 0
    pares_truncados = 0

    for p in avaliacao:
        if not p.artigos:
            continue

        t0 = time.perf_counter()
        ranking_4c = busca_4c(p.pergunta)
        tempos_4c.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        recuperados_4e = busca_4e(p.pergunta)
        tempos_4e.append(time.perf_counter() - t0)

        pares_4c.append((p.artigos, ranking_4c))
        pares_4e.append((p.artigos, recuperados_4e))

        candidatos = ranking_4c[:TOP]
        for c in candidatos:
            total_pares += 1
            n_tokens = len(
                reranker.tokenizer(
                    p.pergunta, texto_por_numero[c], truncation=False
                )["input_ids"]
            )
            if n_tokens > RERANKER_MAX_LENGTH:
                pares_truncados += 1

        perguntas.append(
            {
                "pergunta": p.pergunta,
                "tipo": p.tipo,
                "esperados": p.artigos,
                "recuperados_4c": ranking_4c[:K],
                "recuperados_4e": recuperados_4e,
                "recall_at_5": recall_at_k(p.artigos, recuperados_4e, K),
                "mrr_at_5": mrr_at_k(p.artigos, recuperados_4e, K),
            }
        )

    def _resumo(pares, tempos, k=K):
        r = media(pares, k)
        r["tempo_medio_ms"] = sum(tempos) / len(tempos) * 1000
        return r

    resumo_4c = _resumo(pares_4c, tempos_4c)
    resumo_4e = _resumo(pares_4e, tempos_4e)

    # recall@20 da 4c (para referência)
    r20 = [
        recall_at_k(esperados, ranking, k=20)
        for esperados, ranking in pares_4c
    ]
    resumo_4c["recall_at_20"] = sum(r20) / len(r20)

    resumo_4e["pares_truncados"] = pares_truncados
    resumo_4e["pares_totais"] = total_pares

    resultado = {
        "resumo": {
            "config": {
                "base_4c": {
                    "bm25": {"k1": 1.5, "b": 0.75, "stemming": "pystemmer/portuguese"},
                    "embeddings": {"modelo": MODELO, "prefixos": ["query: ", "passage: "]},
                    "rrf": {"k": RRF_K, "top_por_ranque": TOP},
                },
                "reranker": {
                    "modelo": RERANKER_MODELO,
                    "max_length": RERANKER_MAX_LENGTH,
                    "candidatos": TOP,
                },
                "k": K,
            },
            "antes_4c": resumo_4c,
            "depois_4e": resumo_4e,
        },
        "perguntas": perguntas,
    }

    saida = RAIZ / "resultados" / "reranker.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for rotulo, r in [("4c (antes)", resumo_4c), ("4e (depois)", resumo_4e)]:
        print(
            f"{rotulo}: recall@5 = {r['recall_at_5']:.3f}  MRR@5 = {r['mrr_at_5']:.3f}  "
            f"tempo médio = {r['tempo_medio_ms']:.1f} ms"
        )
    print(f"\npares truncados no reranker: {pares_truncados}/{total_pares}")
    print(f"resultados salvos em {saida}")


if __name__ == "__main__":
    main()
