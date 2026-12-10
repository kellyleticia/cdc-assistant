"""Avalia o baseline BM25 (recall@5 e MRR@5) e grava resultados/bm25.json."""

from __future__ import annotations

import json
from pathlib import Path

from assistente_cdc.avaliacao import carregar_avaliacao
from assistente_cdc.busca import BM25
from assistente_cdc.ingestao import carregar_artigos
from assistente_cdc.metricas import media, mrr_at_k, recall_at_k

K = 5
RAIZ = Path(__file__).parent.parent


def main() -> None:
    artigos = carregar_artigos(RAIZ / "data" / "cdc.html")
    avaliacao = carregar_avaliacao(RAIZ / "data" / "avaliacao.jsonl")

    bm25 = BM25()
    bm25.fit([(a.numero, a.texto) for a in artigos if not a.vetado])

    perguntas: list[dict] = []
    por_tipo: dict[str, list[tuple[list[str], list[str]]]] = {}
    for p in avaliacao:
        if not p.artigos:
            continue
        recuperados = bm25.buscar(p.pergunta, k=K)
        recall = recall_at_k(p.artigos, recuperados, K)
        mrr = mrr_at_k(p.artigos, recuperados, K)
        perguntas.append(
            {
                "pergunta": p.pergunta,
                "tipo": p.tipo,
                "esperados": p.artigos,
                "recuperados": recuperados,
                f"recall_at_{K}": recall,
                f"mrr_at_{K}": mrr,
            }
        )
        por_tipo.setdefault(p.tipo, []).append((p.artigos, recuperados))

    com_resposta = [par for lista in por_tipo.values() for par in lista]

    resumo = {
        "config": {"k1": 1.5, "b": 0.75, "k": K},
        "total": media(com_resposta, K),
        "simples": media(por_tipo.get("simples", []), K),
        "multi": media(por_tipo.get("multi", []), K),
    }
    resultado = {"resumo": resumo, "perguntas": perguntas}

    saida = RAIZ / "resultados" / "bm25.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"recall@{K} / MRR@{K}")
    for chave in ["total", "simples", "multi"]:
        r = resumo[chave]
        print(f"{chave:>8} (n={r['n']:>2}): recall@{K} = {r[f'recall_at_{K}']:.3f}  MRR@{K} = {r[f'mrr_at_{K}']:.3f}")

    print(f"\nresultados salvos em {saida}")


if __name__ == "__main__":
    main()
