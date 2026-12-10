"""Gera uma tabela Markdown com o recall@5 de cada pergunta em cada configuração.

Lê todos os arquivos em resultados/ e monta uma tabela com uma linha por
pergunta e uma coluna por configuração.
"""

from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).parent.parent
RESULTADOS = RAIZ / "resultados"

ORDEM = [
    ("bm25", "3 BM25"),
    ("bm25_stemming", "4a stemming"),
    ("embeddings", "4b embeddings"),
    ("hibrida", "4c híbrida"),
    ("hibrida_pedacos", "4d híbrida pedaços"),
]


def _truncar(texto: str, n: int = 60) -> str:
    texto = " ".join(texto.split())
    return texto if len(texto) <= n else texto[: n - 1] + "…"


def main() -> None:
    arquivos = {p.stem: p for p in RESULTADOS.glob("*.json")}

    colunas = [(nome, rotulo) for nome, rotulo in ORDEM if nome in arquivos]
    extras = [p.stem for p in sorted(RESULTADOS.glob("*.json")) if p.stem not in dict(ORDEM)]
    colunas += [(nome, nome) for nome in extras]

    dados = {}
    perguntas: list[str] = []
    for nome, _ in colunas:
        obj = json.loads(arquivos[nome].read_text(encoding="utf-8"))
        dados[nome] = {p["pergunta"]: p["recall_at_5"] for p in obj["perguntas"]}
        if not perguntas:
            perguntas = [p["pergunta"] for p in obj["perguntas"]]

    cabecalho = "| Pergunta | " + " | ".join(rotulo for _, rotulo in colunas) + " |"
    separador = "|---|" + "---|" * len(colunas)
    linhas = [cabecalho, separador]
    for pergunta in perguntas:
        celulas = [_truncar(pergunta)]
        for nome, _ in colunas:
            celulas.append(f"{dados[nome].get(pergunta, 0.0):.1f}")
        linhas.append("| " + " | ".join(celulas) + " |")

    print("\n".join(linhas))


if __name__ == "__main__":
    main()
