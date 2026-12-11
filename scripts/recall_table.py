"""Generates a Markdown table with the recall@5 of each question in each configuration.

Reads all files in results/ and builds a table with one row per question and
one column per configuration.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

ORDER = [
    ("bm25", "3 BM25"),
    ("bm25_stemming", "4a stemming"),
    ("embeddings", "4b embeddings"),
    ("hybrid", "4c hybrid"),
    ("hybrid_chunks", "4d hybrid chunks"),
]


def _truncate(text: str, n: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def main() -> None:
    files = {p.stem: p for p in RESULTS.glob("*.json")}

    columns = [(name, label) for name, label in ORDER if name in files]
    extras = [p.stem for p in sorted(RESULTS.glob("*.json")) if p.stem not in dict(ORDER)]
    columns += [(name, name) for name in extras]

    data = {}
    questions: list[str] = []
    for name, _ in columns:
        obj = json.loads(files[name].read_text(encoding="utf-8"))
        data[name] = {p["question"]: p["recall_at_5"] for p in obj["questions"]}
        if not questions:
            questions = [p["question"] for p in obj["questions"]]

    header = "| Question | " + " | ".join(label for _, label in columns) + " |"
    separator = "|---|" + "---|" * len(columns)
    lines = [header, separator]
    for question in questions:
        cells = [_truncate(question)]
        for name, _ in columns:
            cells.append(f"{data[name].get(question, 0.0):.1f}")
        lines.append("| " + " | ".join(cells) + " |")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
