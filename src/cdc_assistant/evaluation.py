"""Loading of the evaluation set (data/evaluation.jsonl)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Question:
    question: str
    articles: list[str]
    type: str


def load_evaluation(path: str | Path) -> list[Question]:
    items: list[Question] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                Question(
                    question=obj["question"],
                    articles=obj["articles"],
                    type=obj["type"],
                )
            )
    return items
