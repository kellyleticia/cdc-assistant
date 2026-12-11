"""Splitting of long articles into chunks, repeating the caput in each one."""

from __future__ import annotations


def split_into_chunks(text: str) -> list[str]:
    """Splits the text by paragraph/clause and repeats the caput in each chunk.

    The first paragraph is the caput. Each subsequent paragraph/clause becomes
    a chunk made of "caput + segment", so that no chunk loses the context of
    the article's opening clause.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return []
    caput = lines[0]
    if len(lines) == 1:
        return [caput]
    return [caput, *(f"{caput}\n{line}" for line in lines[1:])]
