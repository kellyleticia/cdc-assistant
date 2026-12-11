"""Ingestion of the Consumer Defense Code (Law 8.078/1990).

Reads the HTML file (cp1252 encoding), strips the institutional noise, and
splits the text by article, preserving the TITLE / CHAPTER / SECTION hierarchy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag


@dataclass
class Article:
    number: str
    title: str
    chapter: str
    section: str
    text: str
    notes: list[str] = field(default_factory=list)
    vetoed: bool = False


ARTICLE_RE = re.compile(r"^Art\.\s*(\d+(?:-[A-Z])?)\s*[°º.]?")
HEADER_RE = re.compile(r"^(TÍTULO|CAPÍTULO|SEÇÃO)\s+([IVXLC]+(?:-[A-Z])?)\s*(.*)$")
NOTE_RE = re.compile(r"Inclu[íi]do|Reda[çc][ãa]o|Vide|Vig[êe]ncia")
VIDE_RE = re.compile(r"\(Vide\b[^()]*\)", re.IGNORECASE)


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _extract_vide(text: str) -> tuple[str, list[str]]:
    """Separates the "(Vide ...)" markers from a header's name."""
    notes = [_normalize(n) for n in VIDE_RE.findall(text)]
    clean = VIDE_RE.sub("", text)
    return _normalize(clean), notes


def _extract_notes(paragraph: Tag) -> list[str]:
    """Removes the note links from the paragraph and returns the text of each."""
    notes: list[str] = []
    for a in paragraph.find_all("a"):
        text = _normalize(a.get_text(" ", strip=True))
        if NOTE_RE.search(text):
            notes.append(text)
            a.decompose()
    return notes


def _is_vetoed(text: str) -> bool:
    clean = text.strip().strip("().; ").strip()
    return clean.lower() == "vetado"


def load_articles(path: str | Path) -> list[Article]:
    html = Path(path).read_bytes().decode("cp1252")
    soup = BeautifulSoup(html, "html.parser")

    articles: list[Article] = []
    current: Article | None = None
    title = ""
    chapter = ""
    section = ""
    title_notes: list[str] = []
    chapter_notes: list[str] = []
    section_notes: list[str] = []

    paragraphs = soup.find_all("p")
    i = 0
    while i < len(paragraphs):
        p = paragraphs[i]
        text = _normalize(p.get_text(" ", strip=True))
        if not text:
            i += 1
            continue

        if text.startswith("Brasília,"):
            break

        header = HEADER_RE.match(text)
        if header:
            if current is not None:
                current.vetoed = _is_vetoed(current.text)
                articles.append(current)
                current = None

            type_ = header.group(1)
            number = header.group(2)
            name = header.group(3).strip()

            if not name:
                j = i + 1
                if j < len(paragraphs):
                    next_text = _normalize(paragraphs[j].get_text(" ", strip=True))
                    if (
                        next_text
                        and not ARTICLE_RE.match(next_text)
                        and not HEADER_RE.match(next_text)
                        and not next_text.startswith("Brasília,")
                    ):
                        name = next_text
                        i = j

            clean_name, vide_notes = _extract_vide(name)
            label = f"{type_} {number}"
            full_name = f"{label} {clean_name}" if clean_name else label

            if type_ == "TÍTULO":
                title = full_name
                title_notes = vide_notes
                chapter = ""
                section = ""
                chapter_notes = []
                section_notes = []
            elif type_ == "CAPÍTULO":
                chapter = full_name
                chapter_notes = vide_notes
                section = ""
                section_notes = []
            else:
                section = full_name
                section_notes = vide_notes

            i += 1
            continue

        if ARTICLE_RE.match(text):
            if current is not None:
                current.vetoed = _is_vetoed(current.text)
                articles.append(current)
                current = None

            notes = _extract_notes(p)
            body = _normalize(p.get_text(" ", strip=True))
            m = ARTICLE_RE.match(body)
            number = m.group(1)
            body = body[m.end():].strip()

            current = Article(
                number=number,
                title=title,
                chapter=chapter,
                section=section,
                text=body,
                notes=[*title_notes, *chapter_notes, *section_notes, *notes],
            )
            i += 1
            continue

        if current is not None:
            notes = _extract_notes(p)
            body = _normalize(p.get_text(" ", strip=True))
            current.notes.extend(notes)
            if body:
                current.text = f"{current.text}\n{body}".strip()
        i += 1

    if current is not None:
        current.vetoed = _is_vetoed(current.text)
        articles.append(current)

    return articles
