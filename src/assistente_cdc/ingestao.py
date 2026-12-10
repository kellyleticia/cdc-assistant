"""Ingestão do Código de Defesa do Consumidor (Lei 8.078/1990).

Lê o arquivo HTML (codificação cp1252), remove o ruído institucional e divide o
texto por artigo, preservando a hierarquia de TÍTULO / CAPÍTULO / SEÇÃO.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag


@dataclass
class Artigo:
    numero: str
    titulo: str
    capitulo: str
    secao: str
    texto: str
    notas: list[str] = field(default_factory=list)
    vetado: bool = False


ARTIGO_RE = re.compile(r"^Art\.\s*(\d+(?:-[A-Z])?)\s*[°º.]?")
HEADER_RE = re.compile(r"^(TÍTULO|CAPÍTULO|SEÇÃO)\s+([IVXLC]+(?:-[A-Z])?)\s*(.*)$")
NOTE_RE = re.compile(r"Inclu[íi]do|Reda[çc][ãa]o|Vide|Vig[êe]ncia")
VIDE_RE = re.compile(r"\(Vide\b[^()]*\)", re.IGNORECASE)


def _normalizar(texto: str) -> str:
    return " ".join(texto.split())


def _extrair_vide(texto: str) -> tuple[str, list[str]]:
    """Separa os marcadores "(Vide ...)" do nome de um cabeçalho."""
    notas = [_normalizar(n) for n in VIDE_RE.findall(texto)]
    limpo = VIDE_RE.sub("", texto)
    return _normalizar(limpo), notas


def _extrair_notas(paragrafo: Tag) -> list[str]:
    """Remove do parágrafo os links de nota e devolve o texto de cada um."""
    notas: list[str] = []
    for a in paragrafo.find_all("a"):
        texto = _normalizar(a.get_text(" ", strip=True))
        if NOTE_RE.search(texto):
            notas.append(texto)
            a.decompose()
    return notas


def _eh_vetado(texto: str) -> bool:
    limpo = texto.strip().strip("().; ").strip()
    return limpo.lower() == "vetado"


def carregar_artigos(caminho: str | Path) -> list[Artigo]:
    html = Path(caminho).read_bytes().decode("cp1252")
    soup = BeautifulSoup(html, "html.parser")

    artigos: list[Artigo] = []
    atual: Artigo | None = None
    titulo = ""
    capitulo = ""
    secao = ""
    notas_titulo: list[str] = []
    notas_capitulo: list[str] = []
    notas_secao: list[str] = []

    paragrafos = soup.find_all("p")
    i = 0
    while i < len(paragrafos):
        p = paragrafos[i]
        texto = _normalizar(p.get_text(" ", strip=True))
        if not texto:
            i += 1
            continue

        if texto.startswith("Brasília,"):
            break

        header = HEADER_RE.match(texto)
        if header:
            if atual is not None:
                atual.vetado = _eh_vetado(atual.texto)
                artigos.append(atual)
                atual = None

            tipo = header.group(1)
            numero = header.group(2)
            nome = header.group(3).strip()

            if not nome:
                j = i + 1
                if j < len(paragrafos):
                    prox = _normalizar(paragrafos[j].get_text(" ", strip=True))
                    if (
                        prox
                        and not ARTIGO_RE.match(prox)
                        and not HEADER_RE.match(prox)
                        and not prox.startswith("Brasília,")
                    ):
                        nome = prox
                        i = j

            nome_limpo, notas_vide = _extrair_vide(nome)
            rotulo = f"{tipo} {numero}"
            nome_completo = f"{rotulo} {nome_limpo}" if nome_limpo else rotulo

            if tipo == "TÍTULO":
                titulo = nome_completo
                notas_titulo = notas_vide
                capitulo = ""
                secao = ""
                notas_capitulo = []
                notas_secao = []
            elif tipo == "CAPÍTULO":
                capitulo = nome_completo
                notas_capitulo = notas_vide
                secao = ""
                notas_secao = []
            else:
                secao = nome_completo
                notas_secao = notas_vide

            i += 1
            continue

        if ARTIGO_RE.match(texto):
            if atual is not None:
                atual.vetado = _eh_vetado(atual.texto)
                artigos.append(atual)
                atual = None

            notas = _extrair_notas(p)
            corpo = _normalizar(p.get_text(" ", strip=True))
            m = ARTIGO_RE.match(corpo)
            numero = m.group(1)
            corpo = corpo[m.end():].strip()

            atual = Artigo(
                numero=numero,
                titulo=titulo,
                capitulo=capitulo,
                secao=secao,
                texto=corpo,
                notas=[*notas_titulo, *notas_capitulo, *notas_secao, *notas],
            )
            i += 1
            continue

        if atual is not None:
            notas = _extrair_notas(p)
            corpo = _normalizar(p.get_text(" ", strip=True))
            atual.notas.extend(notas)
            if corpo:
                atual.texto = f"{atual.texto}\n{corpo}".strip()
        i += 1

    if atual is not None:
        atual.vetado = _eh_vetado(atual.texto)
        artigos.append(atual)

    return artigos
