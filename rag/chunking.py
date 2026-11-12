"""Split documents into section-sized chunks, each labelled with where it came from."""
import re
from collections.abc import Iterator
from dataclasses import dataclass

from rag.parsing import Document

HEADING = re.compile(r"^(#{1,3})\s+(.*)$")
MAX_CHARS = 1500  # roughly 400 tokens; longer sections are split at blank lines


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    title: str
    section: str  # heading path, e.g. "3. Leave > Carry forward"; "" for text before the first heading
    text: str
    superseded: bool

    @property
    def context_line(self) -> str:
        status = " [SUPERSEDED - outdated, kept for record only]" if self.superseded else ""
        where = f" > {self.section}" if self.section else ""
        return f"[{self.source}] {self.title}{status}{where}"

    @property
    def indexed_text(self) -> str:
        """What gets embedded and keyword-indexed: the context line plus the body."""
        return f"{self.context_line}\n{self.text}"


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc)]


def chunk_document(doc: Document) -> list[Chunk]:
    chunks = []
    for path, body in _sections(doc.text):
        for piece in _split_long(body):
            if not piece:
                continue
            chunks.append(Chunk(
                chunk_id=f"{doc.source}#{len(chunks)}",
                source=doc.source,
                title=doc.title,
                section=" > ".join(path),
                text=piece,
                superseded=doc.superseded,
            ))
    return chunks


def _sections(markdown: str) -> Iterator[tuple[list[str], str]]:
    """Yield (heading path, body) per section. Heading lines are not part of the body;
    they live in the chunk's context line instead. The '#' title resets the path."""
    path: list[str] = []
    body: list[str] = []
    for line in markdown.splitlines():
        match = HEADING.match(line)
        if match is None:
            body.append(line)
            continue
        yield path, "\n".join(body).strip()
        level, title = len(match.group(1)), match.group(2).strip()
        path = path[: level - 2] + [title] if level > 1 else []
        body = []
    yield path, "\n".join(body).strip()


def _split_long(text: str) -> list[str]:
    """Keep a section whole unless it exceeds MAX_CHARS, then pack whole paragraphs.

    Splitting only at blank lines means a Markdown table is never cut in half.
    A single paragraph longer than MAX_CHARS is kept as one oversized chunk.
    """
    if len(text) <= MAX_CHARS:
        return [text]
    pieces, current = [], ""
    for paragraph in text.split("\n\n"):
        if current and len(current) + len(paragraph) > MAX_CHARS:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    pieces.append(current)
    return pieces
