"""Load the source documents (Markdown and PDF) into one common Markdown form."""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

SUPERSEDED_MARKER = re.compile(r"STATUS:\s*SUPERSEDED", re.IGNORECASE)


@dataclass(frozen=True)
class Document:
    source: str  # file name; this is what answers cite
    title: str
    text: str  # Markdown
    superseded: bool


def load_documents(data_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(data_dir.iterdir()):
        if path.suffix == ".md":
            text = path.read_text(encoding="utf-8-sig")
        elif path.suffix == ".pdf":
            text = pdf_to_markdown(path)
        else:
            continue
        docs.append(Document(
            source=path.name,
            title=_title(text, fallback=path.stem),
            text=text,
            superseded=bool(SUPERSEDED_MARKER.search(text)),
        ))
    return docs


def pdf_to_markdown(path: Path) -> str:
    """Rebuild a PDF as Markdown.

    Plain text extraction reads a table column by column and scrambles the rows.
    Instead, ruled tables are extracted cell by cell and written as Markdown tables,
    and the remaining text is turned into headings and paragraphs by font size.
    """
    blocks = []  # (page number, vertical position, markdown)
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            text_area = page
            for table in tables:
                blocks.append((page.page_number, table.bbox[1], _table_to_markdown(table.extract())))
                text_area = text_area.outside_bbox(table.bbox)
            for top, markdown in _lines_to_markdown(text_area.extract_text_lines()):
                blocks.append((page.page_number, top, markdown))
    blocks.sort(key=lambda block: (block[0], block[1]))
    return "\n\n".join(markdown for _, _, markdown in blocks) + "\n"


def _lines_to_markdown(lines: list[dict]) -> list[tuple[float, str]]:
    """Turn text lines into (position, markdown) blocks.

    The most common font size is body text; clearly larger lines are headings.
    Consecutive body lines are joined into one paragraph unless there is a vertical gap.
    """
    if not lines:
        return []
    body_size = Counter(round(line["chars"][0]["size"]) for line in lines).most_common(1)[0][0]

    blocks, paragraph, paragraph_top, previous = [], [], 0.0, None
    for line in lines:
        size = line["chars"][0]["size"]
        heading = "# " if size >= body_size * 1.4 else "## " if size >= body_size * 1.1 else None
        starts_new_paragraph = previous is None or line["top"] - previous["bottom"] > body_size

        if paragraph and (heading or starts_new_paragraph):
            blocks.append((paragraph_top, " ".join(paragraph)))
            paragraph = []
        if heading:
            blocks.append((line["top"], heading + line["text"]))
        else:
            if not paragraph:
                paragraph_top = line["top"]
            paragraph.append(line["text"])
        previous = line
    if paragraph:
        blocks.append((paragraph_top, " ".join(paragraph)))
    return blocks


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    # Wrapped cells contain line breaks ("BDT 6,000 per\nnight"); collapse them to spaces.
    cells = [[" ".join((cell or "").split()) for cell in row] for row in rows]
    header, *body = cells
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback
