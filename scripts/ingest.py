"""M1: parse and chunk every document, then print the chunks for a visual check.

Run from the project root:  .venv/bin/python -m scripts.ingest
"""
from rag.chunking import chunk_documents
from rag.config import DATA_DIR
from rag.parsing import load_documents


def main() -> None:
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs)
    for chunk in chunks:
        print("=" * 80)
        print(f"{chunk.chunk_id}  ({len(chunk.text)} chars)")
        print("-" * 80)
        print(chunk.indexed_text)
    print("=" * 80)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")


if __name__ == "__main__":
    main()
