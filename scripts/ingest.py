"""Parse and chunk every document, then build the search index.

Run from the project root:
    .venv/bin/python -m scripts.ingest                 # build the index
    .venv/bin/python -m scripts.ingest --show          # also print every chunk (M1 visual check)
    .venv/bin/python -m scripts.ingest --embed-model nomic-embed-text
"""
import argparse
import time

from rag import config
from rag.chunking import chunk_documents
from rag.indexing import QDRANT_DIR, build_vector_index, collection_name, open_store
from rag.parsing import load_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true", help="print every chunk")
    parser.add_argument("--embed-model", default=config.EMBED_MODEL)
    args = parser.parse_args()

    docs = load_documents(config.DATA_DIR)
    chunks = chunk_documents(docs)
    if args.show:
        for chunk in chunks:
            print("=" * 80)
            print(f"{chunk.chunk_id}  ({len(chunk.text)} chars)")
            print("-" * 80)
            print(chunk.indexed_text)
        print("=" * 80)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")

    started = time.perf_counter()
    build_vector_index(open_store(), chunks, args.embed_model)
    print(f"Embedded with {args.embed_model} into collection '{collection_name(args.embed_model)}' "
          f"at {QDRANT_DIR} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
