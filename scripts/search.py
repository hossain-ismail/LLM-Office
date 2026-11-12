"""Show the top chunks for a question.

Run from the project root:  .venv/bin/python -m scripts.search "What does error ND-1042 mean?"
"""
import argparse

from rag import config
from rag.indexing import open_store
from rag.retrieval import vector_search


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--embed-model", default=config.EMBED_MODEL)
    args = parser.parse_args()

    for rank, result in enumerate(vector_search(open_store(), args.question, args.k, args.embed_model), start=1):
        chunk = result.chunk
        preview = " ".join(chunk.text.split())[:90]
        print(f"{rank}. {result.score:.3f}  {chunk.source} > {chunk.section or '(intro)'}\n     {preview}")


if __name__ == "__main__":
    main()
