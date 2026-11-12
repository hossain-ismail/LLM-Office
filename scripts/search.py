"""Show the top chunks for a question at a given retrieval stage.

Run from the project root:
    .venv/bin/python -m scripts.search "What does error ND-1042 mean?"
    .venv/bin/python -m scripts.search "What does error ND-1042 mean?" --stage bm25
"""
import argparse

from rag.indexing import open_store
from rag.retrieval import STAGES, Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--stage", choices=STAGES, default="rerank")
    args = parser.parse_args()

    reranker = None
    if args.stage == "rerank":
        from rag.reranker import Reranker
        reranker = Reranker()
    retriever = Retriever(open_store(), reranker=reranker)

    for rank, result in enumerate(retriever.search(args.question, args.k, args.stage), start=1):
        chunk = result.chunk
        preview = " ".join(chunk.text.split())[:90]
        print(f"{rank}. {result.score:.3f}  {chunk.source} > {chunk.section or '(intro)'}\n     {preview}")


if __name__ == "__main__":
    main()
