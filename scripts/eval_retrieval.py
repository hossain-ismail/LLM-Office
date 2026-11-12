"""Retrieval quality on the in-scope eval questions.

Hit@1 / Hit@k: is a correct source document ranked first / anywhere in the top k?
MRR (mean reciprocal rank): 1 if the first correct chunk is rank 1, 1/2 if rank 2, ... 0 if absent.

Run from the project root:  .venv/bin/python -m scripts.eval_retrieval [--embed-model nomic-embed-text]
"""
import argparse
from collections import defaultdict

from rag import config
from rag.evaluation import first_hit_rank, load_questions
from rag.indexing import open_store
from rag.parsing import load_documents
from rag.retrieval import vector_search

TARGET = 0.90  # brief: correct source in the top 5 for at least 90% of in-scope questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--embed-model", default=config.EMBED_MODEL)
    args = parser.parse_args()

    store = open_store()
    superseded = {doc.source for doc in load_documents(config.DATA_DIR) if doc.superseded}
    questions = [q for q in load_questions() if q.in_scope]

    ranks_by_type = defaultdict(list)
    weak = []  # questions where the right document is not ranked first
    for q in questions:
        retrieved = [r.chunk.source for r in vector_search(store, q.question, args.k, args.embed_model)]
        rank = first_hit_rank(q.sources, retrieved, superseded)
        ranks_by_type[q.type].append(rank)
        if rank != 1:
            weak.append((q, rank, retrieved))

    print(f"Retrieval @ top {args.k}  ({args.embed_model}, vector search)\n")
    print(f"  {'type':<17} {'Hit@1':>6} {f'Hit@{args.k}':>6} {'MRR':>6}")
    for qtype, ranks in [*ranks_by_type.items(), ("OVERALL", [r for rs in ranks_by_type.values() for r in rs])]:
        hit1 = sum(r == 1 for r in ranks)
        hitk = sum(r is not None for r in ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"  {qtype:<17} {hit1:>3}/{len(ranks):<2} {hitk:>3}/{len(ranks):<2} {mrr:>6.2f}")

    hit_rate = hitk / len(ranks)
    print(f"\nHit@{args.k} = {hit_rate:.0%}  (target {TARGET:.0%}: {'PASS' if hit_rate >= TARGET else 'FAIL'})")
    for q, rank, retrieved in weak:
        status = f"rank {rank}" if rank else "MISS"
        print(f"\n{status}: {q.id} [{q.type}] {q.question}\n  expected: {', '.join(q.sources)}\n  got:      {', '.join(retrieved)}")


if __name__ == "__main__":
    main()
