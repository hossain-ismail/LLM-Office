"""Retrieval quality on the in-scope eval questions, stage by stage.

Hit@1 / Hit@k: is a correct source document ranked first / anywhere in the top k?
MRR (mean reciprocal rank): 1 if the first correct chunk is rank 1, 1/2 if rank 2, ... 0 if absent.
Per-type numbers and the questions not ranked first are shown for the last stage.

Run from the project root:
    .venv/bin/python -m scripts.eval_retrieval                      # all stages
    .venv/bin/python -m scripts.eval_retrieval --stages vector bm25 # no reranker needed
"""
import argparse
import time
from collections import defaultdict

from rag import config
from rag.evaluation import first_hit_rank, load_questions
from rag.indexing import open_store
from rag.parsing import load_documents
from rag.retrieval import STAGES, Retriever

TARGET = 0.90  # brief: correct source in the top 5 for at least 90% of in-scope questions


def summarize(ranks: list[int | None]) -> str:
    n = len(ranks)
    hit1 = sum(r == 1 for r in ranks)
    hitk = sum(r is not None for r in ranks)
    mrr = sum(1 / r for r in ranks if r) / n
    return f"{hit1:>3}/{n:<3} {hitk:>3}/{n:<3} {mrr:>5.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    args = parser.parse_args()

    reranker = None
    if "rerank" in args.stages:
        from rag.reranker import Reranker
        reranker = Reranker()
    retriever = Retriever(open_store(), reranker=reranker)
    superseded = {doc.source for doc in load_documents(config.DATA_DIR) if doc.superseded}
    questions = [q for q in load_questions() if q.in_scope]

    print(f"Retrieval @ top {args.k} on {len(questions)} in-scope questions\n")
    print(f"  {'stage':<8} {'Hit@1':>7} {f'Hit@{args.k}':>7} {'MRR':>5}  ms/query")
    for stage in args.stages:
        started = time.perf_counter()
        results = []
        for q in questions:
            retrieved = [r.chunk.source for r in retriever.search(q.question, args.k, stage)]
            results.append((q, first_hit_rank(q.sources, retrieved, superseded), retrieved))
        ms = (time.perf_counter() - started) * 1000 / len(questions)
        print(f"  {stage:<8} {summarize([rank for _, rank, _ in results])}  {ms:>6.0f}")

    hit_rate = sum(rank is not None for _, rank, _ in results) / len(results)
    print(f"\nLast stage '{stage}': Hit@{args.k} = {hit_rate:.0%}  (target {TARGET:.0%}: "
          f"{'PASS' if hit_rate >= TARGET else 'FAIL'})\n")

    by_type = defaultdict(list)
    for q, rank, _ in results:
        by_type[q.type].append(rank)
    print(f"  {'type':<17} {'Hit@1':>7} {f'Hit@{args.k}':>7} {'MRR':>5}")
    for qtype, ranks in by_type.items():
        print(f"  {qtype:<17} {summarize(ranks)}")

    for q, rank, retrieved in results:
        if rank != 1:
            status = f"rank {rank}" if rank else "MISS"
            print(f"\n{status}: {q.id} [{q.type}] {q.question}\n  expected: {', '.join(q.sources)}"
                  f"\n  got:      {', '.join(retrieved)}")


if __name__ == "__main__":
    main()
