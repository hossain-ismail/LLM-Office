"""Find the chunks that best match a question.

Pipeline (each stage can be run on its own, for measurement):
    vector  - semantic search with embeddings (Qdrant)
    bm25    - keyword search; exact tokens like ND-1042 score highly
    hybrid  - both lists fused with Reciprocal Rank Fusion (RRF)
    rerank  - hybrid candidates re-scored by a cross-encoder; then current documents
              are placed before superseded ones
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from rag import config
from rag.chunking import Chunk
from rag.indexing import collection_name
from rag.llm import embed_query

if TYPE_CHECKING:  # importing the reranker loads PyTorch; only do it when one is actually created
    from rag.reranker import Reranker

STAGES = ("vector", "bm25", "hybrid", "rerank")
CANDIDATES = 20  # how many results each search contributes to fusion and reranking
RRF_K = 60  # standard RRF constant; dampens the gap between rank 1 and rank 2

# A token is a run of word characters or Bangla characters (the Bangla block includes vowel
# signs, which plain \w does not), optionally joined by - . : so codes and times stay whole:
# "ND-1042", "x-nodi-key", "2.6", "৬:১৫".
_WORD = r"[\wঀ-৿]+"
TOKEN = re.compile(rf"{_WORD}(?:[-.:]{_WORD})*")

# English function words. In a small corpus they are rare enough that BM25 would otherwise
# weight "how do I" almost as heavily as "ND-3005".
STOPWORDS = frozenset("""
a an and are as at be by can could do does did for from has have how i if in is it its me my
of on or our should so than that the their them then there these they this to us was we were
what when where which who why will with would you your
""".split())


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOPWORDS]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # meaning depends on the stage: cosine, BM25, RRF or reranker score


# A pipeline stage reports progress as it goes: it yields one step per finished sub-stage
# ({"id", "ms", "data"}) and returns its result. The web UI animates the steps; everyone else
# runs the stage with run_steps() and just gets the result.
Step = dict
T = TypeVar("T")


def run_steps(steps: Generator[Step, None, T]) -> T:
    """Run a step-reporting stage to the end, ignoring the steps, and return its result."""
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


def step(step_id: str, started: float, **data) -> Step:
    return {"id": step_id, "ms": round((time.perf_counter() - started) * 1000), "data": data}


def summarize(results: list[SearchResult], n: int = 3) -> list[dict]:
    """The top results in a few fields, small enough to send to the browser."""
    return [{"source": r.chunk.source, "section": r.chunk.section, "score": round(r.score, 4),
             "superseded": r.chunk.superseded} for r in results[:n]]


def prefer_current(results: list[SearchResult]) -> list[SearchResult]:
    """Move chunks from current documents ahead of superseded ones, keeping order otherwise.

    Relevance models cannot tell old from new: the outdated "15 days" chunk matches a leave
    question as well as the current one. Superseded chunks stay in the results, so the answer
    can still mention that the old rule was replaced; they just never come first.
    """
    return sorted(results, key=lambda r: r.chunk.superseded)  # stable: False (current) sorts first


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge ranked lists of ids. Each list gives an id 1 / (k + rank); ids found by several
    lists add up. Only ranks are used, so differently scaled scores never need comparing."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class Retriever:
    def __init__(self, store: QdrantClient, embed_model: str = config.EMBED_MODEL, reranker: Reranker | None = None):
        self.store = store
        self.embed_model = embed_model
        self.collection = collection_name(embed_model)
        self.reranker = reranker
        # The vector collection is the single source of truth for which chunks exist;
        # the BM25 index is rebuilt from it in memory (milliseconds for this corpus).
        points, _ = store.scroll(self.collection, limit=100_000, with_payload=True)
        self.chunks = {point.payload["chunk_id"]: Chunk(**point.payload) for point in points}
        self._bm25_ids = list(self.chunks)
        self._bm25 = BM25Okapi([tokenize(self.chunks[cid].indexed_text) for cid in self._bm25_ids])

    def search(self, question: str, k: int = 5, stage: str = "rerank") -> list[SearchResult]:
        if stage == "vector":
            return self.vector_search(question, k)
        if stage == "bm25":
            return self.keyword_search(question, k)
        if stage == "hybrid":
            return self.hybrid_search(question)[:k]
        if stage == "rerank":
            return run_steps(self.search_steps(question, k))
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")

    def search_steps(self, question: str, k: int = 5) -> Generator[Step, None, list[SearchResult]]:
        """The full pipeline (the "rerank" stage), reporting each sub-stage with its timing and top results."""
        started, usage = time.perf_counter(), {}
        vector = embed_query(question, self.embed_model, usage=usage)
        yield step("embed", started, model=self.embed_model, dims=len(vector), preview=[round(v, 3) for v in vector[:5]],
                   tokens=usage.get("prompt_tokens", 0), pieces=self.reranker.tokenize(question),
                   vector=[round(v, 4) for v in vector])

        started = time.perf_counter()
        by_meaning = self._nearest(vector, CANDIDATES)
        yield step("vector", started, count=len(by_meaning), top=summarize(by_meaning))

        started = time.perf_counter()
        by_keyword = self.keyword_search(question, CANDIDATES)
        yield step("bm25", started, tokens=tokenize(question), count=len(by_keyword), top=summarize(by_keyword))

        started = time.perf_counter()
        fused = self._fuse(by_meaning, by_keyword)
        in_both = {r.chunk.chunk_id for r in by_meaning} & {r.chunk.chunk_id for r in by_keyword}
        # Each fused result's place in the two lists, so the UI can show the RRF sum with real numbers.
        vector_rank = {r.chunk.chunk_id: rank for rank, r in enumerate(by_meaning, start=1)}
        bm25_rank = {r.chunk.chunk_id: rank for rank, r in enumerate(by_keyword, start=1)}
        yield step("rrf", started, count=len(fused), in_both=len(in_both), k=RRF_K, top=[
            {**item, "vector_rank": vector_rank.get(r.chunk.chunk_id), "bm25_rank": bm25_rank.get(r.chunk.chunk_id)}
            for item, r in zip(summarize(fused), fused)])

        started = time.perf_counter()
        reranked = self.rerank(question, fused)[:k]
        fused_rank = {r.chunk.chunk_id: rank for rank, r in enumerate(fused, start=1)}
        pair_tokens = self.reranker.count_tokens(question, [r.chunk.indexed_text for r in fused[:CANDIDATES]])
        yield step("rerank", started, candidates=len(pair_tokens), tokens=sum(pair_tokens),
                   truncated=sum(n > self.reranker.max_length for n in pair_tokens), max_tokens=self.reranker.max_length, top=[
            {**item, "from_rank": fused_rank[r.chunk.chunk_id]} for item, r in zip(summarize(reranked, k), reranked)])

        started = time.perf_counter()
        final = prefer_current(reranked)
        yield step("current", started, moved_down=sum(r.chunk.superseded for r in final), top=summarize(final, k))
        return final

    def vector_search(self, question: str, k: int) -> list[SearchResult]:
        return self._nearest(embed_query(question, self.embed_model), k)

    def _nearest(self, vector: list[float], k: int) -> list[SearchResult]:
        hits = self.store.query_points(self.collection, query=vector, limit=k).points
        return [SearchResult(self.chunks[hit.payload["chunk_id"]], hit.score) for hit in hits]

    def keyword_search(self, question: str, k: int) -> list[SearchResult]:
        scores = self._bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self._bm25_ids, scores), key=lambda pair: pair[1], reverse=True)
        # A chunk sharing no word with the question gets 0 and is not a keyword match at all.
        return [SearchResult(self.chunks[cid], float(score)) for cid, score in ranked[:k] if score > 0]

    def hybrid_search(self, question: str) -> list[SearchResult]:
        return self._fuse(self.vector_search(question, CANDIDATES), self.keyword_search(question, CANDIDATES))

    def _fuse(self, *result_lists: list[SearchResult]) -> list[SearchResult]:
        rankings = [[r.chunk.chunk_id for r in results] for results in result_lists]
        return [SearchResult(self.chunks[cid], score) for cid, score in reciprocal_rank_fusion(rankings)]

    def rerank(self, question: str, candidates: list[SearchResult]) -> list[SearchResult]:
        if self.reranker is None:
            raise RuntimeError("Retriever was created without a reranker")
        candidates = candidates[:CANDIDATES]
        scores = self.reranker.score(question, [r.chunk.indexed_text for r in candidates])
        rescored = [SearchResult(r.chunk, score) for r, score in zip(candidates, scores)]
        return sorted(rescored, key=lambda r: r.score, reverse=True)
