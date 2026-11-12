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
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
            return prefer_current(self.rerank(question, self.hybrid_search(question))[:k])
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")

    def vector_search(self, question: str, k: int) -> list[SearchResult]:
        hits = self.store.query_points(self.collection, query=embed_query(question, self.embed_model), limit=k).points
        return [SearchResult(self.chunks[hit.payload["chunk_id"]], hit.score) for hit in hits]

    def keyword_search(self, question: str, k: int) -> list[SearchResult]:
        scores = self._bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self._bm25_ids, scores), key=lambda pair: pair[1], reverse=True)
        # A chunk sharing no word with the question gets 0 and is not a keyword match at all.
        return [SearchResult(self.chunks[cid], float(score)) for cid, score in ranked[:k] if score > 0]

    def hybrid_search(self, question: str) -> list[SearchResult]:
        rankings = [
            [r.chunk.chunk_id for r in self.vector_search(question, CANDIDATES)],
            [r.chunk.chunk_id for r in self.keyword_search(question, CANDIDATES)],
        ]
        return [SearchResult(self.chunks[cid], score) for cid, score in reciprocal_rank_fusion(rankings)]

    def rerank(self, question: str, candidates: list[SearchResult]) -> list[SearchResult]:
        if self.reranker is None:
            raise RuntimeError("Retriever was created without a reranker")
        candidates = candidates[:CANDIDATES]
        scores = self.reranker.score(question, [r.chunk.indexed_text for r in candidates])
        rescored = [SearchResult(r.chunk, score) for r, score in zip(candidates, scores)]
        return sorted(rescored, key=lambda r: r.score, reverse=True)
