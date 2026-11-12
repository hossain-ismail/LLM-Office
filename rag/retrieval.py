"""Find the chunks that best match a question. M2: vector (semantic) search."""
from dataclasses import dataclass

from qdrant_client import QdrantClient

from rag import config
from rag.chunking import Chunk
from rag.indexing import collection_name
from rag.llm import embed_query


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def vector_search(
    store: QdrantClient, question: str, k: int = 5, embed_model: str = config.EMBED_MODEL
) -> list[SearchResult]:
    """Embed the question with the same model as the chunks and return the k nearest (cosine)."""
    hits = store.query_points(collection_name(embed_model), query=embed_query(question, embed_model), limit=k).points
    return [SearchResult(chunk=Chunk(**hit.payload), score=hit.score) for hit in hits]
