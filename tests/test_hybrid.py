from dataclasses import asdict

import pytest
from qdrant_client import QdrantClient, models

from rag.chunking import Chunk
from rag.indexing import collection_name
from rag.retrieval import Retriever, SearchResult, prefer_current, reciprocal_rank_fusion, tokenize


def test_tokenizer_keeps_codes_headers_and_times_whole():
    assert tokenize("Error ND-1042, use X-Nodi-Key (SEC-EXC) in release 2.6.") == [
        "error", "nd-1042", "use", "x-nodi-key", "sec-exc", "release", "2.6",
    ]


def test_tokenizer_keeps_bangla_words_whole():
    # Plain \w would split these at vowel signs: "ফেরার" -> "ফ", "র", "র".
    assert tokenize("ফেরার বাস সন্ধ্যা ৬:১৫ মিনিটে।") == ["ফেরার", "বাস", "সন্ধ্যা", "৬:১৫", "মিনিটে"]


def test_tokenizer_drops_english_stopwords():
    assert tokenize("How do I fix error ND-3005?") == ["fix", "error", "nd-3005"]


def test_rrf_rewards_items_found_by_both_lists():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)  # rank 2 in the first list, rank 1 in the second
    assert fused["a"] == pytest.approx(1 / 61)
    assert max(fused, key=fused.get) == "b"


def make_chunk(cid: str, source: str, text: str, superseded: bool = False) -> Chunk:
    return Chunk(chunk_id=cid, source=source, title=source, section="", text=text, superseded=superseded)


def test_prefer_current_moves_superseded_chunks_last_but_keeps_them():
    old = SearchResult(make_chunk("old#1", "old.md", "15 days", superseded=True), 0.9)
    new_a = SearchResult(make_chunk("new#3", "new.md", "18 days"), 0.8)
    new_b = SearchResult(make_chunk("new#4", "new.md", "carry forward"), 0.7)

    assert prefer_current([old, new_a, new_b]) == [new_a, new_b, old]


@pytest.fixture
def retriever():
    """A Retriever over three hand-made chunks with dummy vectors (no Ollama needed for BM25)."""
    chunks = [
        make_chunk("codes#0", "codes.md", "ND-1042 rate limit exceeded. ND-3005 SSO assertion failed."),
        make_chunk("faq#0", "faq.md", "How do I get a refund? Do you support SSO? How do I try it?"),
        make_chunk("hr#0", "hr.md", "Annual leave is 18 days per year."),
    ]
    store = QdrantClient(":memory:")
    name = collection_name("dummy")
    store.create_collection(name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    store.upsert(name, points=[
        models.PointStruct(id=i, vector=[1.0, float(i)], payload=asdict(chunk)) for i, chunk in enumerate(chunks)
    ])
    return Retriever(store, embed_model="dummy")


def test_keyword_search_finds_exact_code(retriever):
    results = retriever.keyword_search("What does error ND-1042 mean?", k=5)
    assert results[0].chunk.source == "codes.md"


def test_keyword_search_skips_chunks_with_no_shared_words(retriever):
    results = retriever.keyword_search("annual leave", k=5)
    assert [r.chunk.source for r in results] == ["hr.md"]


def test_rerank_stage_requires_a_reranker(retriever):
    with pytest.raises(RuntimeError):
        retriever.rerank("anything", [])
