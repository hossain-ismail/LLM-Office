"""Build the search indexes from chunks. M2: vector index in Qdrant (local mode)."""
import re
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient, models

from rag import config
from rag.chunking import Chunk
from rag.llm import embed_documents

QDRANT_DIR = config.STORAGE_DIR / "qdrant"


def open_store(path: Path = QDRANT_DIR) -> QdrantClient:
    """Open the on-disk Qdrant store. Local mode allows one process at a time."""
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def collection_name(embed_model: str) -> str:
    # One collection per embedding model: vectors from different models are not comparable.
    return re.sub(r"[^A-Za-z0-9_]", "_", embed_model)


def build_vector_index(store: QdrantClient, chunks: list[Chunk], embed_model: str = config.EMBED_MODEL) -> None:
    """Embed every chunk and (re)create the model's collection from scratch."""
    vectors = embed_documents([chunk.indexed_text for chunk in chunks], embed_model)
    name = collection_name(embed_model)
    if store.collection_exists(name):
        store.delete_collection(name)
    store.create_collection(
        name, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
    )
    store.upsert(name, points=[
        models.PointStruct(id=i, vector=vector, payload=asdict(chunk))
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ])
