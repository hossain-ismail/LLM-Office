"""Thin wrapper around the local Ollama server. Chat functions are added in M4."""
from ollama import Client

from rag import config

client = Client(host=config.OLLAMA_HOST)

# Some embedding models are trained with task prefixes and lose quality without them.
# bge-m3 uses none. Keys are model names without the ":tag" part.
QUERY_PREFIX = {"nomic-embed-text": "search_query: "}
DOCUMENT_PREFIX = {"nomic-embed-text": "search_document: "}


def embed_documents(texts: list[str], model: str = config.EMBED_MODEL) -> list[list[float]]:
    prefix = DOCUMENT_PREFIX.get(model.split(":")[0], "")
    return client.embed(model=model, input=[prefix + text for text in texts]).embeddings


def embed_query(text: str, model: str = config.EMBED_MODEL) -> list[float]:
    prefix = QUERY_PREFIX.get(model.split(":")[0], "")
    return client.embed(model=model, input=prefix + text).embeddings[0]
