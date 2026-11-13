"""Thin wrapper around the local Ollama server: chat generation and embeddings."""
import functools
from collections.abc import Iterator
from dataclasses import dataclass

from ollama import Client

from rag import config

client = Client(host=config.OLLAMA_HOST)

# temperature 0: always pick the most likely next token, so answers are repeatable for evaluation.
# num_ctx: the context window; Ollama's default may be smaller than our prompt needs.
# presence_penalty 0: some models ship with a penalty for reusing tokens (qwen3.5: 1.5). In RAG the
# answer should repeat the documents' exact words; with the penalty qwen3.5 turned "Sunday" into "Monday".
CHAT_OPTIONS = {"temperature": 0, "num_ctx": config.NUM_CTX, "presence_penalty": 0}


@functools.cache
def _think(model: str) -> bool | None:
    """Hybrid models (e.g. qwen3.5) reason in hidden text before answering unless told not to.
    We turn that off: answers come from the retrieved documents, and thinking adds seconds of
    latency. Models without a thinking mode get None (parameter not sent)."""
    return False if "thinking" in (client.show(model).capabilities or []) else None


def chat(messages: list[dict], model: str = config.LLM_MODEL, format: dict | None = None) -> str:
    """format: optional JSON schema; Ollama then constrains generation to JSON matching it."""
    response = client.chat(model=model, messages=messages, options=CHAT_OPTIONS, format=format, think=_think(model))
    return response.message.content


@dataclass(frozen=True)
class ToolCall:
    """The model's request to run one of our tools (see rag/tools.py)."""
    name: str
    arguments: dict


def chat_stream(messages: list[dict], model: str = config.LLM_MODEL, tools: list[dict] | None = None
                ) -> Iterator[str | ToolCall]:
    """Yield the answer piece by piece as the model generates it. If tools are offered, the model
    may request one instead of answering; that request is yielded as a ToolCall."""
    for part in client.chat(model=model, messages=messages, options=CHAT_OPTIONS, stream=True, tools=tools,
                            think=_think(model)):
        if part.message.content:
            yield part.message.content
        for call in part.message.tool_calls or []:
            yield ToolCall(call.function.name, dict(call.function.arguments))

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
