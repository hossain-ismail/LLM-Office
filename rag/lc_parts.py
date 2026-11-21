"""The LangChain building blocks of the chatbot, one small piece per job.

    ChatOllama / OllamaEmbeddings   the models (langchain-ollama)
    ChatPromptTemplate              prompts with {variables} and a slot for the chat history
    StrOutputParser                 turns the model's message into plain text
    BaseRetriever (two subclasses)  vector search (Qdrant) and keyword search (BM25)
    EnsembleRetriever               merges the two result lists with Reciprocal Rank Fusion
    BaseDocumentCompressor          the cross-encoder reranker
    @tool                           the expense-approval tool the model may call
    InMemoryChatMessageHistory      the conversation memory
    BaseCallbackHandler             watches every run, so the web UI can show what LangChain did

Everything is combined with the pipe operator (LCEL):  prompt | model | parser.
"""
from __future__ import annotations

import functools
import time
from dataclasses import asdict
from typing import Any
from uuid import UUID

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel, Field

from rag import config, llm
from rag.chat import MAX_TURNS, ChatSession
from rag.chunking import Chunk
from rag.prompts import (DOCUMENTS_REMINDER, REWRITE_PROMPT, REWRITE_USER_TEMPLATE, SYSTEM_PROMPT)
from rag.retrieval import CANDIDATES, RRF_K, SearchResult, tokenize
from rag.tools import TOOLS, run_tool

# --- Models ---


def make_chat_model(model: str = config.LLM_MODEL) -> ChatOllama:
    """The same local model as before, behind LangChain's chat-model interface."""
    return ChatOllama(model=model, base_url=config.OLLAMA_HOST, reasoning=llm._think(model))


def with_options(chat_model):
    """Send our sampling options with every call (temperature 0, context size, no presence penalty)."""
    return chat_model.bind(options=llm.CHAT_OPTIONS)


class MemoEmbeddings(Embeddings):
    """OllamaEmbeddings that remembers the last questions it embedded. The pipeline embeds the
    question once to show the vector, and the retriever asks for the same vector a moment later:
    the second ask is answered from memory instead of calling the model again."""

    def __init__(self, inner: Embeddings, query_prefix: str = ""):
        self.inner, self.prefix = inner, query_prefix
        self._query = functools.lru_cache(maxsize=64)(lambda text: tuple(inner.embed_query(query_prefix + text)))

    def embed_query(self, text: str) -> list[float]:
        return list(self._query(text))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)


def make_embeddings(model: str = config.EMBED_MODEL) -> MemoEmbeddings:
    prefix = llm.QUERY_PREFIX.get(model.split(":")[0], "")
    return MemoEmbeddings(OllamaEmbeddings(model=model, base_url=config.OLLAMA_HOST), prefix)


# --- Prompts ---

# SystemMessage objects (not template strings), because the rules contain { } that a template would read as variables.
REWRITE_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [SystemMessage(REWRITE_PROMPT), ("human", REWRITE_USER_TEMPLATE)])

ANSWER_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    SystemMessage(SYSTEM_PROMPT),
    MessagesPlaceholder("history"),  # the last 6 turns, from InMemoryChatMessageHistory
    ("human", "{documents}\n\n{reminder}\n\n{question_block}"),
    MessagesPlaceholder("tool_messages", optional=True),  # the tool call and its result, when there was one
])
ANSWER_CONSTANTS = {"reminder": DOCUMENTS_REMINDER}

parser = StrOutputParser()


def rewrite_chain(chat_model):
    """prompt | model | parser: a question plus the conversation in, a standalone question out."""
    return REWRITE_PROMPT_TEMPLATE | with_options(chat_model) | parser


def answer_chain(chat_model):
    return ANSWER_PROMPT_TEMPLATE | with_options(chat_model) | parser


# --- Retrievers ---


def to_document(chunk: Chunk, score: float) -> Document:
    return Document(page_content=chunk.indexed_text, metadata={**asdict(chunk), "score": score})


def to_result(document: Document, chunks: dict[str, Chunk]) -> SearchResult:
    return SearchResult(chunks[document.metadata["chunk_id"]], document.metadata["score"])


class QdrantChunkRetriever(BaseRetriever):
    """Vector search: question -> embedding -> the nearest chunks in Qdrant."""
    store: Any
    collection: str
    embeddings: Any
    chunks: dict
    k: int = CANDIDATES

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        vector = self.embeddings.embed_query(query)
        hits = self.store.query_points(self.collection, query=vector, limit=self.k).points
        return [to_document(self.chunks[hit.payload["chunk_id"]], hit.score) for hit in hits]


class BM25ChunkRetriever(BaseRetriever):
    """Keyword search: chunks that contain the question's words, rare words counting most."""
    bm25: Any
    chunk_ids: list
    chunks: dict
    k: int = CANDIDATES

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda pair: pair[1], reverse=True)
        # A chunk sharing no word with the question scores 0 and is not a keyword match at all.
        return [to_document(self.chunks[cid], float(score)) for cid, score in ranked[: self.k] if score > 0]


def make_ensemble(vector: BaseRetriever, keyword: BaseRetriever) -> EnsembleRetriever:
    """Both lists merged by Reciprocal Rank Fusion: each list gives a chunk weight / (c + rank)."""
    return EnsembleRetriever(retrievers=[vector, keyword], weights=[1, 1], c=RRF_K, id_key="chunk_id")


class CrossEncoderReranker(BaseDocumentCompressor):
    """Re-scores candidate chunks with the cross-encoder, which reads the question and a chunk together."""
    reranker: Any
    top_n: int = 5

    def compress_documents(self, documents, query: str, callbacks=None) -> list[Document]:
        documents = list(documents)[:CANDIDATES]
        scores = self.reranker.score(query, [d.page_content for d in documents])
        rescored = [Document(page_content=d.page_content, metadata={**d.metadata, "score": score})
                    for d, score in zip(documents, scores)]
        return sorted(rescored, key=lambda d: d.metadata["score"], reverse=True)[: self.top_n]


def prefer_current_documents(documents: list[Document]) -> list[Document]:
    """Chunks of superseded documents go after the current ones; the order is kept otherwise."""
    return sorted(documents, key=lambda d: d.metadata["superseded"])


# --- Tool ---


class ExpenseArgs(BaseModel):
    amount: float = Field(description="The claim amount in BDT")


@tool("calculate_expense_approval", args_schema=ExpenseArgs, description=TOOLS[0]["function"]["description"])
def expense_approval_tool(amount: float) -> str:
    return run_tool("calculate_expense_approval", {"amount": amount})


# --- Memory ---


class LCChatSession(ChatSession):
    """A ChatSession whose memory is also a LangChain InMemoryChatMessageHistory, the object that
    feeds the prompt's history slot. It keeps only the last MAX_TURNS question-and-answer pairs."""

    def __init__(self, max_turns: int = MAX_TURNS):
        super().__init__(max_turns)
        self.history = InMemoryChatMessageHistory()

    def add(self, question: str, answer: str) -> None:
        super().add(question, answer)
        self.history.add_user_message(question)
        self.history.add_ai_message(answer)
        self.history.messages = self.history.messages[-2 * self.turns.maxlen:]


# --- Watching LangChain work ---


class RunTracer(BaseCallbackHandler):
    """A callback handler: LangChain tells it when every run starts and ends (a chain, a retriever,
    a model call, a tool). It keeps the name, kind, duration and token counts, which the web UI shows
    next to each pipeline stage. One tracer per question."""

    def __init__(self):
        self._open: dict[UUID, dict] = {}
        self._finished: list[dict] = []
        self._usage: dict | None = None
        self._started = 0  # counts runs, so they can be listed in the order they started

    @staticmethod
    def _name(serialized: dict | None, kwargs: dict) -> str:
        serialized = serialized or {}
        return kwargs.get("name") or serialized.get("name") or (serialized.get("id") or ["?"])[-1]

    def _begin(self, kind: str, serialized, run_id: UUID, parent_run_id, kwargs: dict) -> None:
        self._open[run_id] = {"id": str(run_id), "parent": str(parent_run_id) if parent_run_id else None,
                              "name": self._name(serialized, kwargs), "type": kind, "t0": time.perf_counter(),
                              "order": self._started}
        self._started += 1

    def _end(self, run_id: UUID, **extra) -> None:
        run = self._open.pop(run_id, None)
        if run:
            run.update(ms=round((time.perf_counter() - run.pop("t0")) * 1000, 1), **extra)
            self._finished.append(run)

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        self._begin("chain", serialized, run_id, parent_run_id, kwargs)

    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, **kwargs):
        self._begin("retriever", serialized, run_id, parent_run_id, kwargs)

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        self._begin("model", serialized, run_id, parent_run_id, kwargs)

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs):
        self._begin("model", serialized, run_id, parent_run_id, kwargs)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs):
        self._begin("tool", serialized, run_id, parent_run_id, kwargs)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id)

    def on_retriever_end(self, documents, *, run_id, **kwargs):
        self._end(run_id, documents=len(documents))

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._end(run_id)

    def on_llm_end(self, response, *, run_id, **kwargs):
        message = getattr(response.generations[0][0], "message", None) if response.generations else None
        counts = getattr(message, "usage_metadata", None)
        extra = {}
        if counts:
            self._usage = {"prompt_tokens": counts["input_tokens"], "completion_tokens": counts["output_tokens"]}
            extra["tokens"] = [counts["input_tokens"], counts["output_tokens"]]
        self._end(run_id, **extra)

    def _failed(self, error, *, run_id, **kwargs):
        self._end(run_id, error=type(error).__name__)

    on_chain_error = on_retriever_error = on_llm_error = on_tool_error = _failed

    def take_usage(self) -> dict | None:
        """Token counts of the last model call since the previous take, or None."""
        usage, self._usage = self._usage, None
        return usage

    def take_runs(self) -> list[dict]:
        """The runs finished since the previous call, in start order, each with its nesting depth.
        A run that never ended is reported as cancelled."""
        for run_id in list(self._open):  # a run that never ended: the tool-routing model call we cancel on purpose
            self._end(run_id, cancelled=True)
        runs, self._finished = self._finished, []
        runs.sort(key=lambda run: run["order"])
        by_id = {run["id"]: run for run in runs}

        def depth(run: dict) -> int:
            return 0 if run["parent"] not in by_id else 1 + depth(by_id[run["parent"]])

        return [{"name": run["name"], "type": run["type"], "ms": run["ms"], "depth": depth(run),
                 **{key: run[key] for key in ("tokens", "documents", "error", "cancelled") if key in run}} for run in runs]
