"""HTTP API and web page.

POST /api/chat streams NDJSON: one JSON object per line, so the browser can show tokens as they arrive.
    {"type": "step", "id": "rewrite", "ms": 812, "data": {...}}   (only with "trace": true; one per stage)
    {"type": "sources", "search_query": "...", "sources": [{"source", "section", "score", "text", "superseded"}, ...],
     "tools": [{"name", "arguments", "result"}, ...]}
    {"type": "token", "text": "..."}            (many)
    {"type": "done", "usage": {"prompt_tokens", "completion_tokens"}, "lc": {...}}   or   {"type": "error", "message": "..."}

GET /api/engine says which pipeline answers ("langchain" or "classic"; set RAG_ENGINE in .env).

GET /api/documents lists the office documents; GET /api/documents/{source} returns one as parsed text,
so answers can be checked against what the company provided.

Run from the project root:  .venv/bin/uvicorn rag.api:app
Qdrant local mode allows one process at a time: stop the server before running eval scripts.
"""
import json
import logging
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag import config
from rag.chat import ChatEngine, ChatSession
from rag.parsing import Document, load_documents
from rag.tools import run_tool

logger = logging.getLogger(__name__)
INDEX_HTML = config.PROJECT_ROOT / "static" / "index.html"
MAX_SESSIONS = 100  # in-memory conversations kept; the least recently used is dropped first


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)
    trace: bool = False  # also stream each pipeline stage as it finishes (the web UI's flow chart)


class SessionStore:
    """Conversations by session id, capped so memory cannot grow without limit."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._sessions: OrderedDict[str, ChatSession] = OrderedDict()
        self._max = max_sessions

    def get(self, session_id: str, new_session=ChatSession) -> ChatSession:
        session = self._sessions.pop(session_id, None) or new_session()
        self._sessions[session_id] = session  # (re)insert as most recently used
        if len(self._sessions) > self._max:
            self._sessions.popitem(last=False)
        return session


def _line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


def _stream_steps(steps):
    """Send each pipeline step to the client as it happens; return the stage's final result."""
    while True:
        try:
            step = next(steps)
        except StopIteration as finished:
            return finished.value
        yield _line({"type": "step", **step})


def _langchain_versions() -> dict:
    from importlib.metadata import version
    return {package: version(package) for package in
            ("langchain-core", "langchain-ollama", "langchain-classic")}


def create_app(engine: ChatEngine | None = None, documents: list[Document] | None = None) -> FastAPI:
    """Pass an engine to skip loading models, and documents to skip parsing data/ (used by tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.documents = {d.source: d for d in (documents or load_documents(config.DATA_DIR))}
        if engine is not None:
            app.state.engine = engine
            yield
            return
        # Imported here so tests and `import rag.api` do not load PyTorch.
        from rag.indexing import open_store
        from rag.reranker import Reranker
        from rag.retrieval import Retriever

        store = open_store()
        retriever = Retriever(store, reranker=Reranker())
        if config.RAG_ENGINE == "langchain":
            from rag.lc_engine import LangChainChatEngine
            app.state.engine = LangChainChatEngine(retriever)
        else:
            app.state.engine = ChatEngine(retriever)
        yield
        store.close()

    app = FastAPI(title="Nodi Tech assistant", lifespan=lifespan)
    app.state.sessions = SessionStore()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(INDEX_HTML)

    @app.get("/api/engine")
    def engine_info(request: Request) -> dict:
        """Which pipeline answers: "langchain" (with the library versions) or "classic"."""
        name = getattr(request.app.state.engine, "name", "classic")
        return {"engine": name, "versions": _langchain_versions() if name == "langchain" else {}}

    @app.get("/api/documents")
    def list_documents(request: Request) -> list[dict]:
        return [{"source": d.source, "title": d.title, "superseded": d.superseded}
                for d in request.app.state.documents.values()]

    # Looked up by name in the loaded documents, never opened as a path, so "../.env" cannot be read.
    @app.get("/api/documents/{source}")
    def get_document(source: str, request: Request) -> dict:
        document = request.app.state.documents.get(source)
        if document is None:
            raise HTTPException(status_code=404, detail="Unknown document")
        return {"source": document.source, "title": document.title, "superseded": document.superseded,
                "text": document.text}

    # A plain (sync) def: FastAPI runs it in a worker thread, so the blocking model calls
    # do not freeze the server.
    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        session = request.app.state.sessions.get(body.session_id, request.app.state.engine.new_session)

        def events() -> Iterator[str]:
            try:
                engine = request.app.state.engine
                if body.trace:
                    reply = yield from _stream_steps(engine.ask_steps(session, body.message))
                else:
                    reply = engine.ask(session, body.message)
                yield _line({
                    "type": "sources",
                    "search_query": reply.search_query,
                    "sources": [
                        {"source": r.chunk.source, "section": r.chunk.section, "score": round(r.score, 3),
                         "text": r.chunk.text, "superseded": r.chunk.superseded}
                        for r in reply.sources
                    ],
                    # run_tool is a pure function, so running it again gives the result the model saw.
                    "tools": [{"name": c.name, "arguments": c.arguments, "result": json.loads(run_tool(c.name, c.arguments))}
                              for c in reply.tool_calls],
                })
                for token in reply.tokens:
                    yield _line({"type": "token", "text": token})
                yield _line({"type": "done", "usage": reply.usage, **({"lc": reply.lc} if reply.lc else {})})  # + LangChain trace
            except Exception:
                logger.exception("chat request failed")
                yield _line({"type": "error", "message": "Something went wrong. Is Ollama running?"})

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return app


app = create_app()
