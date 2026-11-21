"""The LangChain pipeline: each part on its own, then the whole engine with a scripted fake model."""
from dataclasses import asdict

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient, models

from rag.chat import MAX_TURNS
from rag.chunking import Chunk
from rag.indexing import collection_name
from rag.lc_engine import LangChainChatEngine
from rag.lc_parts import (ANSWER_CONSTANTS, ANSWER_PROMPT_TEMPLATE, REWRITE_PROMPT_TEMPLATE, BM25ChunkRetriever,
                          CrossEncoderReranker, LCChatSession, MemoEmbeddings, QdrantChunkRetriever, RunTracer,
                          expense_approval_tool, make_ensemble, prefer_current_documents, to_document)
from rag.prompts import REWRITE_PROMPT, build_answer_messages, build_rewrite_messages
from rag.retrieval import Retriever, SearchResult, reciprocal_rank_fusion


def make_chunk(cid, source, text, superseded=False):
    return Chunk(chunk_id=cid, source=source, title=source, section="Leave", text=text, superseded=superseded)


CHUNKS = [
    make_chunk("codes#0", "codes.md", "ND-1042 rate limit exceeded. ND-3005 SSO assertion failed."),
    make_chunk("faq#0", "faq.md", "How do I get a refund? Do you support SSO? How do I try it?"),
    make_chunk("hr#0", "hr.md", "Annual leave is 18 days per year."),
    make_chunk("old#0", "old_hr.md", "Annual leave is 15 days per year.", superseded=True),
]


class FakeReranker:
    max_length = 512

    def tokenize(self, text):
        return text.split()

    def count_tokens(self, question, texts):
        return [len(question.split()) + len(t.split()) for t in texts]

    def score(self, question, texts):
        return [0.9 if "18 days" in t else 0.1 for t in texts]  # prefers the current leave chunk


class ScriptedChat(BaseChatModel):
    """A chat model that replays fixed answers and records what it was sent.
    Called with tools it is the routing step; with the rewrite prompt, the rewriter; otherwise it answers."""
    rewrite: str = "Does the Growth plan have SSO?"
    answer: list = ["No", " [pricing.md]"]
    tool_call: dict | None = None  # a tool call to request in the routing step; None answers with text
    sent: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _kind(self, messages, kwargs):
        if kwargs.get("tools"):
            return "routing"
        return "rewrite" if messages[0].content == REWRITE_PROMPT else "answer"

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        kind = self._kind(messages, kwargs)
        self.sent.append((kind, messages))
        if kind == "routing" and self.tool_call:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_calls=[self.tool_call]))
            return
        pieces = {"routing": ["No tool"], "rewrite": [self.rewrite], "answer": self.answer}[kind]
        for piece in pieces:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
        counts = {"input_tokens": 900, "output_tokens": 12, "total_tokens": 912}
        yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=counts))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = "".join(c.message.content for c in self._stream(messages, stop, run_manager, **kwargs))
        return ChatResult(generations=[ChatGeneration(message=AIMessageChunk(content=text))])


@pytest.fixture
def retriever():
    store = QdrantClient(":memory:")
    name = collection_name("dummy")
    store.create_collection(name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    store.upsert(name, points=[models.PointStruct(id=i, vector=[1.0, float(i)], payload=asdict(chunk))
                               for i, chunk in enumerate(CHUNKS)])
    return Retriever(store, embed_model="dummy", reranker=FakeReranker())


@pytest.fixture
def parts(retriever):
    model = ScriptedChat(sent=[])
    engine = LangChainChatEngine(retriever, chat_model=model, embeddings=MemoEmbeddings(DeterministicFakeEmbedding(size=2)))
    return model, engine


def run_to_end(engine, session, question):
    steps = engine.ask_steps(session, question)
    ids = []
    while True:
        try:
            ids.append(next(steps)["id"])
        except StopIteration as done:
            reply = done.value
            return ids, reply, "".join(reply.tokens)


# --- Parts ---

def test_answer_prompt_matches_the_hand_built_prompt():
    results = [SearchResult(CHUNKS[2], 0.9)]
    history = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    from rag.prompts import build_question_block, format_documents
    value = ANSWER_PROMPT_TEMPLATE.invoke({
        "history": [HumanMessage("q1"), AIMessageChunk(content="a1")], "documents": format_documents(results),
        "question_block": build_question_block("And sick leave?", "How many sick days?"), **ANSWER_CONSTANTS})
    expected = build_answer_messages(history, "And sick leave?", results, "How many sick days?")
    assert [m.content for m in value.to_messages()] == [m["content"] for m in expected]


def test_rewrite_prompt_matches_the_hand_built_prompt():
    history = [{"role": "user", "content": "How many leave days?"}, {"role": "assistant", "content": "18"}]
    transcript = "User: How many leave days?\nAssistant: 18"
    value = REWRITE_PROMPT_TEMPLATE.invoke({"transcript": transcript, "question": "And sick leave?"})
    assert [m.content for m in value.to_messages()] == [m["content"] for m in build_rewrite_messages(history, "And sick leave?")]


def test_ensemble_fusion_orders_like_our_rrf():
    docs = lambda ids: [to_document(next(c for c in CHUNKS if c.chunk_id == i), 1.0) for i in ids]
    first, second = ["hr#0", "faq#0", "codes#0"], ["faq#0", "old#0"]
    fused = make_ensemble(_Stub(), _Stub()).weighted_reciprocal_rank([docs(first), docs(second)])
    assert [d.metadata["chunk_id"] for d in fused] == [cid for cid, _ in reciprocal_rank_fusion([first, second])]


class _Stub(BM25ChunkRetriever):
    def __init__(self):
        super().__init__(bm25=None, chunk_ids=[], chunks={})


def test_retrievers_return_documents_with_scores(retriever):
    embeddings = MemoEmbeddings(DeterministicFakeEmbedding(size=2))
    vector = QdrantChunkRetriever(store=retriever.store, collection=retriever.collection, embeddings=embeddings,
                                  chunks=retriever.chunks)
    keyword = BM25ChunkRetriever(bm25=retriever._bm25, chunk_ids=retriever._bm25_ids, chunks=retriever.chunks)
    assert len(vector.invoke("anything")) == len(CHUNKS)
    found = keyword.invoke("What does error ND-1042 mean?")
    assert found[0].metadata["source"] == "codes.md" and found[0].metadata["score"] > 0


def test_embeddings_are_computed_once_per_question():
    calls = []

    class Counting(DeterministicFakeEmbedding):
        def embed_query(self, text):
            calls.append(text)
            return super().embed_query(text)

    memo = MemoEmbeddings(Counting(size=2))
    assert memo.embed_query("same") == memo.embed_query("same")
    assert calls == ["same"]


def test_reranker_keeps_the_best_documents_with_new_scores():
    docs = [to_document(c, 0.0) for c in CHUNKS]
    best = CrossEncoderReranker(reranker=FakeReranker(), top_n=2).compress_documents(docs, "leave")
    assert [d.metadata["chunk_id"] for d in best][0] in {"hr#0"} and len(best) == 2
    assert best[0].metadata["score"] == 0.9


def test_prefer_current_puts_superseded_last():
    docs = [to_document(CHUNKS[3], 1), to_document(CHUNKS[2], 1)]
    assert [d.metadata["chunk_id"] for d in prefer_current_documents(docs)] == ["hr#0", "old#0"]


def test_tool_runs_the_expense_rule():
    message = expense_approval_tool.invoke({"name": "calculate_expense_approval", "args": {"amount": 30000},
                                            "id": "1", "type": "tool_call"})
    assert "CFO" in message.content and message.tool_call_id == "1"


def test_session_memory_is_a_langchain_history_limited_to_six_turns():
    session = LCChatSession()
    for i in range(1, 9):
        session.add(f"q{i}", f"a{i}")
    assert len(session.turns) == MAX_TURNS == 6
    assert len(session.history.messages) == 12
    assert session.history.messages[0].content == "q3" and session.history.messages[-1].content == "a8"


def test_tracer_reports_nested_runs_with_depth():
    tracer = RunTracer()
    chain = RunnableLambda(lambda x: x + 1, name="first") | RunnableLambda(lambda x: x * 2, name="second")
    assert chain.invoke(3, {"callbacks": [tracer]}) == 8
    runs = tracer.take_runs()
    assert [(r["name"], r["depth"]) for r in runs] == [("RunnableSequence", 0), ("first", 1), ("second", 1)]
    assert tracer.take_runs() == []  # taken once


# --- The engine ---

def test_engine_runs_the_same_stages_as_the_classic_engine(parts):
    model, engine = parts
    ids, reply, answer = run_to_end(engine, LCChatSession(), "How many days of annual leave do I get?")
    assert ids == ["receive", "rewrite", "embed", "vector", "bm25", "rrf", "rerank", "current", "tool", "prompt"]
    assert answer == "No [pricing.md]"
    assert reply.usage == {"prompt_tokens": 900, "completion_tokens": 12}
    assert reply.sources[0].chunk.source == "hr.md"  # reranked first, and the superseded chunk is last
    assert reply.sources[-1].chunk.superseded


def test_every_step_reports_its_langchain_parts(parts):
    _, engine = parts
    steps = engine.ask_steps(LCChatSession(), "How many days of annual leave do I get?")
    seen = {}
    while True:
        try:
            s = next(steps)
            seen[s["id"]] = s["data"]["lc"]
        except StopIteration as done:
            reply = done.value
            break
    assert [c["name"] for c in seen["vector"]["components"]][0] == "BaseRetriever"
    assert seen["vector"]["runs"][0]["name"] == "QdrantChunkRetriever"
    assert seen["rrf"]["runs"][0]["name"] == "EnsembleRetriever.weighted_reciprocal_rank"
    assert seen["prompt"]["runs"][0]["name"] == "ChatPromptTemplate"
    "".join(reply.tokens)
    names = [r["name"] for r in reply.lc["generate"]["runs"]]
    assert names == ["answer_chain", "ChatPromptTemplate", "ScriptedChat", "StrOutputParser"]


def test_follow_up_is_rewritten_and_memory_is_saved(parts):
    model, engine = parts
    session = LCChatSession()
    run_to_end(engine, session, "How many days of annual leave do I get?")
    ids, reply, _ = run_to_end(engine, session, "And sick leave?")
    assert reply.search_query == "Does the Growth plan have SSO?"  # the scripted rewrite
    kinds = [kind for kind, _ in model.sent]
    assert kinds == ["answer", "rewrite", "answer"]  # the first question skipped the rewrite call
    answer_messages = model.sent[-1][1]
    assert [m.type for m in answer_messages] == ["system", "human", "ai", "human"]  # history slot filled
    assert len(session.history.messages) == 4


def test_small_talk_never_reaches_the_model(parts):
    model, engine = parts
    ids, reply, answer = run_to_end(engine, LCChatSession(), "hi")
    assert ids == ["receive", "smalltalk"] and model.sent == []
    assert answer.startswith("Hello!")


def test_number_in_question_runs_the_tool_and_its_result_reaches_the_prompt(retriever):
    call = {"name": "calculate_expense_approval", "args": {"amount": 30000}, "id": "7", "type": "tool_call"}
    model = ScriptedChat(sent=[], tool_call=call)
    engine = LangChainChatEngine(retriever, chat_model=model, embeddings=MemoEmbeddings(DeterministicFakeEmbedding(size=2)))
    ids, reply, _ = run_to_end(engine, LCChatSession(), "I made a claim of BDT 30,000. Who approves it?")
    assert reply.tool_calls[0].name == "calculate_expense_approval"
    final = model.sent[-1][1]
    assert [m.type for m in final][-2:] == ["ai", "tool"] and "CFO" in final[-1].content
