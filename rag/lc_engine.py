"""The chat pipeline built with LangChain. Same stages, same step events and same answers as
rag/chat.py (ChatEngine), so the web UI animates it the same way; each step also carries an "lc"
block: which LangChain pieces did the work, the code, and the runs LangChain reported.

    rewrite -> embed -> vector + keyword search -> RRF -> rerank -> prefer current -> tool -> prompt -> answer
"""
from __future__ import annotations

import json
import time
from collections.abc import Generator, Iterator

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from rag.chat import DIGIT, TOP_K, Reply
from rag.lc_parts import (ANSWER_CONSTANTS, ANSWER_PROMPT_TEMPLATE, BM25ChunkRetriever,
                          CrossEncoderReranker, LCChatSession, QdrantChunkRetriever, RunTracer, answer_chain,
                          expense_approval_tool, make_chat_model, make_embeddings, make_ensemble,
                          prefer_current_documents, rewrite_chain, to_result, with_options)
from rag.llm import ToolCall
from rag.prompts import (BANGLA_SCRIPT, build_question_block, format_documents, small_talk_intents,
                         small_talk_reply)
from rag.retrieval import (CANDIDATES, RRF_K, Retriever, SearchResult, Step, reciprocal_rank_fusion, run_steps, step,
                           summarize, tokenize)
from rag.tools import TOOLS

# What the web UI shows for each stage: the LangChain pieces and a short version of the code.
LC_INFO = {
    "receive": {
        "components": [("InMemoryChatMessageHistory", "langchain_core.chat_history", "the conversation memory")],
        "code": "session.history = InMemoryChatMessageHistory()\n# keeps the last 6 question + answer pairs",
    },
    "smalltalk": {
        "components": [("plain Python", "rag.prompts", "no LangChain call: a greeting never reaches a model")],
        "code": "if (reply := small_talk_reply(question)) is not None:\n    return reply  # no search, no LLM",
    },
    "rewrite": {
        "components": [("ChatPromptTemplate", "langchain_core.prompts", "fills {transcript} and {question}"),
                       ("ChatOllama", "langchain_ollama", "the local LLM"),
                       ("StrOutputParser", "langchain_core.output_parsers", "message -> plain text")],
        "code": "rewrite = prompt | llm | StrOutputParser()   # LCEL: the | passes each output on\n"
                "rewrite.invoke({\"transcript\": ..., \"question\": ...})",
    },
    "embed": {
        "components": [("OllamaEmbeddings", "langchain_ollama", "text -> 1024 numbers (bge-m3)"),
                       ("RunnableLambda", "langchain_core.runnables", "makes a plain function a pipeline step")],
        "code": "embeddings = OllamaEmbeddings(model=\"bge-m3\")\nvector = embeddings.embed_query(question)",
    },
    "vector": {
        "components": [("BaseRetriever", "langchain_core.retrievers", "our QdrantChunkRetriever subclasses it"),
                       ("Document", "langchain_core.documents", "text + metadata, what retrievers return")],
        "code": "class QdrantChunkRetriever(BaseRetriever):\n    def _get_relevant_documents(self, query, *, run_manager):\n"
                "        vector = self.embeddings.embed_query(query)\n        return [Document(...) for hit in qdrant.query_points(...)]\n"
                "docs = retriever.invoke(question)",
    },
    "bm25": {
        "components": [("BaseRetriever", "langchain_core.retrievers", "our BM25ChunkRetriever subclasses it"),
                       ("Document", "langchain_core.documents", "text + metadata")],
        "code": "class BM25ChunkRetriever(BaseRetriever):\n    def _get_relevant_documents(self, query, *, run_manager):\n"
                "        scores = self.bm25.get_scores(tokenize(query))\n        return [Document(...) for the best chunks]",
    },
    "rrf": {
        "components": [("EnsembleRetriever", "langchain_classic.retrievers", "merges retriever results with RRF")],
        "code": "ensemble = EnsembleRetriever(retrievers=[vector, bm25], weights=[1, 1], c=60)\n"
                "fused = ensemble.weighted_reciprocal_rank([vector_docs, bm25_docs])",
    },
    "rerank": {
        "components": [("BaseDocumentCompressor", "langchain_core.documents", "our CrossEncoderReranker subclasses it"),
                       ("RunnableLambda", "langchain_core.runnables", "runs it as a pipeline step")],
        "code": "class CrossEncoderReranker(BaseDocumentCompressor):\n    def compress_documents(self, documents, query, callbacks=None):\n"
                "        scores = cross_encoder.score(query, [d.page_content for d in documents])\n"
                "        return the top 5 documents by score",
    },
    "current": {
        "components": [("RunnableLambda", "langchain_core.runnables", "a plain function as a pipeline step")],
        "code": "prefer_current = RunnableLambda(\n    lambda docs: sorted(docs, key=lambda d: d.metadata[\"superseded\"]))",
    },
    "tool": {
        "components": [("@tool", "langchain_core.tools", "turns a function into a tool the model can call"),
                       ("ChatOllama.bind_tools", "langchain_ollama", "shows the model the tool's description"),
                       ("ToolMessage", "langchain_core.messages", "the tool's result, sent back to the model")],
        "code": "@tool(\"calculate_expense_approval\", args_schema=ExpenseArgs)\ndef expense_approval_tool(amount): ...\n"
                "llm_with_tools = llm.bind_tools([expense_approval_tool])\nai = llm_with_tools.invoke(question)\n"
                "result = expense_approval_tool.invoke(ai.tool_calls[0])   # -> ToolMessage",
    },
    "prompt": {
        "components": [("ChatPromptTemplate", "langchain_core.prompts", "builds the messages from variables"),
                       ("MessagesPlaceholder", "langchain_core.prompts", "slots for the history and the tool result")],
        "code": "prompt = ChatPromptTemplate.from_messages([\n    SystemMessage(SYSTEM_PROMPT),\n    MessagesPlaceholder(\"history\"),\n"
                "    (\"human\", \"{documents}\\n\\n{reminder}\\n\\n{question_block}\"),\n    MessagesPlaceholder(\"tool_messages\", optional=True),\n])",
    },
    "generate": {
        "components": [("ChatPromptTemplate", "langchain_core.prompts", "messages from variables"),
                       ("ChatOllama", "langchain_ollama", "streams the answer"),
                       ("StrOutputParser", "langchain_core.output_parsers", "each chunk -> text")],
        "code": "answer = prompt | llm | StrOutputParser()\nfor piece in answer.stream(variables):   # one text piece at a time\n    send(piece)",
    },
    "done": {
        "components": [("InMemoryChatMessageHistory", "langchain_core.chat_history", "stores the new turn")],
        "code": "history.add_user_message(question)\nhistory.add_ai_message(answer)",
    },
}
ANSWER_CHAIN = "ChatPromptTemplate | ChatOllama | StrOutputParser"


def lc_block(step_id: str, tracer: RunTracer) -> dict:
    """The "lc" data for one stage: the static description plus the runs LangChain reported."""
    info = LC_INFO[step_id]
    return {"components": [{"name": n, "module": m, "role": r} for n, m, r in info["components"]],
            "code": info["code"], "runs": tracer.take_runs()}


class LangChainChatEngine:
    """Drop-in replacement for ChatEngine: same ask / ask_steps, built from LangChain parts."""

    name = "langchain"

    def __init__(self, retriever: Retriever, chat_model=None, embeddings=None):
        self.retriever = retriever  # holds the Qdrant store, the BM25 index, the chunks and the reranker
        chat_model = chat_model or make_chat_model()
        self.chat_model = chat_model
        embeddings = embeddings or make_embeddings(retriever.embed_model)
        self.embeddings = embeddings

        self.rewriter = rewrite_chain(chat_model)
        self.answerer = answer_chain(chat_model)
        self.embed = RunnableLambda(embeddings.embed_query, name="OllamaEmbeddings.embed_query")
        self.vector_retriever = QdrantChunkRetriever(
            store=retriever.store, collection=retriever.collection, embeddings=embeddings, chunks=retriever.chunks)
        self.bm25_retriever = BM25ChunkRetriever(
            bm25=retriever._bm25, chunk_ids=retriever._bm25_ids, chunks=retriever.chunks)
        self.ensemble = make_ensemble(self.vector_retriever, self.bm25_retriever)
        self.fuse = RunnableLambda(self.ensemble.weighted_reciprocal_rank, name="EnsembleRetriever.weighted_reciprocal_rank")
        reranker = CrossEncoderReranker(reranker=retriever.reranker, top_n=TOP_K)
        self.rerank = RunnableLambda(lambda x: reranker.compress_documents(x["documents"], x["query"]),
                                     name="CrossEncoderReranker.compress_documents")
        self.prefer_current = RunnableLambda(prefer_current_documents, name="prefer_current")
        self.tool_model = with_options(chat_model.bind_tools([expense_approval_tool]))

    @staticmethod
    def new_session() -> LCChatSession:
        return LCChatSession()

    # --- stages ---

    def rewrite(self, session: LCChatSession, question: str, tracer: RunTracer) -> str:
        """Turn a follow-up into a standalone question. The first message skips the extra LLM call."""
        if not session.turns:
            return question
        transcript = "\n".join(
            f"{'User' if m.type == 'human' else 'Assistant'}: {m.content[:300]}" for m in session.history.messages)
        rewritten = self.rewriter.invoke({"transcript": transcript, "question": question},
                                         {"callbacks": [tracer], "run_name": "rewrite_chain"}).strip()
        # The model sometimes translates a Bangla message into English; a rewrite that changes language is discarded.
        if not rewritten or bool(BANGLA_SCRIPT.search(rewritten)) != bool(BANGLA_SCRIPT.search(question)):
            return question
        return rewritten

    def tool_calls(self, search_query: str, tracer: RunTracer) -> list[dict]:
        """Routing: show the model only the question and the tool description. Text means no tool is
        needed, so we stop at its first piece. A question without a number skips this step."""
        if not DIGIT.search(search_query):
            return []
        calls, gathered = [], None
        stream = self.tool_model.stream([HumanMessage(search_query)], {"callbacks": [tracer], "run_name": "tool_routing"})
        for chunk in stream:
            if chunk.tool_calls:
                gathered = chunk if gathered is None else gathered + chunk
            elif chunk.content:
                break
        stream.close()  # cancels the generation on the Ollama side
        if gathered is not None:
            calls = list(gathered.tool_calls)
        return calls

    def search_steps(self, question: str, tracer: RunTracer, k: int = TOP_K) -> Generator[Step, None, list]:
        """The retrieval stages, each one a LangChain component, reporting like Retriever.search_steps."""
        cfg = {"callbacks": [tracer]}
        chunks = self.retriever.chunks
        reranker = self.retriever.reranker

        started = time.perf_counter()
        vector = self.embed.invoke(question, cfg)
        pieces = reranker.tokenize(question)
        yield self._step("embed", started, tracer, model=self.retriever.embed_model, dims=len(vector),
                         preview=[round(v, 3) for v in vector[:5]], tokens=len(pieces) + 2,  # + <s> and </s>
                         pieces=pieces, vector=[round(v, 4) for v in vector])

        started = time.perf_counter()
        vector_docs = self.vector_retriever.invoke(question, cfg)
        by_meaning = [to_result(d, chunks) for d in vector_docs]
        yield self._step("vector", started, tracer, count=len(by_meaning), top=summarize(by_meaning))

        started = time.perf_counter()
        keyword_docs = self.bm25_retriever.invoke(question, cfg)
        by_keyword = [to_result(d, chunks) for d in keyword_docs]
        yield self._step("bm25", started, tracer, tokens=tokenize(question), count=len(by_keyword), top=summarize(by_keyword))

        started = time.perf_counter()
        fused_docs = self.fuse.invoke([vector_docs, keyword_docs], cfg)  # LangChain decides the order
        rankings = [[d.metadata["chunk_id"] for d in docs] for docs in (vector_docs, keyword_docs)]
        scores = dict(reciprocal_rank_fusion(rankings, RRF_K))  # the same sums, only to show the numbers
        fused = [SearchResult(chunks[d.metadata["chunk_id"]], scores[d.metadata["chunk_id"]]) for d in fused_docs]
        in_both = set(rankings[0]) & set(rankings[1])
        vector_rank = {cid: rank for rank, cid in enumerate(rankings[0], start=1)}
        bm25_rank = {cid: rank for rank, cid in enumerate(rankings[1], start=1)}
        yield self._step("rrf", started, tracer, count=len(fused), in_both=len(in_both), k=RRF_K, top=[
            {**item, "vector_rank": vector_rank.get(r.chunk.chunk_id), "bm25_rank": bm25_rank.get(r.chunk.chunk_id)}
            for item, r in zip(summarize(fused), fused)])

        started = time.perf_counter()
        reranked_docs = self.rerank.invoke({"documents": fused_docs, "query": question}, cfg)
        reranked = [to_result(d, chunks) for d in reranked_docs]
        fused_rank = {r.chunk.chunk_id: rank for rank, r in enumerate(fused, start=1)}
        pair_tokens = reranker.count_tokens(question, [r.chunk.indexed_text for r in fused[:CANDIDATES]])
        yield self._step("rerank", started, tracer, candidates=len(pair_tokens), tokens=sum(pair_tokens),
                         truncated=sum(n > reranker.max_length for n in pair_tokens), max_tokens=reranker.max_length, top=[
            {**item, "from_rank": fused_rank[r.chunk.chunk_id]} for item, r in zip(summarize(reranked, k), reranked)])

        started = time.perf_counter()
        final = [to_result(d, chunks) for d in self.prefer_current.invoke(reranked_docs, cfg)]
        yield self._step("current", started, tracer, moved_down=sum(r.chunk.superseded for r in final),
                         top=summarize(final, k))
        return final

    @staticmethod
    def _step(step_id: str, started: float, tracer: RunTracer, **data) -> Step:
        data["lc"] = lc_block(step_id, tracer)
        return step(step_id, started, **data)

    # --- the whole question ---

    def ask(self, session: LCChatSession, question: str) -> Reply:
        return run_steps(self.ask_steps(session, question))

    def ask_steps(self, session: LCChatSession, question: str) -> Generator[Step, None, Reply]:
        tracer = RunTracer()
        started = time.perf_counter()
        yield self._step("receive", started, tracer, question=question, history_turns=len(session.turns))

        if (reply := small_talk_reply(question)) is not None:
            yield self._step("smalltalk", time.perf_counter(), tracer, intents=small_talk_intents(question))
            return Reply(search_query=question, sources=[], tokens=self._fixed_reply(session, question, reply))

        started = time.perf_counter()
        search_query = self.rewrite(session, question, tracer)
        usage = tracer.take_usage()
        yield self._step("rewrite", started, tracer, skipped=not session.turns, original=question,
                         rewritten=search_query, usage=usage)

        results = yield from self.search_steps(search_query, tracer, k=TOP_K)

        variables = {
            "history": session.history.messages,
            "documents": format_documents(results),
            "question_block": build_question_block(question, search_query),
            **ANSWER_CONSTANTS,
        }

        started = time.perf_counter()
        calls = self.tool_calls(search_query, tracer)
        usage = tracer.take_usage()
        tool_messages = []
        if calls:
            tool_messages = [AIMessage(content="", tool_calls=calls),
                             *(expense_approval_tool.invoke(call, {"callbacks": [tracer]}) for call in calls)]
        variables["tool_messages"] = tool_messages
        results_seen = [json.loads(m.content) for m in tool_messages if isinstance(m, ToolMessage)]
        routed = bool(DIGIT.search(search_query))
        if routed and not usage:
            # Routing stopped at the first word of text, before Ollama sent its counts: estimate the
            # prompt (question + tool description) at ~4 characters per token.
            usage = {"prompt_tokens": (len(json.dumps(TOOLS)) + len(search_query)) // 4, "completion_tokens": 1,
                     "estimated": True}
        yield self._step("tool", started, tracer, skipped=not routed, usage=usage, calls=[
            {"name": c["name"], "arguments": c["args"], "result": r} for c, r in zip(calls, results_seen)])

        # Formatted here without the tool result, to size each part; the answer chain formats it again, with the tool result.
        messages = ANSWER_PROMPT_TEMPLATE.invoke({**variables, "tool_messages": []}, {"callbacks": [tracer]}).to_messages()
        documents_chars = len(variables["documents"])
        prompt_parts = {  # characters per part of the prompt, before any tool result
            "rules": len(messages[0].content),
            "memory": sum(len(m.content) for m in messages[1:-1]),
            "documents": documents_chars,
            "question": len(messages[-1].content) - documents_chars,
        }
        chars = sum(len(m.content) for m in messages) + sum(len(m.content) for m in tool_messages)
        prompt_parts["tool"] = chars - sum(prompt_parts.values())
        yield self._step("prompt", time.perf_counter(), tracer, messages=len(messages) + len(tool_messages),
                         history_turns=len(session.turns), passages=len(results), approx_tokens=chars // 4,
                         parts={name: size // 4 for name, size in prompt_parts.items()})

        answer_usage: dict = {}
        reply = Reply(search_query=search_query, sources=results, usage=answer_usage, tokens=iter(()),
                      tool_calls=[ToolCall(c["name"], dict(c["args"])) for c in calls])
        reply.tokens = self._answer_tokens(session, question, variables, tracer, reply)
        return reply

    @staticmethod
    def _fixed_reply(session: LCChatSession, question: str, reply: str) -> Iterator[str]:
        yield reply
        session.add(question, reply)

    def _answer_tokens(self, session: LCChatSession, question: str, variables: dict, tracer: RunTracer,
                       reply: Reply) -> Iterator[str]:
        """Stream the answer through prompt | llm | parser; when it is complete, save the turn to memory."""
        parts = []
        for piece in self.answerer.stream(variables, {"callbacks": [tracer], "run_name": "answer_chain"}):
            parts.append(piece)
            yield piece
        reply.usage.update(tracer.take_usage() or {})
        reply.lc = {"generate": lc_block("generate", tracer) | {"chain": ANSWER_CHAIN},
                    "done": lc_block("done", tracer)}
        session.add(question, "".join(parts))  # not reached if the client disconnects mid-answer

