"""The chat pipeline: rewrite follow-up -> retrieve -> build prompt -> stream answer -> remember."""
import json
import re
import time
from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field

from rag import llm
from rag.prompts import (BANGLA_SCRIPT, build_answer_messages, build_rewrite_messages, format_documents,
                         small_talk_intents, small_talk_reply)
from rag.retrieval import Retriever, SearchResult, Step, run_steps, step
from rag.tools import TOOLS, tool_messages

MAX_TURNS = 6  # brief: keep the last 6 turns (user question + assistant answer each)
TOP_K = 5
DIGIT = re.compile(r"[0-9০-৯]")  # ASCII and Bangla digits


class ChatSession:
    """One conversation's memory. Only question and answer text is kept, not the retrieved
    chunks: every turn retrieves fresh chunks, and old ones would fill the context window."""

    def __init__(self, max_turns: int = MAX_TURNS):
        self.turns: deque[tuple[str, str]] = deque(maxlen=max_turns)  # oldest turn drops off automatically

    def add(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))

    def history_messages(self) -> list[dict]:
        messages = []
        for question, answer in self.turns:
            messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        return messages


@dataclass
class Reply:
    search_query: str  # the standalone question used for retrieval
    sources: list[SearchResult]
    tokens: Iterator[str]  # the answer, streamed; the turn is saved to the session once it is fully consumed
    tool_calls: list[llm.ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # the answer's token counts, filled when tokens is consumed
    lc: dict | None = None  # LangChain engine only: what LangChain did for the answer, filled with usage


class ChatEngine:
    def __init__(
        self,
        retriever: Retriever,
        chat_fn: Callable[[list[dict]], str] = llm.chat,
        stream_fn: Callable[..., Iterator[str | llm.ToolCall]] = llm.chat_stream,
    ):
        self.retriever = retriever
        self._chat = chat_fn
        self._stream = stream_fn

    name = "classic"

    @staticmethod
    def new_session() -> ChatSession:
        return ChatSession()

    def rewrite(self, session: ChatSession, question: str, usage: dict | None = None) -> str:
        """Turn a follow-up ("Does it have SSO?") into a standalone question for retrieval.
        The first message has nothing to refer back to, so it skips the extra LLM call."""
        if not session.turns:
            return question
        rewritten = self._chat(build_rewrite_messages(session.history_messages(), question), usage=usage).strip()
        # The model sometimes translates a Bangla message into English. The answer would then come
        # back in English, so a rewrite that changes the language is discarded. (Retrieval does not
        # need the translation: the embeddings are multilingual.)
        if not rewritten or bool(BANGLA_SCRIPT.search(rewritten)) != bool(BANGLA_SCRIPT.search(question)):
            return question
        return rewritten

    def tool_calls(self, search_query: str, usage: dict | None = None) -> list[llm.ToolCall]:
        """Routing step: show the model only the question and the tool descriptions, and collect
        the tools it asks for. With the documents in view, the 4B model reasons from the policy text
        itself and skips the tool. Text means no tool is needed, so we stop at its first piece.
        Our only tool takes an amount, so a question without a number skips this step."""
        if not DIGIT.search(search_query):
            return []
        calls = []
        stream = self._stream([{"role": "user", "content": search_query}], tools=TOOLS, usage=usage)
        for piece in stream:
            if not isinstance(piece, llm.ToolCall):
                break
            calls.append(piece)
        stream.close()  # cancels the generation on the Ollama side
        return calls

    def ask(self, session: ChatSession, question: str) -> Reply:
        return run_steps(self.ask_steps(session, question))

    def ask_steps(self, session: ChatSession, question: str) -> Generator[Step, None, Reply]:
        """ask(), reporting each stage as it finishes (for the web UI's live flow chart)."""
        started = time.perf_counter()
        yield step("receive", started, question=question, history_turns=len(session.turns))

        if (reply := small_talk_reply(question)) is not None:
            # A greeting or thanks: a fixed reply, with no document search and no LLM call.
            yield step("smalltalk", time.perf_counter(), intents=small_talk_intents(question))
            return Reply(search_query=question, sources=[], tokens=self._fixed_reply(session, question, reply))

        started, usage = time.perf_counter(), {}
        search_query = self.rewrite(session, question, usage=usage)
        yield step("rewrite", started, skipped=not session.turns, original=question, rewritten=search_query,
                   usage=usage or None)

        results = yield from self.retriever.search_steps(search_query, k=TOP_K)
        messages = build_answer_messages(session.history_messages(), question, results, search_query)
        documents_chars = len(format_documents(results))
        prompt_parts = {  # characters per part of the prompt, before any tool result
            "rules": len(messages[0]["content"]),
            "memory": sum(len(m["content"]) for m in messages[1:-1]),
            "documents": documents_chars,
            "question": len(messages[-1]["content"]) - documents_chars,
        }

        started, usage = time.perf_counter(), {}
        calls = self.tool_calls(search_query, usage=usage)
        messages += tool_messages(calls)
        results_seen = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        routed = bool(DIGIT.search(search_query))
        if routed and not usage:
            # Routing stopped at the first word of text, before Ollama sent its counts: estimate the
            # prompt (question + tool description) at ~4 characters per token.
            usage = {"prompt_tokens": (len(json.dumps(TOOLS)) + len(search_query)) // 4, "completion_tokens": 1,
                     "estimated": True}
        yield step("tool", started, skipped=not routed, usage=usage or None, calls=[
            {"name": c.name, "arguments": c.arguments, "result": r} for c, r in zip(calls, results_seen)])

        chars = sum(len(m["content"]) for m in messages)
        prompt_parts["tool"] = chars - sum(prompt_parts.values())
        yield step("prompt", time.perf_counter(), messages=len(messages), history_turns=len(session.turns),
                   passages=len(results), approx_tokens=chars // 4,
                   parts={name: size // 4 for name, size in prompt_parts.items()})

        answer_usage: dict = {}
        return Reply(search_query=search_query, sources=results, tool_calls=calls, usage=answer_usage,
                     tokens=self._answer_tokens(session, question, messages, answer_usage))

    @staticmethod
    def _fixed_reply(session: ChatSession, question: str, reply: str) -> Iterator[str]:
        yield reply
        session.add(question, reply)

    def _answer_tokens(self, session: ChatSession, question: str, messages: list[dict], usage: dict) -> Iterator[str]:
        """Stream the answer; once it is complete, save the turn to the session memory."""
        parts = []
        for token in self._stream(messages, usage=usage):
            parts.append(token)
            yield token
        session.add(question, "".join(parts))  # not reached if the client disconnects mid-answer
