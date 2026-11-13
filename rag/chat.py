"""The chat pipeline: rewrite follow-up -> retrieve -> build prompt -> stream answer -> remember."""
import re
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from rag import llm
from rag.prompts import build_answer_messages, build_rewrite_messages
from rag.retrieval import Retriever, SearchResult
from rag.tools import TOOLS, tool_messages

MAX_TURNS = 6  # brief: keep the last 6 turns (user question + assistant answer each)
TOP_K = 5
BANGLA = re.compile(r"[ঀ-৿]")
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

    def rewrite(self, session: ChatSession, question: str) -> str:
        """Turn a follow-up ("Does it have SSO?") into a standalone question for retrieval.
        The first message has nothing to refer back to, so it skips the extra LLM call."""
        if not session.turns:
            return question
        rewritten = self._chat(build_rewrite_messages(session.history_messages(), question)).strip()
        # The model sometimes translates a Bangla message into English. The answer would then come
        # back in English, so a rewrite that changes the language is discarded. (Retrieval does not
        # need the translation: the embeddings are multilingual.)
        if not rewritten or bool(BANGLA.search(rewritten)) != bool(BANGLA.search(question)):
            return question
        return rewritten

    def tool_calls(self, search_query: str) -> list[llm.ToolCall]:
        """Routing step: show the model only the question and the tool descriptions, and collect
        the tools it asks for. With the documents in view, the 4B model reasons from the policy text
        itself and skips the tool. Text means no tool is needed, so we stop at its first piece.
        Our only tool takes an amount, so a question without a number skips this step."""
        if not DIGIT.search(search_query):
            return []
        calls = []
        stream = self._stream([{"role": "user", "content": search_query}], tools=TOOLS)
        for piece in stream:
            if not isinstance(piece, llm.ToolCall):
                break
            calls.append(piece)
        stream.close()  # cancels the generation on the Ollama side
        return calls

    def ask(self, session: ChatSession, question: str) -> Reply:
        search_query = self.rewrite(session, question)
        results = self.retriever.search(search_query, k=TOP_K)
        messages = build_answer_messages(session.history_messages(), question, results, search_query)

        calls = self.tool_calls(search_query)
        messages += tool_messages(calls)

        def tokens() -> Iterator[str]:
            parts = []
            for token in self._stream(messages):
                parts.append(token)
                yield token
            session.add(question, "".join(parts))  # not reached if the client disconnects mid-answer

        return Reply(search_query=search_query, sources=results, tokens=tokens(), tool_calls=calls)
