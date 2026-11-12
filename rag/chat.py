"""The chat pipeline: rewrite follow-up -> retrieve -> build prompt -> stream answer -> remember."""
import re
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from rag import llm
from rag.prompts import build_answer_messages, build_rewrite_messages
from rag.retrieval import Retriever, SearchResult

MAX_TURNS = 6  # brief: keep the last 6 turns (user question + assistant answer each)
TOP_K = 5
BANGLA = re.compile(r"[ঀ-৿]")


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


class ChatEngine:
    def __init__(
        self,
        retriever: Retriever,
        chat_fn: Callable[[list[dict]], str] = llm.chat,
        stream_fn: Callable[[list[dict]], Iterator[str]] = llm.chat_stream,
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

    def ask(self, session: ChatSession, question: str) -> Reply:
        search_query = self.rewrite(session, question)
        results = self.retriever.search(search_query, k=TOP_K)
        messages = build_answer_messages(session.history_messages(), question, results, search_query)

        def tokens() -> Iterator[str]:
            parts = []
            for token in self._stream(messages):
                parts.append(token)
                yield token
            session.add(question, "".join(parts))  # not reached if the client disconnects mid-answer

        return Reply(search_query=search_query, sources=results, tokens=tokens())
