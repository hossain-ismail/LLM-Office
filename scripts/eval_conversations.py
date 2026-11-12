"""Run the multi-turn conversation tests and show each turn for inspection.

For each turn: the user's message, the rewritten search question, the retrieved sources,
the bot's answer and the expected answer. Automatic scoring is added in M6.
Stop the API server first: Qdrant local mode allows one process at a time.

Run from the project root:  .venv/bin/python -m scripts.eval_conversations
"""
import json
import time

from rag import config
from rag.chat import ChatEngine, ChatSession
from rag.indexing import open_store
from rag.reranker import Reranker
from rag.retrieval import Retriever


def main() -> None:
    engine = ChatEngine(Retriever(open_store(), reranker=Reranker()))
    conversations = json.loads((config.EVAL_DIR / "conversation_tests.json").read_text(encoding="utf-8"))

    for conversation in conversations:
        session = ChatSession()
        print("=" * 80, f"\n{conversation['id']}")
        for turn in conversation["turns"]:
            started = time.perf_counter()
            reply = engine.ask(session, turn["user"])
            answer = "".join(reply.tokens)
            seconds = time.perf_counter() - started
            sources = ", ".join(dict.fromkeys(r.chunk.source for r in reply.sources))
            print(f"\nUSER:     {turn['user']}")
            if reply.search_query != turn["user"]:
                print(f"REWRITE:  {reply.search_query}")
            print(f"SOURCES:  {sources}")
            print(f"BOT:      {answer}")
            print(f"EXPECTED: {turn['expected']}   ({seconds:.1f}s)")


if __name__ == "__main__":
    main()
