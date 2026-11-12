"""Prompt templates: the system rules, the fenced documents block, and query rewriting."""
from rag.retrieval import SearchResult

SYSTEM_PROMPT = """You are the Nodi Tech assistant. You answer questions from Nodi Tech Ltd. employees \
and NodiDesk customers using the company documents provided with each question.

Rules:
1. Use only the information inside the <documents> block. Do not use outside knowledge and do not guess.
2. If the documents do not contain the answer, say "I don't know" and briefly say what is missing.
3. After each fact, cite the document it came from in square brackets, using its source name exactly, \
for example [employee_handbook_v3.md].
4. Reply in the same language as the user's question.
5. Be concise: answer the question directly, without repeating it."""

# The examples deliberately use an unrelated domain (a library), so they teach the rewriting
# pattern without leaking answers to the evaluation questions.
REWRITE_PROMPT = """You rewrite the last message of a conversation into a standalone search question.

- Replace words like "it", "its", "that" and "what about" with what they refer to in the conversation.
- "And what about X?" asks the previous question again, about X.
- Keep names, codes and numbers exactly as written, but do not copy numbers from the assistant's answers.
- Keep the language of the last message.
- If the last message is already standalone, return it unchanged.
- Do not answer the question. Output only the rewritten question.

Example 1
Conversation:
User: How many books can I borrow?
Assistant: You can borrow up to 5 books at a time.
Last message: Can I renew them?
Rewritten: Can I renew borrowed books?

Example 2
Conversation:
User: How long can I keep a borrowed book?
Assistant: Books can be kept for 21 days.
User: Can I extend that?
Assistant: Yes, you can renew a book twice.
Last message: And what about DVDs?
Rewritten: Can I renew a borrowed DVD?"""

REWRITE_ANSWER_CHARS = 300  # earlier answers are trimmed in the rewrite prompt; the topic is near the start


def format_documents(results: list[SearchResult]) -> str:
    """Fence each chunk in tags, so the model can tell document content from the user's words.
    The chunk's context line (source, title, SUPERSEDED label, section) comes first."""
    blocks = [f'<document source="{r.chunk.source}">\n{r.chunk.indexed_text}\n</document>' for r in results]
    return "<documents>\n" + "\n\n".join(blocks) + "\n</documents>"


def build_answer_messages(
    history: list[dict], question: str, results: list[SearchResult], search_query: str | None = None
) -> list[dict]:
    """The user's own words come first. If the follow-up was rewritten, the standalone version is
    added too: a small model given only "And what about sick leave?" can lose the earlier topic."""
    question_block = f"Question: {question}"
    if search_query and search_query != question:
        question_block += f"\n(In this conversation, that means: {search_query})"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": f"{format_documents(results)}\n\n{question_block}"},
    ]


def build_rewrite_messages(history: list[dict], question: str) -> list[dict]:
    lines = []
    for message in history:
        speaker = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {message['content'][:REWRITE_ANSWER_CHARS]}")
    transcript = "\n".join(lines)
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Conversation:\n{transcript}\nLast message: {question}\nRewritten:"},
    ]
