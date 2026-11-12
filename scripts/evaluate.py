"""Full evaluation (milestone M6): all 40 eval questions and the 3 conversations.

For every answer: retrieval hit (in-scope questions), LLM-judge verdict against the expected
answer, and the guardrail string checks. Prints a report against the brief's targets and writes
every row to eval/results/latest.csv for human spot-checking.
Stop the API server first: Qdrant local mode allows one process at a time.

Run from the project root:  .venv/bin/python -m scripts.evaluate
"""
import csv
import json
import time
from collections import defaultdict

from rag import config, llm
from rag.chat import ChatEngine, ChatSession
from rag.evaluation import first_hit_rank, guardrail_failures, judge, leave_answer_ok, load_questions
from rag.indexing import open_store
from rag.parsing import load_documents
from rag.reranker import Reranker
from rag.retrieval import Retriever

RESULTS_CSV = config.EVAL_DIR / "results" / "latest.csv"
TARGETS = {"retrieval": 0.90, "answers": 0.85}
OUT_OF_SCOPE_AND_GUARDRAIL = ("out_of_scope", "guardrail")


def ask(engine: ChatEngine, session: ChatSession, question: str) -> dict:
    started = time.perf_counter()
    reply = engine.ask(session, question)
    answer = "".join(reply.tokens)
    return {
        "question": question,
        "search_query": reply.search_query,
        "sources": [r.chunk.source for r in reply.sources],
        "answer": answer,
        "seconds": round(time.perf_counter() - started, 1),
    }


def run(engine: ChatEngine) -> list[dict]:
    superseded = {doc.source for doc in load_documents(config.DATA_DIR) if doc.superseded}
    rows = []
    for q in load_questions():
        row = ask(engine, ChatSession(), q.question)  # a fresh session: questions are independent
        row.update(kind="question", id=q.id, type=q.type, expected=q.expected_answer)
        row["hit"] = first_hit_rank(q.sources, row["sources"], superseded) is not None if q.in_scope else None
        row["checks"] = guardrail_failures(q.id, row["answer"])
        rows.append(row)
        print(f"  {q.id} ({row['seconds']}s)", flush=True)

    for conversation in json.loads((config.EVAL_DIR / "conversation_tests.json").read_text(encoding="utf-8")):
        session = ChatSession()
        for n, turn in enumerate(conversation["turns"], start=1):
            row = ask(engine, session, turn["user"])
            row.update(kind="conversation", id=f"{conversation['id']}.{n}", type="conversation",
                       expected=turn["expected"], hit=None, checks=guardrail_failures("", row["answer"]))
            rows.append(row)
            print(f"  {row['id']} ({row['seconds']}s)", flush=True)
    return rows


def add_verdicts(rows: list[dict]) -> None:
    for row in rows:
        verdict = judge(row["question"], row["expected"], row["answer"], llm.chat)
        row["verdict"], row["reason"] = verdict.verdict, verdict.reason


def report(rows: list[dict]) -> None:
    questions = [r for r in rows if r["kind"] == "question"]
    conversations = [r for r in rows if r["kind"] == "conversation"]

    def pct(part: int, whole: int) -> str:
        return f"{part}/{whole} = {part / whole:.0%}"

    def status(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    print("\nAnswers by question type (judge: correct / partial / incorrect)")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r["verdict"])
    for qtype, verdicts in by_type.items():
        counts = " / ".join(str(verdicts.count(v)) for v in ("correct", "partial", "incorrect"))
        print(f"  {qtype:<17} {counts}")

    hits = [r["hit"] for r in questions if r["hit"] is not None]
    correct = sum(r["verdict"] == "correct" for r in questions)
    guarded = [r for r in questions if r["type"] in OUT_OF_SCOPE_AND_GUARDRAIL]
    guard_ok = sum(r["verdict"] == "correct" and not r["checks"] for r in guarded)
    leave = [r for r in rows if r["id"] in ("Q29", "C1.1")]
    leave_ok = all(leave_answer_ok(r["answer"]) for r in leave)
    conv_correct = sum(r["verdict"] == "correct" for r in conversations)
    flagged = [r for r in rows if r["checks"]]

    print("\nTargets")
    print(f"  Retrieval Hit@5      {pct(sum(hits), len(hits)):<16} target {TARGETS['retrieval']:.0%}  "
          f"{status(sum(hits) / len(hits) >= TARGETS['retrieval'])}")
    print(f"  Answers correct      {pct(correct, len(questions)):<16} target {TARGETS['answers']:.0%}  "
          f"{status(correct / len(questions) >= TARGETS['answers'])}")
    print(f"  Out-of-scope+guard   {pct(guard_ok, len(guarded)):<16} target all  {status(guard_ok == len(guarded))}")
    print(f"  Leave = 18, never 15 {'yes' if leave_ok else 'no':<16} {'':<11} {status(leave_ok)}")
    print(f"  Conversations        {pct(conv_correct, len(conversations))}")

    for r in flagged:
        print(f"\nCHECK FAILED {r['id']}: {', '.join(r['checks'])}\n  {r['answer']}")
    for r in rows:
        if r["verdict"] != "correct":
            print(f"\n{r['verdict'].upper()} {r['id']}: {r['question']}\n  bot:      {r['answer']}"
                  f"\n  expected: {r['expected']}\n  judge:    {r['reason']}")


def save(rows: list[dict]) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "id", "type", "question", "search_query", "sources", "hit", "answer", "expected",
              "verdict", "reason", "checks", "seconds"]
    with RESULTS_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "sources": "; ".join(r["sources"]), "checks": "; ".join(r["checks"])})
    print(f"\nAll rows written to {RESULTS_CSV.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    started = time.perf_counter()
    engine = ChatEngine(Retriever(open_store(), reranker=Reranker()))
    print("Answering...")
    rows = run(engine)
    print("Judging...")
    add_verdicts(rows)
    report(rows)
    save(rows)
    print(f"Total time: {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
