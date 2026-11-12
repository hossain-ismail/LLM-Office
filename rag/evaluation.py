"""Load the evaluation set and score retrieval. Answer scoring is added in M6."""
import csv
from dataclasses import dataclass
from pathlib import Path

from rag import config


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    type: str
    question: str
    expected_answer: str
    sources: tuple[str, ...]  # empty when no document answers the question

    @property
    def in_scope(self) -> bool:
        return bool(self.sources)


def load_questions(path: Path = config.EVAL_DIR / "eval_questions.csv") -> list[EvalQuestion]:
    with path.open(encoding="utf-8-sig") as file:  # the CSV starts with a byte-order mark
        return [
            EvalQuestion(
                id=row["id"],
                type=row["type"],
                question=row["question"],
                expected_answer=row["expected_answer"],
                sources=tuple(s.strip() for s in row["source_documents"].split(";") if s.strip() != "none"),
            )
            for row in csv.DictReader(file)
        ]


def first_hit_rank(expected_sources: tuple[str, ...], retrieved_sources: list[str], superseded: set[str]) -> int | None:
    """1-based rank of the first retrieved chunk from an expected, non-superseded source; None if absent.

    Finding only the outdated leave policy does not count: the bot must see the current handbook.
    """
    wanted = {source for source in expected_sources if source not in superseded}
    return next((rank for rank, source in enumerate(retrieved_sources, start=1) if source in wanted), None)
