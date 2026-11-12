import pytest

from rag.chunking import MAX_CHARS, chunk_document, chunk_documents
from rag.config import DATA_DIR
from rag.parsing import Document, load_documents


@pytest.fixture(scope="module")
def docs():
    return load_documents(DATA_DIR)


@pytest.fixture(scope="module")
def chunks(docs):
    return chunk_documents(docs)


def chunks_containing(chunks, text):
    return [chunk for chunk in chunks if text in chunk.text]


def test_all_twelve_documents_are_loaded(docs):
    assert len(docs) == 12
    assert "expense_reimbursement_policy.pdf" in {doc.source for doc in docs}


def test_pdf_table_rows_stay_intact(docs):
    pdf = next(doc for doc in docs if doc.source.endswith(".pdf"))
    assert "| Hotel outside Dhaka | BDT 6,000 per night | Pre-approval from team lead required |" in pdf.text
    assert "| Internet allowance (remote work) | BDT 1,000 per month |" in pdf.text


def test_pdf_title_and_headings_are_detected(docs):
    pdf = next(doc for doc in docs if doc.source.endswith(".pdf"))
    assert pdf.title == "Nodi Tech Ltd. — Expense Reimbursement Policy"
    assert "## 3. Approvals" in pdf.text


def test_only_the_old_leave_policy_is_superseded(docs):
    assert [doc.source for doc in docs if doc.superseded] == ["leave_policy_v2.1_2024_SUPERSEDED.md"]


def test_superseded_chunks_are_labelled_in_their_context_line(chunks):
    old_leave = chunks_containing(chunks, "15 days of annual leave")
    assert len(old_leave) == 1
    assert "SUPERSEDED" in old_leave[0].context_line


def test_chunks_carry_their_heading_path(chunks):
    [carry_forward] = chunks_containing(chunks, "Up to 5 unused annual leave days")
    assert carry_forward.source == "employee_handbook_v3.md"
    assert carry_forward.section == "3. Leave > Carry forward"
    assert carry_forward.indexed_text.startswith("[employee_handbook_v3.md]")


def test_exact_codes_survive_with_their_table_row(chunks):
    [error_codes] = [chunk for chunk in chunks_containing(chunks, "ND-1042") if chunk.source == "nodidesk_error_codes.md"]
    assert "Retry-After" in error_codes.text
    assert chunks_containing(chunks, "SEC-EXC")


def test_bangla_text_is_preserved(chunks):
    [bus] = chunks_containing(chunks, "ফেরার বাস")
    assert "৬:১৫" in bus.text


def test_every_document_has_chunks_and_no_chunk_is_empty(docs, chunks):
    assert {chunk.source for chunk in chunks} == {doc.source for doc in docs}
    assert all(chunk.text.strip() for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_long_sections_split_at_paragraphs_without_breaking_tables():
    table = "\n".join(["| a | b |", "|---|---|"] + [f"| row {i} | value {i} |" for i in range(30)])
    filler = "word " * 250
    doc = Document(source="long.md", title="Long", text=f"# Long\n## Section\n{filler}\n\n{table}\n\n{filler}", superseded=False)

    pieces = chunk_document(doc)

    assert len(pieces) > 1
    assert all(piece.section == "Section" for piece in pieces)
    assert sum(table in piece.text for piece in pieces) == 1  # the table lands whole in exactly one chunk
    assert all(len(piece.text) <= MAX_CHARS for piece in pieces)
