import pytest

from rag.chunking import chunk_documents
from rag.config import DATA_DIR
from rag.evaluation import first_hit_rank, load_questions
from rag.indexing import build_vector_index, collection_name, open_store
from rag.llm import client
from rag.parsing import load_documents
from rag.retrieval import Retriever

OLD = "leave_policy_v2.1_2024_SUPERSEDED.md"
NEW = "employee_handbook_v3.md"


def ollama_is_running() -> bool:
    try:
        client.list()
        return True
    except Exception:
        return False


needs_ollama = pytest.mark.skipif(not ollama_is_running(), reason="Ollama server is not running")


# --- Evaluation helpers (no model needed) ---

def test_eval_set_loads_with_in_scope_split():
    questions = load_questions()
    assert len(questions) == 40
    assert questions[0].id == "Q01"  # the CSV's byte-order mark must not leak into the first column
    assert [q.id for q in questions if not q.in_scope] == ["Q35", "Q36", "Q37", "Q40"]


def test_first_hit_rank_returns_rank_of_first_expected_source():
    assert first_hit_rank((NEW,), ["a.md", NEW, NEW], superseded=set()) == 2
    assert first_hit_rank((NEW,), ["a.md", "b.md"], superseded=set()) is None


def test_superseded_source_never_counts_as_a_hit():
    assert first_hit_rank((NEW, OLD), [OLD, "a.md"], superseded={OLD}) is None
    assert first_hit_rank((NEW, OLD), [OLD, NEW], superseded={OLD}) == 2


def test_collection_name_is_safe_and_per_model():
    assert collection_name("bge-m3") == "bge_m3"
    assert collection_name("nomic-embed-text:latest") == "nomic_embed_text_latest"


# --- Vector search against a real (temporary) index ---

@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    store = open_store(tmp_path_factory.mktemp("qdrant"))
    build_vector_index(store, chunk_documents(load_documents(DATA_DIR)))
    yield Retriever(store)
    store.close()


@needs_ollama
def test_search_returns_k_results_best_first(retriever):
    results = retriever.vector_search("How long must a password be?", k=5)
    assert len(results) == 5
    assert results[0].chunk.source == "it_security_policy.md"
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


@needs_ollama
def test_english_question_finds_bangla_document(retriever):
    results = retriever.vector_search("What time does the return office bus leave?", k=5)
    assert results[0].chunk.source == "office_transport_canteen_bn.md"


@needs_ollama
def test_error_code_question_finds_error_codes_file(retriever):
    sources = [r.chunk.source for r in retriever.vector_search("What does error ND-1042 mean?", k=5)]
    assert "nodidesk_error_codes.md" in sources
