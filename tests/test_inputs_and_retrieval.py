from pathlib import Path

import pytest

from rag.chunking import chunk_documents
from rag.ingestion import load_documents, load_questions
from rag.io import write_json
from rag.retrieval import TfidfRetriever


def test_recursive_ingestion_preserves_source_and_ignores_other_files(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    text = "# Café\r\nAuthentication ✅\r\nSecond line.\n"
    (nested / "policy.MD").write_bytes(text.encode("utf-8"))
    (tmp_path / "extra.txt").write_text("Another document.", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("not a document", encoding="utf-8")
    documents = load_documents(tmp_path)
    assert [d["path"] for d in documents] == ["extra.txt", "nested/policy.MD"]
    assert documents[1]["text"] == text
    assert load_documents(tmp_path) == documents


def test_offsets_overlap_stability_and_no_redundant_tail():
    docs = [{"doc_id": "one", "text": "abcdefghijéklmnop"}]
    chunks = chunk_documents(docs, chunk_size=7, overlap=2)
    assert [(c["start_char"], c["end_char"]) for c in chunks] == [(0, 7), (5, 12), (10, 17)]
    assert all(c["text"] == docs[0]["text"][c["start_char"]:c["end_char"]] for c in chunks)
    assert chunks == chunk_documents(docs, 7, 2)
    assert chunks == chunk_documents(docs + [{"doc_id": "two", "text": "unrelated"}], 7, 2)[:3]
    changed = chunk_documents([{"doc_id": "one", "text": "Abcdefghijéklmnop"}], 7, 2)
    assert changed[0]["chunk_id"] != chunks[0]["chunk_id"]
    assert changed[1:] == chunks[1:]
    assert len(chunk_documents([{"doc_id": "one", "text": "1234567"}], 7, 2)) == 1
    assert chunk_documents([{"doc_id": "empty", "text": " \n"}], 7, 2) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_documents([], size, overlap)


@pytest.mark.parametrize("value", [
    {}, [{"id": 1}], [{"id": True, "question": "Q?"}],
    [{"id": 1, "question": " "}], [{"id": [], "question": "Q?"}],
    [{"id": 1, "question": "A?"}, {"id": 1, "question": "B?"}],
])
def test_invalid_question_schema(tmp_path, value):
    path = tmp_path / "questions.json"
    write_json(path, value)
    with pytest.raises(ValueError):
        load_questions(path)


def test_missing_or_no_documents(tmp_path):
    with pytest.raises(ValueError):
        load_documents(tmp_path / "missing")
    with pytest.raises(ValueError):
        load_documents(tmp_path)


def test_retrieval_ranks_runtime_content_and_caps_results():
    chunks = chunk_documents([
        {"doc_id": "b", "text": "Bananas are yellow tropical fruit."},
        {"doc_id": "a", "text": "Access tokens authenticate API requests."},
        {"doc_id": "c", "text": "Webhook delivery logs last seven days."},
        {"doc_id": "d", "text": "Invoices arrive monthly."},
    ])
    retriever = TfidfRetriever(chunks)
    questions = [{"id": "random", "question": "How do access tokens authenticate requests?"}]
    result = retriever.retrieve(questions)[0]
    assert result["retrieved_chunks"][0]["doc_id"] == "a"
    scores = [c["score"] for c in result["retrieved_chunks"]]
    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)
    assert result == retriever.retrieve(questions)[0]
    assert "tokens" in retriever.describe()["vocabulary"]


@pytest.mark.parametrize("texts", [[], ["the and or"], ["!!!"]])
def test_empty_vocabulary_and_no_overlap_are_safe(texts):
    chunks = chunk_documents([{"doc_id": str(i), "text": t} for i, t in enumerate(texts)])
    result = TfidfRetriever(chunks).retrieve([{"id": 1, "question": "quasar"}])[0]
    assert len(result["retrieved_chunks"]) == len(chunks)
    assert all(c["score"] == 0 for c in result["retrieved_chunks"])
