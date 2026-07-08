"""Tests for src/vectorstore.py.

These exercise the real local embedding model and a real (temporary)
Chroma database — no mocking — because idempotency and similarity are
exactly the behaviors we can't trust without seeing them actually happen.

Run from the rag-document-qa/ directory with:  .venv/bin/python -m pytest
"""

from langchain_core.documents import Document

from src.config import settings
from src.vectorstore import chunk_id, document_count, get_vectorstore, ingest_documents


def _sample_chunks() -> list[Document]:
    return [
        Document(
            page_content="Brazil is the world's largest coffee producer.",
            metadata={"source": "coffee_history.pdf", "page": 3, "start_index": 0},
        ),
        Document(
            page_content="Tea originated in southwest China.",
            metadata={"source": "notes.txt", "start_index": 0},
        ),
    ]


def test_chunk_id_is_deterministic_and_metadata_sensitive():
    a = Document(page_content="x", metadata={"source": "f.txt", "start_index": 0})
    b = Document(page_content="x", metadata={"source": "f.txt", "start_index": 0})
    c = Document(page_content="x", metadata={"source": "f.txt", "start_index": 40})

    assert chunk_id(a) == chunk_id(b)  # same identity -> same id
    assert chunk_id(a) != chunk_id(c)  # different chunk -> different id


def test_ingest_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "persist_directory", str(tmp_path))
    monkeypatch.setattr(settings, "collection_name", "test_idempotent")
    chunks = _sample_chunks()

    first = ingest_documents(chunks)
    assert first == {"new": 2, "updated": 0}

    second = ingest_documents(chunks)  # simulate re-uploading the same file
    assert second == {"new": 0, "updated": 2}

    store = get_vectorstore()
    assert store._collection.count() == 2  # still 2, not 4 — no duplication


def test_semantic_search_finds_meaning_not_just_keywords(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "persist_directory", str(tmp_path))
    monkeypatch.setattr(settings, "collection_name", "test_semantic")
    ingest_documents(_sample_chunks())

    store = get_vectorstore()
    # Query shares zero words with the coffee chunk, but the same topic.
    results = store.similarity_search("Which country grows the most coffee beans?", k=1)

    assert results[0].metadata["source"] == "coffee_history.pdf"


def test_document_count_reflects_the_persistent_store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "persist_directory", str(tmp_path))
    monkeypatch.setattr(settings, "collection_name", "test_count")

    assert document_count() == 0  # nothing ingested yet

    ingest_documents(_sample_chunks())

    assert document_count() == 2

    ingest_documents(_sample_chunks())  # re-ingest same chunks (upsert)

    assert document_count() == 2  # still 2, not 4
