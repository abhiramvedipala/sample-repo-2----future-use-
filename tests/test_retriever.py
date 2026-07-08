"""Tests for src/retriever.py.

Real pipeline end to end (loader -> chunker -> vectorstore -> retriever)
against the actual sample PDF, in a temporary Chroma DB. No mocking —
retrieval quality is exactly the thing we can't trust without seeing it
actually happen.

Run from the rag-document-qa/ directory with:  .venv/bin/python -m pytest
"""

from pathlib import Path

from src.chunker import chunk_documents
from src.config import settings
from src.loader import load_document
from src.retriever import retrieve
from src.vectorstore import ingest_documents

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def _ingest_sample_docs(monkeypatch, tmp_path, collection_name: str):
    monkeypatch.setattr(settings, "persist_directory", str(tmp_path))
    monkeypatch.setattr(settings, "collection_name", collection_name)
    docs = load_document(SAMPLES / "coffee_history.pdf") + load_document(
        SAMPLES / "notes.txt"
    )
    ingest_documents(chunk_documents(docs))


def test_retrieve_finds_the_right_page_by_meaning_not_keywords(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_retrieve_meaning")

    # Shares almost no words with page 3's text ("Luigi Bezzera patented an
    # early espresso machine in 1901") but is clearly the same topic.
    results = retrieve("Who built the first espresso machine?", k=2)

    top_doc, top_score = results[0]
    assert top_doc.metadata["source"] == "coffee_history.pdf"
    assert top_doc.metadata["page"] == 3
    assert 0.0 <= top_score <= 1.0


def test_k_controls_how_many_chunks_come_back(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_retrieve_k")

    assert len(retrieve("coffee", k=1)) == 1
    assert len(retrieve("coffee", k=3)) == 3


def test_default_k_comes_from_settings(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_retrieve_default_k")
    monkeypatch.setattr(settings, "top_k", 2)

    assert len(retrieve("coffee")) == 2


def test_results_are_sorted_most_relevant_first(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_retrieve_sorted")

    results = retrieve("Where did coffee originate?", k=4)
    scores = [score for _, score in results]

    assert scores == sorted(scores, reverse=True)
