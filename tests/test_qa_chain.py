"""Tests for src/qa_chain.py.

The LLM call itself is mocked (a FakeLLM standing in for ChatAnthropic) so
these tests run instantly, with no API key and no cost. Retrieval is
real — real sample docs, real embeddings, real temp Chroma DB — since
what we're actually verifying is that qa_chain builds the right prompt
FROM real retrieved chunks, and handles the LLM boundary correctly.

Run from the rag-document-qa/ directory with:  .venv/bin/python -m pytest
"""

from pathlib import Path

import src.qa_chain as qa_chain
from src.chunker import chunk_documents
from src.config import settings
from src.loader import load_document
from src.qa_chain import answer_question
from src.vectorstore import ingest_documents

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


class FakeLLM:
    """Stands in for ChatAnthropic. Records what it was called with."""

    def __init__(self, content: str = "Brazil.", raise_exc: Exception | None = None):
        self.content = content
        self.raise_exc = raise_exc
        self.last_messages = None

    def invoke(self, messages):
        self.last_messages = messages
        if self.raise_exc:
            raise self.raise_exc
        return type("Response", (), {"content": self.content})()


def _ingest_sample_docs(monkeypatch, tmp_path, collection_name: str):
    monkeypatch.setattr(settings, "persist_directory", str(tmp_path))
    monkeypatch.setattr(settings, "collection_name", collection_name)
    docs = load_document(SAMPLES / "coffee_history.pdf") + load_document(
        SAMPLES / "notes.txt"
    )
    ingest_documents(chunk_documents(docs))


def test_no_context_skips_llm_and_returns_i_dont_know(tmp_path, monkeypatch):
    # Fresh, empty collection -- nothing has been ingested.
    monkeypatch.setattr(settings, "persist_directory", str(tmp_path))
    monkeypatch.setattr(settings, "collection_name", "test_qa_empty")

    result = answer_question("Who invented espresso?")

    assert result.text == "I don't know based on this document."
    assert result.sources == []


def test_prompt_is_grounded_and_context_is_labeled_with_source(
    tmp_path, monkeypatch
):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_qa_prompt")
    fake = FakeLLM(content="Luigi Bezzera patented it in 1901.")
    monkeypatch.setattr(qa_chain, "get_llm", lambda: fake)

    answer_question("Who patented an early espresso machine?", k=2)

    system_message, human_message = fake.last_messages
    assert "ONLY the context" in system_message.content
    assert "I don't know based on this document" in system_message.content
    assert "[Source 1: coffee_history.pdf, page 3]" in human_message.content
    assert "Question: Who patented an early espresso machine?" in human_message.content


def test_answer_question_returns_the_llms_response_text(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_qa_response")
    fake = FakeLLM(content="Luigi Bezzera patented an early espresso machine in 1901.")
    monkeypatch.setattr(qa_chain, "get_llm", lambda: fake)

    result = answer_question("Who patented an early espresso machine?", k=2)

    assert result.text == "Luigi Bezzera patented an early espresso machine in 1901."


def test_sources_come_from_retrieval_metadata_not_the_llm(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_qa_sources")
    # The fake LLM's text claims a source that doesn't exist. If our
    # sources list ever picked this up, that would mean citations are
    # being parsed out of the LLM's own words -- exactly what the roadmap
    # says NOT to do (a second chance for the model to hallucinate a wrong
    # citation, on top of the answer itself).
    fake = FakeLLM(content="According to made_up_file.pdf, page 99, ...")
    monkeypatch.setattr(qa_chain, "get_llm", lambda: fake)

    result = answer_question("Who patented an early espresso machine?", k=2)

    assert len(result.sources) == 2
    top_source = result.sources[0]
    assert top_source.source == "coffee_history.pdf"
    assert top_source.page == 3
    assert 0.0 <= top_source.score <= 1.0
    assert top_source.snippet.startswith("A Short History of Coffee - Page 3")
    assert all(s.source != "made_up_file.pdf" for s in result.sources)


def test_llm_failure_returns_a_clean_message_and_no_sources(tmp_path, monkeypatch):
    _ingest_sample_docs(monkeypatch, tmp_path, "test_qa_error")
    fake = FakeLLM(raise_exc=TimeoutError("connection timed out"))
    monkeypatch.setattr(qa_chain, "get_llm", lambda: fake)

    result = answer_question("Who patented an early espresso machine?")

    assert "couldn't get an answer" in result.text
    assert "TimeoutError" in result.text
    assert result.sources == []
