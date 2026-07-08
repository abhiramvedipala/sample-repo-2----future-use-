"""Tests for src/loader.py.

Run from the rag-document-qa/ directory with:  .venv/bin/python -m pytest
"""

from pathlib import Path

import pytest

from src.loader import load_document

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_pdf_loads_one_document_per_page():
    docs = load_document(SAMPLES / "coffee_history.pdf")
    assert len(docs) == 3


def test_pdf_documents_carry_citation_metadata():
    docs = load_document(SAMPLES / "coffee_history.pdf")
    for page_number, doc in enumerate(docs, start=1):
        assert doc.metadata["source"] == "coffee_history.pdf"
        assert doc.metadata["page"] == page_number  # 1-based
        assert doc.page_content.strip(), "page should not be empty"


def test_txt_loads_single_document_without_page_key():
    docs = load_document(SAMPLES / "notes.txt")
    assert len(docs) == 1
    assert docs[0].metadata == {"source": "notes.txt"}
    assert "Camellia sinensis" in docs[0].page_content


def test_unsupported_extension_raises(tmp_path):
    bogus = tmp_path / "report.docx"
    bogus.write_text("not really a docx")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(bogus)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_document(SAMPLES / "does_not_exist.pdf")
