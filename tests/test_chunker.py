"""Tests for src/chunker.py.

Run from the rag-document-qa/ directory with:  .venv/bin/python -m pytest
"""

from pathlib import Path

from langchain_core.documents import Document

from src.chunker import chunk_documents
from src.loader import load_document

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_small_chunk_size_splits_a_page_into_multiple_chunks():
    docs = load_document(SAMPLES / "coffee_history.pdf")
    page_one = [docs[0]]  # ~600 characters of text

    chunks = chunk_documents(page_one, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.page_content) <= 200


def test_chunking_preserves_source_and_page_metadata():
    docs = load_document(SAMPLES / "coffee_history.pdf")
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > len(docs)  # confirms splitting actually happened
    for chunk in chunks:
        assert chunk.metadata["source"] == "coffee_history.pdf"
        assert chunk.metadata["page"] in {1, 2, 3}
        assert isinstance(chunk.metadata["start_index"], int)


def test_overlap_repeats_shared_words_between_consecutive_chunks():
    # RecursiveCharacterTextSplitter snaps to natural boundaries (paragraph,
    # sentence, word) rather than cutting at an exact character count, so
    # overlap is best-effort: if a single sentence is longer than
    # chunk_overlap, the splitter may back up zero words at that boundary
    # rather than split a sentence mid-word. Space-separated synthetic text
    # (short "words", no sentences) removes that variability and shows the
    # overlap guarantee cleanly.
    text = " ".join(f"word{i}" for i in range(40))
    doc = Document(page_content=text, metadata={"source": "synthetic.txt"})

    chunks = chunk_documents([doc], chunk_size=50, chunk_overlap=20)

    assert len(chunks) > 1
    for first, second in zip(chunks, chunks[1:]):
        shared = set(first.page_content.split()) & set(second.page_content.split())
        assert shared, "consecutive chunks should share at least one word"


def test_chunk_boundaries_never_drop_non_whitespace_content():
    docs = load_document(SAMPLES / "coffee_history.pdf")
    page_one = [docs[0]]
    original_text = page_one[0].page_content

    chunks = chunk_documents(page_one, chunk_size=200, chunk_overlap=50)

    # At a boundary with no overlap, the splitter still consumes the
    # separator character itself (e.g. the space/newline it split on), so
    # start_index can tick past the previous chunk's end by a character or
    # two. That's fine — it's whitespace, not lost content. Assert the
    # *stronger* thing that actually matters: nothing but whitespace is
    # ever skipped between chunks.
    for first, second in zip(chunks, chunks[1:]):
        first_end = first.metadata["start_index"] + len(first.page_content)
        gap = original_text[first_end : second.metadata["start_index"]]
        assert gap.strip() == "", f"non-whitespace content dropped: {gap!r}"


def test_large_chunk_size_keeps_short_page_as_one_chunk():
    docs = load_document(SAMPLES / "notes.txt")

    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)

    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "notes.txt"


def test_defaults_come_from_config_when_not_overridden():
    docs = load_document(SAMPLES / "coffee_history.pdf")

    default_chunks = chunk_documents(docs)
    explicit_chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)

    assert len(default_chunks) == len(explicit_chunks)
