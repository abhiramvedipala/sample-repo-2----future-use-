"""Chunking: split loaded Documents into smaller, overlapping pieces.

Why chunk at all: an LLM answers questions using only the text we hand it
in the prompt (Step 6), and a whole document is usually too big and too
unfocused to hand over. So instead we split each Document into small
pieces, embed each piece separately (Step 4), and at question time
retrieve only the few pieces that actually look relevant (Step 5). Chunk
size is the knob that controls how "small" those pieces are.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings


def chunk_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split Documents into chunks, carrying their metadata forward.

    chunk_size/chunk_overlap default to config settings but can be
    overridden per-call (tests use this to check behavior at other sizes
    without touching global config).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
        chunk_overlap=(
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        ),
        # Records where in the original page_content each chunk starts, as
        # metadata["start_index"]. Free from the splitter, and it's exactly
        # the kind of "exactly where this came from" detail our citation
        # metadata (Step 2) is meant to carry.
        add_start_index=True,
    )
    return splitter.split_documents(docs)
