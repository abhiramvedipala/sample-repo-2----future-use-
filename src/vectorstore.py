"""Embeddings + vector store: turn chunks into vectors, store them in Chroma.

An embedding is a list of numbers (e.g. 384 floats) that represents the
MEANING of a piece of text. Two chunks about similar topics end up as two
points that sit close together in that 384-dimensional space, even if they
don't share a single word ("espresso machine" and "brewing device" land
near each other). "Closeness" is usually measured with cosine similarity:
imagine each embedding as an arrow from the origin; cosine similarity
looks at the ANGLE between two arrows, not their length, and reports a
score from -1 (opposite meaning) to 1 (identical meaning). This is what
lets Step 5 search "by meaning" instead of by exact keyword match.

ChromaDB is the database that stores these vectors on disk and can
quickly find the ones closest to a new query vector. We use it in
PERSISTENT mode (persist_directory in config.py): without persistence,
every embedding would be recomputed from scratch — and re-billed, if using
a paid API — each time the app restarts. A real app ingests a document
once and answers questions against it for days or weeks after.
"""

import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import settings


def get_embedding_function() -> Embeddings:
    """Build the embedding model chosen by settings.embedding_provider.

    Local (sentence-transformers): downloads a small open-source model once
    and runs it on this machine — free, no API key, no per-call cost, no
    network needed after the first download. Quality is good but a notch
    below OpenAI's model on nuanced/technical text.

    OpenAI (text-embedding-3-small): a hosted API call per chunk. Higher
    embedding quality and no local compute/disk cost for the model itself,
    but it costs a small amount per token and requires an API key + network
    access at ingest time.

    The `openai` import is deferred into its branch so a "local"-only setup
    never needs the `langchain-openai` package installed at all.
    """
    if settings.embedding_provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.local_embedding_model)

    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )

    raise ValueError(
        f"Unknown embedding_provider {settings.embedding_provider!r}; "
        "expected 'local' or 'openai'"
    )


def get_vectorstore() -> Chroma:
    """Open (or create) the persistent Chroma collection configured in .env."""
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embedding_function(),
        persist_directory=settings.persist_directory,
        # Chroma's default distance metric is raw Euclidean ("l2"), not the
        # cosine similarity we taught in Step 4 — and it's set once, at
        # collection creation, not per-query. Pinning it to "cosine" here
        # means the scores retriever.py hands back later are the same
        # cosine similarity concept end to end, not a different metric that
        # happens to also rank results.
        collection_metadata={"hnsw:space": "cosine"},
    )


def chunk_id(chunk: Document) -> str:
    """Deterministic ID for a chunk, derived from what it IS, not a counter.

    Same source file + same page + same character offset -> same ID, every
    time, on every device. That determinism is what makes ingestion
    idempotent: re-uploading a file recomputes the same IDs, and Chroma
    upserts by ID rather than appending, so nothing gets duplicated.
    (A random or auto-incrementing ID would defeat this — the whole point
    is that the ID is a pure function of the chunk's identity.)
    """
    key = f"{chunk.metadata['source']}|{chunk.metadata.get('page', '')}|{chunk.metadata['start_index']}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest_documents(chunks: list[Document]) -> dict[str, int]:
    """Embed and store chunks. Safe to call repeatedly with the same chunks.

    Returns {"new": n, "updated": m} so callers (and our own eyes, in the
    demo below) can see idempotency working rather than take it on faith.
    """
    store = get_vectorstore()
    ids = [chunk_id(c) for c in chunks]

    already_present = set(store.get(ids=ids)["ids"])
    new_count = sum(1 for i in ids if i not in already_present)
    updated_count = len(ids) - new_count

    store.add_documents(chunks, ids=ids)
    return {"new": new_count, "updated": updated_count}


def document_count() -> int:
    """How many chunks are currently stored.

    Used by the UI (Step 8) to know whether anything has been ingested yet
    — checking the real persistent store rather than a Streamlit
    session_state flag, since the store (unlike session state) survives
    an app restart. `include=[]` skips fetching embeddings/text/metadata
    for every chunk since we only need the count.
    """
    store = get_vectorstore()
    return len(store.get(include=[])["ids"])
