"""Retrieval: given a question, find the k most relevant chunks.

This is the "R" in RAG (Retrieval-Augmented Generation). No LLM is
involved here at all — this module just does a similarity search over the
vectors stored in Step 4 and hands back whichever chunks are closest in
meaning to the question. Step 6 is what actually asks an LLM to read
those chunks and answer.
"""

from langchain_core.documents import Document

from src.config import settings
from src.vectorstore import get_vectorstore


def retrieve(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Return the k chunks most similar to `query`, each with its score.

    Score is cosine similarity in roughly [0, 1] for this model (1 = same
    meaning, 0 = unrelated) — see get_vectorstore()'s "hnsw:space": "cosine"
    setting, which is what makes that comparison meaningful instead of an
    arbitrary distance number.

    k defaults to settings.top_k. Passing it explicitly (as the demo below
    does) makes it easy to see how result quality changes as k changes.
    """
    store = get_vectorstore()
    return store.similarity_search_with_relevance_scores(
        query, k=k if k is not None else settings.top_k
    )
