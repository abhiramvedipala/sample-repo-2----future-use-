"""Document loading: turn a file on disk into LangChain Document objects.

A Document is LangChain's basic unit of text. It has two fields:
  .page_content — the text itself
  .metadata     — a dict describing where that text came from

Everything downstream (chunking, embedding, retrieval, citations) passes
these Document objects along, so the metadata we attach HERE is what makes
citations possible LATER. We normalize it to exactly two keys:
  "source" — the file's name, e.g. "coffee_history.pdf"
  "page"   — 1-based page number (PDFs only; plain text has no pages)
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_document(path: str | Path) -> list[Document]:
    """Load a PDF or .txt file into a list of Documents.

    A PDF yields one Document per page; a .txt file yields one Document
    total. Raises ValueError for unsupported extensions and
    FileNotFoundError for missing files.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type {suffix!r}; expected one of "
            f"{sorted(SUPPORTED_EXTENSIONS)}"
        )
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    if suffix == ".pdf":
        raw_docs = PyPDFLoader(str(path)).load()
    else:
        raw_docs = TextLoader(str(path), encoding="utf-8").load()

    return [_normalize(doc, path) for doc in raw_docs]


def _normalize(doc: Document, path: Path) -> Document:
    # Loaders attach extra metadata we don't need (full file path, PDF
    # producer software, etc.). Rebuild it with only what citations use.
    #
    # PyPDFLoader numbers pages from 0; humans count from 1, so convert
    # here, once, instead of remembering "+1" everywhere downstream.
    # Text files get no "page" key at all rather than a fake value
    # (ChromaDB metadata also can't store None).
    metadata: dict = {"source": path.name}
    if "page" in doc.metadata:
        metadata["page"] = doc.metadata["page"] + 1
    return Document(page_content=doc.page_content, metadata=metadata)
