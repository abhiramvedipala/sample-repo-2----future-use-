# PROJECT LOG — RAG-Based Document Q&A Assistant

> **This file is the project's working memory.** Sessions on different devices
> don't share context, so every session starts by reading this file and the
> recent git log, then confirming the state with Abhiram before continuing.
> Update this file after every step.

## What we're building

A Streamlit app where a user uploads a document (PDF or text), the app splits
it into chunks, embeds those chunks into a ChromaDB vector database, and then
answers natural-language questions about the document — citing which part of
the document each answer came from.

**Stack:** Python · LangChain · ChromaDB · Claude (or OpenAI) API · Streamlit

## Progress checklist

- [x] **Step 1 — Repo & project structure** (2026-07-03)
  - Scaffolded `rag-document-qa/` with `src/`, `data/sample_docs/`,
    `requirements.txt`, `.env.example`, README stub, this log
  - Added Python entries to the root `.gitignore`
  - Added root `CLAUDE.md` so future Claude sessions auto-read this log
- [x] **Step 2 — Document loading** (2026-07-03)
  - Reconciled structure with the full roadmap: `app/`, `tests/`, `data/samples/`
  - Generated sample docs: `coffee_history.pdf` (3 pages, distinct facts per
    page — makes retrieval verifiable later) and `notes.txt`
  - `src/loader.py`: `load_document()` → PyPDFLoader (one Document per page)
    or TextLoader; metadata normalized to `{"source": filename, "page": 1-based}`
    (txt files get no `page` key)
  - `tests/test_loader.py`: 5 tests, all passing
    (run with `.venv/bin/python -m pytest` from `rag-document-qa/`)
  - Pinned installed deps in requirements.txt
- [x] **Step 3 — Chunking** (2026-07-03)
  - `src/config.py`: first `Settings` (pydantic-settings), loads
    `chunk_size`/`chunk_overlap` from `.env` with defaults 1000/200
  - `src/chunker.py`: `chunk_documents()` wraps
    `RecursiveCharacterTextSplitter`, `add_start_index=True` so every chunk
    knows its exact character offset in the source page
  - `tests/test_chunker.py`: 6 passing tests, including one real nuance
    found while testing — overlap is best-effort (splitter won't break a
    sentence mid-word to satisfy it), so a boundary can occasionally have
    zero overlap; verified only whitespace is ever skipped, never content
  - All 11 tests (loader + chunker) passing
- [ ] Step 4 — Embeddings + ChromaDB (store chunks as vectors)
- [ ] Step 5 — Retrieval (find relevant chunks for a question)
- [ ] Step 6 — Answer generation with citations (LLM call)
- [ ] Step 7 — Streamlit UI
- [ ] Step 8 — Polish: README, sample docs, error handling

*(Steps 2–8 are a rough map, not a contract — we may reorder or split them.)*

## Currently in progress

Nothing — Step 3 is complete and pushed.

## Next step

**Step 4: Embeddings + vector store (`src/vectorstore.py`).** Turn chunks
into embeddings and store them in a persistent ChromaDB collection. Add
`persist_directory` and embedding-model settings to `config.py`. Ingest
must be idempotent (deterministic IDs from hash of source+page+chunk
index) so re-uploading the same file doesn't duplicate chunks.

## Decisions made (and why)

| Date | Decision | Why |
|------|----------|-----|
| 2026-07-03 | Project lives in `rag-document-qa/` subdirectory of the existing `ai-educuation-tech` repo | This session is scoped to this repo only. Keeping the project self-contained in one folder means it can be lifted into its own dedicated GitHub repo later (recommended for portfolio polish). |
| 2026-07-03 | `requirements.txt` instead of Poetry/pyproject.toml | Simplest dependency format; one less tool to learn. Easy to explain in an interview. Can migrate later if needed. |
| 2026-07-03 | Flat `src/` package, no framework scaffolding | The app is small (~5 modules). Deep nesting would be cargo-culting; we add structure only when a file gets crowded. |
| 2026-07-03 | Secrets go in `.env` (gitignored), documented by `.env.example` | Standard practice: API keys must never be committed. `.env.example` shows *which* variables are needed without revealing values. |
| 2026-07-03 | Keep `langchain-community` for loaders despite its deprecation warning | Checked PyPI: no standalone replacement package for PyPDFLoader/TextLoader exists yet. It still works; migrating later is a one-line import change. |
| 2026-07-03 | Loader normalizes metadata to `source` (filename) + `page` (1-based) only | Citations need exactly these two. Converting pypdf's 0-based page once at the boundary avoids "+1" scattered downstream. Txt files omit `page` (ChromaDB can't store None). |
| 2026-07-03 | `config.py` deferred to Step 3 | No code reads any setting yet; chunk_size/overlap will be its first real consumers. |
| 2026-07-03 | Sample PDF has distinct facts per page | Lets us ask a test question later and *know* which page retrieval should return — retrieval quality becomes verifiable by eye. |
| 2026-07-03 | `config.py` fields added incrementally, one step at a time | Only `chunk_size`/`chunk_overlap` exist so far because they're the only settings anything reads. Adding unused fields (top_k, model name) now would be speculative config with no consumer — same reasoning as deferring config.py itself in Step 2. |
| 2026-07-03 | `add_start_index=True` on the splitter | Free flag, gives every chunk an exact character offset in its source page — strengthens the citation metadata from Step 2 at no extra cost. |

## Session-start ritual (for Claude)

1. Read this file top to bottom.
2. Run `git log --oneline -10` to see recent commits.
3. Summarize where we left off and confirm with Abhiram before writing code.
4. Work **one step at a time**, explain new concepts before using them,
   commit + push after every meaningful step, and update this file.
