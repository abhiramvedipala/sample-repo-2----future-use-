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
- [ ] Step 2 — Document loading (read PDF/text into memory)
- [ ] Step 3 — Chunking (split documents into pieces)
- [ ] Step 4 — Embeddings + ChromaDB (store chunks as vectors)
- [ ] Step 5 — Retrieval (find relevant chunks for a question)
- [ ] Step 6 — Answer generation with citations (LLM call)
- [ ] Step 7 — Streamlit UI
- [ ] Step 8 — Polish: README, sample docs, error handling

*(Steps 2–8 are a rough map, not a contract — we may reorder or split them.)*

## Currently in progress

Nothing — Step 1 is complete and pushed.

## Next step

**Step 2: Document loading.** Write the first real code: a function that takes
a file path (PDF or .txt) and returns its text, using LangChain's document
loaders. We'll also pick a sample document to test with.

## Decisions made (and why)

| Date | Decision | Why |
|------|----------|-----|
| 2026-07-03 | Project lives in `rag-document-qa/` subdirectory of the existing `ai-educuation-tech` repo | This session is scoped to this repo only. Keeping the project self-contained in one folder means it can be lifted into its own dedicated GitHub repo later (recommended for portfolio polish). |
| 2026-07-03 | `requirements.txt` instead of Poetry/pyproject.toml | Simplest dependency format; one less tool to learn. Easy to explain in an interview. Can migrate later if needed. |
| 2026-07-03 | Flat `src/` package, no framework scaffolding | The app is small (~5 modules). Deep nesting would be cargo-culting; we add structure only when a file gets crowded. |
| 2026-07-03 | Secrets go in `.env` (gitignored), documented by `.env.example` | Standard practice: API keys must never be committed. `.env.example` shows *which* variables are needed without revealing values. |

## Session-start ritual (for Claude)

1. Read this file top to bottom.
2. Run `git log --oneline -10` to see recent commits.
3. Summarize where we left off and confirm with Abhiram before writing code.
4. Work **one step at a time**, explain new concepts before using them,
   commit + push after every meaningful step, and update this file.
