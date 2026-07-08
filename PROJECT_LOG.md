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
- [x] **Step 4 — Embeddings + vector store** (2026-07-03)
  - `src/config.py`: added `embedding_provider` ("local"/"openai"),
    `local_embedding_model`, `openai_embedding_model`, `openai_api_key`,
    `persist_directory`, `collection_name`
  - `src/vectorstore.py`: `get_embedding_function()` (swappable local
    sentence-transformers vs OpenAI, openai import deferred so it's not a
    hard dependency), `get_vectorstore()` (persistent Chroma), `chunk_id()`
    (deterministic sha256 of source+page+start_index), `ingest_documents()`
    (idempotent upsert, reports `{"new": n, "updated": m}`)
  - `tests/test_vectorstore.py`: 3 passing tests using the real local model
    and a real temp Chroma DB (no mocking) — deterministic IDs, idempotent
    re-ingest (verified count stays constant), semantic search (query
    shares no words with source text, still retrieves the right chunk)
  - Verified empirically (not assumed) that LangChain's `Chroma.add_documents`
    upserts by ID rather than erroring/duplicating on repeat IDs
  - Live demo run end-to-end: printed a real 384-dim embedding vector,
    ingested sample docs twice, confirmed vector count didn't grow
  - All 14 tests (loader + chunker + vectorstore) passing
- [x] **Step 5 — Retrieval** (2026-07-03)
  - `src/config.py`: added `top_k` (default 4)
  - `src/retriever.py`: `retrieve(query, k=None)` wraps
    `similarity_search_with_relevance_scores`, returns `[(Document, score)]`
  - **Fixed a real gap found while building this step**: `src/vectorstore.py`'s
    `get_vectorstore()` didn't pin a distance metric, so Chroma defaulted to
    raw Euclidean ("l2") — not the cosine similarity we taught in Step 4.
    Asking for "relevance scores" on top of that produced values outside
    [0, 1] with a warning. Fixed by passing
    `collection_metadata={"hnsw:space": "cosine"}` at collection creation,
    confirmed empirically (scores now land in [0, 1], no warning)
  - `tests/test_retriever.py`: 4 passing tests — retrieves the right page by
    meaning (query shares no words with source text), `k` controls result
    count, default `k` reads from `settings.top_k`, results sorted by score
  - Live demo: real question ("Who invented the espresso machine?", doc only
    ever says "patented") against the sample docs — top result scored 0.67
    vs. 0.21–0.44 for unrelated chunks, a clear separation a later
    relevance-threshold step could use to filter noise
  - All 18 tests (loader + chunker + vectorstore + retriever) passing
- [x] **Step 6 — Grounded answer generation** (2026-07-06)
  - `src/config.py`: added `anthropic_api_key`, `llm_model` (default
    `claude-haiku-4-5-20251001` — fast/cheap, sufficient for grounded
    extractive Q&A over short documents), `llm_temperature` (0.0),
    `llm_timeout_seconds` (30)
  - `src/qa_chain.py`: `answer_question(question, k=None)` — retrieves
    chunks (Step 5), builds a source/page-labeled context block, sends a
    strict grounding system prompt + context + question to Claude via
    `langchain-anthropic`, returns the answer text. Empty retrieval skips
    the LLM call entirely (no context = nothing to ground on). Network/API
    errors are caught broadly (deliberate — this is a third-party network
    boundary) and turned into a message a user can act on, not a traceback
  - Return value is answer text only for now — Step 7 will restructure
    this into answer + machine-readable sources; keeping this step
    strictly to grounding/generation, not citations, per the "one step at
    a time" plan
  - No Anthropic API key was available in this environment yet, so the LLM
    call itself is mocked (`FakeLLM`) in `tests/test_qa_chain.py` — 4
    passing tests verify the grounding system prompt, the labeled context
    block, that the LLM's response text is returned, and clean error
    handling on failure. **Still needs one live end-to-end run with a real
    key before this step is considered fully verified** — flagged to
    Abhiram, deferred to whenever a key is available
  - All 22 tests (loader + chunker + vectorstore + retriever + qa_chain)
    passing
- [x] **Step 7 — Citations** (2026-07-06)
  - `src/qa_chain.py`: `answer_question()` now returns an `Answer` dataclass
    (`text: str`, `sources: list[Source]`) instead of a plain string.
    `Source` = `{source, page, snippet, score}`, built by `_build_sources()`
    straight from retrieval metadata — never parsed or trusted from the
    LLM's own generated text. `SNIPPET_MAX_CHARS = 300` caps the citation
    snippet length (a display constant, not a `config.py` setting — no
    real reason to tune it)
  - `tests/test_qa_chain.py`: updated for the new return shape (5 passing
    tests total). Added
    `test_sources_come_from_retrieval_metadata_not_the_llm`: the fake LLM's
    text claims a bogus source, and the test proves `result.sources` is
    unaffected by that — sources are computed purely from retrieval,
    independent of whatever the model says
  - Live demo (mocked LLM, same reason as Step 6 — no real key yet): asked
    "Who patented an early espresso machine?", got back an answer plus 2
    machine-readable sources (`coffee_history.pdf` pages 3 and 1, with
    scores and text snippets) — exactly the shape Step 8's UI will render
  - All 23 tests (loader + chunker + vectorstore + retriever + qa_chain)
    passing
- [ ] Step 8 — Streamlit UI
- [ ] Step 9 — Polish: README, sample docs, error handling

*(Steps 2–9 are a rough map, not a contract — we may reorder or split them.)*

## Currently in progress

Steps 6 and 7's code is complete, tested (mocked LLM), and pushed.
**Outstanding:** a live end-to-end run with a real `ANTHROPIC_API_KEY`
hasn't happened yet — do that before fully closing out Steps 6 and 7,
whenever a key is available on whichever device we're on.

## Next step

**Step 8: Streamlit UI (`app/main.py`).** File uploader (PDF/txt, with
type/size validation) → "ingest" button with a spinner → chat-style Q&A
using `st.chat_message` and `session_state` for history. Each answer shows
an expandable "Sources" section (now trivial — `Answer.sources` already has
everything needed). Stream the LLM response token-by-token if
`langchain-anthropic` supports it. Handle edge cases: no document
uploaded, empty question, missing API key, API failure. Also: whenever a
real `ANTHROPIC_API_KEY` is available, run one live end-to-end question
against the sample docs to verify Steps 6+7 together before calling
either fully done (still outstanding).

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
| 2026-07-03 | Embeddings default to **local sentence-transformers**, OpenAI kept as a swappable option | Confirmed first: Anthropic/Claude has no embeddings API, so this was never a Claude-vs-OpenAI choice. No API key was configured in this environment, and Abhiram chose free/local over pausing to get an OpenAI key — lets the whole pipeline run and be tested end-to-end today, at zero cost. Tradeoff recorded for the interview: local is free/offline but a notch below OpenAI's embedding quality, and pulls in `torch` (~large install). |
| 2026-07-03 | Chunk IDs = sha256(source + page + start_index) | Deterministic — same chunk always gets the same ID, so re-ingesting a file upserts instead of duplicating. Verified empirically that `Chroma.add_documents` upserts on a repeated ID rather than erroring or duplicating. Known limitation: if chunk_size/overlap settings change, old chunks' IDs won't match new ones and both will coexist — acceptable since the requirement was "re-uploading the *same* file," not "changing chunking settings." |
| 2026-07-03 | `Chroma` collection pinned to `hnsw:space: cosine` | Found while building Step 5: Chroma's default is raw Euclidean distance, not cosine similarity, and the "normalized relevance score" helper silently produces out-of-range values if the collection isn't explicitly cosine. Pinning it makes retrieval scores match the cosine-similarity mental model taught in Step 4, not a different metric that happens to rank results the same way. Safe to change now since no real (non-demo) data was ever persisted. |
| 2026-07-06 | Default LLM is `claude-haiku-4-5-20251001`, not a larger Sonnet/Opus model | Grounded Q&A over short retrieved chunks is mostly "read this and answer honestly," not open-ended reasoning — Haiku is fast and cheap and well-suited to that. `llm_model` is one config field, swappable per-question workload without touching `qa_chain.py`. |
| 2026-07-06 | `answer_question()` returns plain text in Step 6; sources deferred to Step 7 | Retrieval metadata needed for citations is already available in this step, but returning it now would blend two roadmap steps into one and skip the checkpoint in between. Keeping Step 6 to grounding/generation only, and Step 7 to restructuring the return value into answer+sources, keeps each step small and independently explainable. |
| 2026-07-06 | Step 6's LLM call is tested with a mocked `FakeLLM`, not a real Anthropic API call | No API key was available in this environment. Mocking lets the prompt-building and error-handling logic be fully tested (fast, free, deterministic) without blocking on key setup. Explicitly tracked as outstanding: a real end-to-end run is still owed before Step 6 is considered fully verified, not just unit-tested. |
| 2026-07-06 | Broad `except Exception` around the Anthropic API call | This is a boundary to a third-party network service; failures can originate from auth, rate limits, network drops, or timeouts — layers we don't control and shouldn't need to enumerate individually. The one thing that matters at this boundary is: never show a raw traceback to the user, always show an actionable message. |
| 2026-07-06 | Citations built from retrieval metadata (`_build_sources()`), never parsed from the LLM's answer text | Asking an LLM to state its own sources means trusting it to correctly recall/transcribe a filename and page number inside generated text — a second opportunity to hallucinate, layered on top of the first. Metadata attached in Step 2 and carried through Steps 3-5 can't be wrong this way, because it's copied, never regenerated. Proved directly with a test where the fake LLM's text names a source that doesn't exist, and `result.sources` is unaffected. |
| 2026-07-06 | `SNIPPET_MAX_CHARS = 300` is a plain module constant in `qa_chain.py`, not a `config.py` setting | It's a display-formatting choice (how much text to show under an expandable "Sources" section later), not a pipeline behavior a user would realistically want to tune per environment — unlike `chunk_size` or `top_k`, which directly change retrieval/generation quality. |

## Session-start ritual (for Claude)

1. Read this file top to bottom.
2. Run `git log --oneline -10` to see recent commits.
3. Summarize where we left off and confirm with Abhiram before writing code.
4. Work **one step at a time**, explain new concepts before using them,
   commit + push after every meaningful step, and update this file.
