# PROJECT LOG — RAG-Based Document Q&A Assistant

> **This file is the project's working memory.** Sessions on different devices
> don't share context, so every session starts by reading this file and the
> recent git log, then confirming the state with Abhiram before continuing.
> Update this file after every step.

## ⚠️ Session safety rule (read this first, every session)

**FIRST ACTION OF EVERY SESSION: run `pwd` and `git remote -v` before touching
any files.** If the folder or repo doesn't match expectations (wrong repo,
uncommitted changes you don't recognize, wrong remote), **stop and ask before
doing anything else.** This rule exists because of a real incident: an earlier
session did meaningful work in the wrong directory before the mismatch was
caught. Confirm the ground you're standing on before you build on it.

## 📦 Repo migration note (2026-07-14)

This project was originally built on a branch (`claude/rag-qa-project-init-g7rnex`)
inside Abhiram's old `ai-educuation-tech` website repo. Every commit there was
authored as `Claude <noreply@anthropic.com>` instead of Abhiram, so none of
it counted toward his GitHub contributions, and it was mixed in with an
unrelated project.

**Fix:** all 8 completed steps were rebuilt as 8 fresh commits — same real
code, same logic, correct authorship (`Abhiram Reddy Vedipala
<abhiramreddy.vedipala@gmail.com>` on every commit, verified via
`git log --format='%h %an %ae %s'`) — and pushed to this repo:

**github.com/abhiramvedipala/sample-repo-2----future-use-**

The old branch in `ai-educuation-tech` was left untouched (not deleted, not
modified) — this repo is the project's real home going forward. All future
work happens here.

## 🔀 Git workflow rules (2026-07-15 — supersedes the old "straight commits on main" note)

- **Never commit directly to `main`.** No exceptions, even for tiny changes.
- Every task gets its own branch first: `git checkout -b feat/<short-description>`
  (or `fix/`, `chore/`, `docs/`, `refactor/`).
- Conventional commit messages (`feat:`, `fix:`, `docs:`, ...).
- When done: push the branch and open a PR with
  `gh pr create --title "..." --body "..."` — the body must say what changed,
  why, and how it was tested.
- **Ask Abhiram before merging — never merge without his confirmation.**
  After approval: `gh pr merge --squash --delete-branch`.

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
- [x] **Step 8 — Streamlit UI** (2026-07-06)
  - `app/main.py`: file uploader (PDF/txt, extension + 20MB size
    validation) → "Add to knowledge base" button with a spinner → chat
    interface (`st.chat_message` + `session_state` for history). Each
    answer streams token-by-token via `st.write_stream`; a real answer
    shows an expandable "Sources" section (filename, page, similarity
    score, snippet) built from `Answer`/`Source` — nothing new to compute,
    Step 7 already did the hard part
  - `src/qa_chain.py`: added `stream_answer()` (generator-based twin of
    `answer_question()` — same grounding/error handling, yields tokens
    instead of returning one string) and `is_grounded_answer()` (a shared
    check so the UI knows not to render a "Sources" section under an "I
    don't know" or connection-error message). New sentinel constants
    `NO_ANSWER_MESSAGE` / `ERROR_MESSAGE_PREFIX` keep both functions and
    the check in agreement on exact wording
  - `src/vectorstore.py`: added `document_count()` — checks the real
    persistent Chroma store (via the public `.get()` API) rather than a
    `session_state` flag, so "has anything been ingested" survives an app
    restart, matching the whole point of persistence from Step 4
  - Edge cases handled explicitly: no document ingested (checked
    proactively, before calling the LLM, with a distinct message from
    qa_chain's own "I don't know"), empty/whitespace-only question,
    missing `ANTHROPIC_API_KEY` (proactive sidebar warning, plus the
    existing graceful failure if ignored), wrong file type or oversized
    upload, and any LLM/network failure mid-stream
  - **Found and fixed a real bug while testing in a live browser (not just
    unit tests)**: `streamlit run app/main.py` sets `app/`, not
    `rag-document-qa/`, as the import root, so `from src.xxx import ...`
    raised `ModuleNotFoundError` even though the exact same imports work
    fine under pytest/a plain shell. Fixed with an explicit
    `sys.path.insert(0, ...)` for the project root before any `src`
    import — the standard fix for this exact Streamlit + src-layout
    combination
  - Verified in an actual browser via Playwright (not just described):
    screenshotted upload → ingest → chat flow; confirmed the "no document
    yet" guidance message, the missing-API-key sidebar warning, and a
    clean (no traceback) `ValidationError` message in the chat when a
    question was asked with no key configured
  - `tests/test_qa_chain.py`: 5 new tests for `stream_answer` and
    `is_grounded_answer` (10 total in the file).
    `tests/test_vectorstore.py`: 1 new test for `document_count()` (4
    total). All 29 tests passing
  - Streamlit pinned to the installed version (1.59.0) in `requirements.txt`
- [x] **Multi-provider LLM support** (2026-07-14, out of step order — Abhiram
  asked for it directly)
  - `src/llm_provider.py`: new `get_llm()` routes on `settings.llm_provider`
    to `ChatOllama` (local, free, `http://localhost:11434`, model
    `llama3.1`), `ChatGroq` (hosted free tier, model `llama-3.1-8b-instant`,
    key from `GROQ_API_KEY`), or `ChatAnthropic` (existing Step 6 setup,
    default — keeps old `.env` files working unchanged). Each provider's
    import is deferred into its branch, same pattern as
    `vectorstore.get_embedding_function()`, so picking one doesn't require
    the other two packages installed
  - `src/qa_chain.py`'s own `get_llm()` deleted; it now imports
    `get_llm` from `src/llm_provider.py`. Existing tests
    (`monkeypatch.setattr(qa_chain, "get_llm", fake)`) needed no changes —
    a `from x import y` binding is still a settable module attribute
  - `src/config.py`: added `llm_provider` (default `"anthropic"`),
    `ollama_model`/`ollama_base_url`, `groq_model`/`groq_api_key`
  - Embeddings: no code change needed — `EMBEDDING_PROVIDER` has defaulted
    to `"local"` (free, offline sentence-transformers) since Step 4
  - `tests/test_llm_provider.py`: 4 new tests, one per provider (construction
    only — no network call needed to verify routing) plus the unknown-provider
    error. 33 tests passing total
  - **Verified live, both new providers, real network calls**, not just
    unit tests: ran the real loader → chunker → vectorstore → qa_chain
    pipeline against the real sample PDF with `LLM_PROVIDER=ollama`
    (`ollama serve` already running locally, `llama3.1` already pulled)
    and again with `LLM_PROVIDER=groq` (real `GROQ_API_KEY`). Both returned
    the correct grounded answer ("Luigi Bezzera patented an early espresso
    machine in 1901.") with matching citations/scores
  - **Security note**: Abhiram's real Groq key was pasted directly into
    chat text (glued onto the end of the prompt with no separator — almost
    certainly an accidental clipboard paste, not intentional). Used once,
    locally, in a `.env` that was never staged/committed (confirmed via
    `git check-ignore -v .env` before use and `git status` after), then
    deleted from disk immediately after the live test above. **Flagged to
    Abhiram to rotate that key in the Groq console regardless** — it was
    exposed in plaintext chat/session logs, which is enough reason to
    rotate even though it was never committed to git
  - `.env.example`: documented all three providers (`LLM_PROVIDER` switch,
    which key each needs, where to get it); `requirements.txt` pinned
    `langchain-ollama==1.1.0`, `langchain-groq==1.1.3`; `README.md` setup
    section rewritten with a provider comparison table. Also fixed a stale
    `cd rag-document-qa` in the README's setup command — left over from
    before the repo migration flattened the project to repo root
- [ ] Step 9 — Polish: README, sample docs, error handling

*(Steps 2–9 are a rough map, not a contract — we may reorder or split them.)*

## Currently in progress

**All 8 build steps are done and pushed to this repo's `main` branch,
correctly authored.** Nothing is in progress right now — waiting on Abhiram's
go-ahead for Step 9.

**Still outstanding from Steps 6-8:** a live end-to-end run with a real
`ANTHROPIC_API_KEY` (in the browser, not just a script) hasn't happened yet.
Step 9 is the natural place to close this out.

## Next step

**Step 9: Polish & ship.** Proper public-facing `README.md` (what it does,
a text architecture diagram: upload → chunk → embed → store → retrieve →
generate → cite, setup instructions from a fresh clone, `.env.example`
usage, screenshots, a short "design decisions" section pulled from this
log). Run through the full flow once end-to-end with a sample PDF — this
time with a **real** `ANTHROPIC_API_KEY` — and fix anything broken. Make
sure tests still pass, then final commit + push. This also closes out the
outstanding item from Steps 6-8: the first real (non-mocked) Claude call.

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
| 2026-07-06 | `document_count()` reads the real persistent Chroma store, not a Streamlit `session_state` flag | The whole point of persistence (Step 4) is that ingested data survives an app restart; a session-only flag would forget that and incorrectly re-show "no documents yet" after every restart even though the vector store still has data on disk. |
| 2026-07-06 | "No document ingested" is checked explicitly in the UI, before calling `stream_answer` at all, rather than relying on qa_chain's own empty-retrieval "I don't know" fallback | The two situations are semantically different even though qa_chain's fallback would technically handle both: "the document doesn't say" (a legitimate grounded non-answer) vs. "there is no document to search" (a setup problem). Conflating them would confuse a first-time user into thinking something is broken with a real document. |
| 2026-07-06 | Added `stream_answer()` alongside `answer_question()` instead of replacing it | Streaming needs a generator (`_tokens()`), which changes the calling contract (caller must fully drain it) in a way that would be a regression for any test or script wanting a plain string back. Keeping both means Step 6/7's existing tests and demo scripts still work unchanged, and the UI opts into streaming specifically. |
| 2026-07-06 | **Bug found via live browser testing, not caught by unit tests**: `streamlit run app/main.py` needs an explicit `sys.path` fix for `src` imports to resolve | Streamlit sets the *script's own directory* as the import root, not the invocation directory — so `from src.xxx import ...` works under pytest/a plain shell (run from `rag-document-qa/`) but fails under `streamlit run app/main.py`. No unit test would have caught this since tests don't launch Streamlit; caught by actually running the app in a browser via Playwright, which is why that step wasn't skipped. |
| 2026-07-14 | `llm_provider` defaults to `"anthropic"`, not `"ollama"` or `"groq"` | Nothing else changed about how existing `.env` files behave: anyone with `ANTHROPIC_API_KEY` already set keeps working with zero edits. Free/local is opt-in via `LLM_PROVIDER=ollama` or `=groq`, not a silent default swap. |
| 2026-07-14 | Migrated the whole project to a fresh repo (`sample-repo-2----future-use-`), history rebuilt with correct authorship | Old commits were authored as `Claude <noreply@anthropic.com>`, not Abhiram — none counted as his GitHub contributions, and the project was mixed into an unrelated website repo. All 8 steps' real code/logic was preserved exactly; only the commit metadata (author/committer) and repo location changed. Old branch left untouched as a historical backup. |

## Session-start ritual (for Claude)

1. Read this file top to bottom.
2. Run `git log --oneline -10` to see recent commits.
3. Summarize where we left off and confirm with Abhiram before writing code.
4. Work **one step at a time**, explain new concepts before using them,
   and update this file after every meaningful step.
5. Follow the git workflow rules at the top of this file: branch per task,
   conventional commits, PR with a real description, and never merge
   without Abhiram's approval.
