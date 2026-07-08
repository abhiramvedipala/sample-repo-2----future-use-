"""Grounded answer generation: ask Claude to answer using ONLY retrieved chunks.

This is the "G" in RAG (Retrieval-Augmented Generation) — the first step
that actually calls a large language model. Everything before this
(loading, chunking, embedding, retrieving) exists purely to build a short,
relevant CONTEXT block to hand the model, instead of trusting it to
answer from whatever it memorized during training.

Why that matters: an LLM asked a question with no context will still
answer — confidently, fluently, and sometimes completely wrong. That's
called HALLUCINATION: the model generating plausible-sounding text that
isn't actually true, because next-token prediction doesn't distinguish
"I recall this specific fact" from "this is a statistically likely
sentence to come next." Grounding — forcing the model to answer only from
text we hand it, and giving it explicit permission to say "I don't know"
— is the single most important pattern in RAG. Without that escape hatch,
a model asked about something the document never mentions will often
invent a plausible-sounding answer rather than leave the field blank.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.retriever import retrieve

# How much of a chunk's text to show as its citation "snippet." A display
# concern, not a pipeline behavior — unlike chunk_size/top_k, there's no
# real reason a user would need to tune this, so it's a plain constant
# rather than another config.py setting.
SNIPPET_MAX_CHARS = 300

# Sentinel text for the two "no real, grounded answer" outcomes. Defined
# once here (not just inline strings) so both answer_question/stream_answer
# and is_grounded_answer() below always agree on the exact wording.
NO_ANSWER_MESSAGE = "I don't know based on this document."
ERROR_MESSAGE_PREFIX = "Sorry, I couldn't get an answer right now"


@dataclass
class Source:
    """One citation: exactly where a piece of the answer came from.

    Every field here is copied from metadata that Steps 2-5 already
    attached to the chunk (source filename in Step 2, page number in
    Step 2, similarity score in Step 5) — nothing here is generated or
    guessed by the LLM.
    """

    source: str
    page: int | None
    snippet: str
    score: float


@dataclass
class Answer:
    text: str
    sources: list[Source]


SYSTEM_PROMPT = """You are a document question-answering assistant.

Answer the user's question using ONLY the context below. Do not use any
outside knowledge, even information you are confident is correct — the
user needs an answer that is verifiably grounded in THIS document, not in
your training data.

If the context does not contain the answer, respond with exactly:
I don't know based on this document.

Be concise. Do not mention "the context" or "the provided text" in your
answer — just answer as if you had read the document yourself."""


def _build_context_block(chunks_with_scores: list[tuple[Document, float]]) -> str:
    """Turn retrieved (Document, score) pairs into a labeled context string.

    Each chunk is labeled with its source and page BEFORE its text, e.g.
    "[Source 1: coffee_history.pdf, page 3]". That label lets the model
    refer to a specific source if needed for its wording — but it's not
    what we rely on for citations. `_build_sources()` below pulls
    source/page straight from the same metadata mechanically, rather than
    trusting the model to remember or transcribe it correctly.
    """
    parts = []
    for i, (doc, _score) in enumerate(chunks_with_scores, start=1):
        page = doc.metadata.get("page")
        location = doc.metadata["source"] + (f", page {page}" if page else "")
        parts.append(f"[Source {i}: {location}]\n{doc.page_content}")
    return "\n\n".join(parts)


def _build_sources(chunks_with_scores: list[tuple[Document, float]]) -> list[Source]:
    """Turn retrieved (Document, score) pairs into citation records.

    This is the design decision the roadmap calls out explicitly: sources
    come from OUR retrieval metadata, not from asking the LLM to cite
    itself. An LLM citing its own sources has to recall or transcribe a
    filename/page number correctly from inside its generated text — a
    second chance to hallucinate, on top of the first. Reading it straight
    out of the Document metadata we already have can't be wrong, because
    it was never regenerated; it's the same value attached back in Step 2.
    """
    sources = []
    for doc, score in chunks_with_scores:
        snippet = doc.page_content[:SNIPPET_MAX_CHARS]
        if len(doc.page_content) > SNIPPET_MAX_CHARS:
            snippet += "..."
        sources.append(
            Source(
                source=doc.metadata["source"],
                page=doc.metadata.get("page"),
                snippet=snippet,
                score=score,
            )
        )
    return sources


def get_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def _error_message(exc: Exception) -> str:
    return (
        f"{ERROR_MESSAGE_PREFIX} ({type(exc).__name__}). "
        "Please check your API key and connection, then try again."
    )


def is_grounded_answer(text: str) -> bool:
    """True if `text` is a real, source-backed answer — not a refusal or error.

    Callers that display sources alongside an answer (the Streamlit UI in
    Step 8) use this to decide whether a "Sources" section makes sense: it
    doesn't, for "I don't know" or a connection-error message, even though
    retrieval may have technically found chunks in the error case.
    """
    return text != NO_ANSWER_MESSAGE and not text.startswith(ERROR_MESSAGE_PREFIX)


def answer_question(question: str, k: int | None = None) -> Answer:
    """Answer `question` using only retrieved chunks.

    Returns an Answer: the generated text, plus the list of sources it was
    (supposed to be) grounded in. Retrieval (Step 5) happens first; if
    nothing comes back at all — e.g. no document has been ingested yet —
    we skip the LLM call entirely and return "I don't know" with an empty
    source list, since there's no context to ground an answer in either
    way. Sources also come back empty on an LLM failure: there's no
    generated answer for them to support in that case.
    """
    retrieved = retrieve(question, k=k)
    if not retrieved:
        return Answer(text=NO_ANSWER_MESSAGE, sources=[])

    context = _build_context_block(retrieved)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    try:
        llm = get_llm()
        response = llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_message)]
        )
    except Exception as exc:
        # Broad catch is deliberate here, not laziness: this call crosses a
        # network boundary to a third-party service, and failures can come
        # from many layers we don't control (bad/missing API key, rate
        # limits, network drop, timeout). A student portfolio app should
        # fail with a message a user can act on, not a raw traceback.
        return Answer(text=_error_message(exc), sources=[])

    return Answer(text=response.content, sources=_build_sources(retrieved))


def stream_answer(
    question: str, k: int | None = None
) -> tuple[Iterator[str], list[Source]]:
    """Like answer_question, but yields the answer text incrementally.

    Returns (token_iterator, sources). Streaming exists purely for
    perceived performance: Claude generates a full answer token by token
    regardless, and normally we wait for every token before showing
    anything. With streaming, the UI (Step 8) can print each token as it
    arrives via st.write_stream — the user starts reading a sentence while
    the rest is still being generated, instead of watching a blank spinner
    for the same total duration.

    `sources` is available immediately (retrieval already finished before
    any LLM call starts) — the caller doesn't need to wait for the stream
    to end to know what was retrieved. It reflects what retrieval found,
    not whether generation succeeds; check `is_grounded_answer()` on the
    fully-drained text before deciding whether showing sources makes sense.
    The caller MUST fully consume token_iterator (e.g. via st.write_stream)
    to get the complete answer text.
    """
    retrieved = retrieve(question, k=k)
    if not retrieved:
        return iter([NO_ANSWER_MESSAGE]), []

    context = _build_context_block(retrieved)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    sources = _build_sources(retrieved)

    def _tokens() -> Iterator[str]:
        # get_llm() and llm.stream() are both called INSIDE this generator
        # function, so neither runs until the caller starts iterating —
        # meaning a bad API key or a network failure only surfaces here,
        # on the first `next()`, not when stream_answer() itself is called.
        # try/except has to wrap the iteration itself for the same reason.
        try:
            llm = get_llm()
            for chunk in llm.stream(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=user_message),
                ]
            ):
                if chunk.content:
                    yield chunk.content
        except Exception as exc:
            yield _error_message(exc)

    return _tokens(), sources
