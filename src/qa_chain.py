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

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.retriever import retrieve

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
    what we'll rely on for citations. Step 7 pulls source/page straight
    from the same metadata mechanically, rather than trusting the model to
    remember or transcribe it correctly.
    """
    parts = []
    for i, (doc, _score) in enumerate(chunks_with_scores, start=1):
        page = doc.metadata.get("page")
        location = doc.metadata["source"] + (f", page {page}" if page else "")
        parts.append(f"[Source {i}: {location}]\n{doc.page_content}")
    return "\n\n".join(parts)


def get_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def answer_question(question: str, k: int | None = None) -> str:
    """Answer `question` using only retrieved chunks. Returns the answer text.

    Retrieval (Step 5) happens first. If nothing comes back at all — e.g.
    no document has been ingested yet — we skip the LLM call entirely and
    return the same "I don't know" message, since there's no context to
    ground an answer in either way.
    """
    retrieved = retrieve(question, k=k)
    if not retrieved:
        return "I don't know based on this document."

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
        return (
            f"Sorry, I couldn't get an answer right now ({type(exc).__name__}). "
            "Please check your API key and connection, then try again."
        )

    return response.content
