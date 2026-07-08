"""Streamlit UI: upload a document, ask questions, get grounded, cited answers.

This file is thin on purpose — it's a rendering/wiring layer over
src/qa_chain.py, src/vectorstore.py, etc. All the real logic (chunking,
embedding, retrieval, grounding) was already built and tested in Steps
2-7; this step's job is just to give a human a way to drive it in a
browser instead of a Python shell.

Run with:  .venv/bin/streamlit run app/main.py   (from rag-document-qa/)
"""

import sys
import tempfile
from pathlib import Path

# `streamlit run app/main.py` puts THIS file's directory (app/) at the
# front of sys.path, not the project root — so `import src.xxx` fails
# with ModuleNotFoundError even though it works fine from a plain `python`
# shell or pytest run from rag-document-qa/. Adding the parent directory
# explicitly is the standard fix for a src-layout project run this way.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.chunker import chunk_documents
from src.config import settings
from src.loader import SUPPORTED_EXTENSIONS, load_document
from src.qa_chain import is_grounded_answer, stream_answer
from src.vectorstore import document_count, ingest_documents

# Streamlit's own upload limit defaults to 200 MB app-wide; this is a
# tighter, document-specific ceiling so a huge file doesn't take minutes
# to chunk/embed on someone's laptop during a demo.
MAX_UPLOAD_MB = 20

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄")
st.title("📄 Document Q&A Assistant")
st.caption(
    "Upload a PDF or text file, then ask questions about it. Answers are "
    "grounded in the document's own text and cite exactly where they came from."
)

# session_state persists across reruns WITHIN one browser tab's session,
# but resets on a real restart. Chat history is exactly that kind of
# data — it doesn't need to survive a restart, unlike the vector store,
# which is why document_count() (Step 8, below) checks the real Chroma
# store instead of a session_state flag.
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "sources"}]


def _render_sources(sources) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            location = s.source + (f", page {s.page}" if s.page else "")
            st.markdown(f"**{location}** — similarity {s.score:.2f}")
            st.caption(s.snippet)


with st.sidebar:
    st.header("1. Add a document")
    uploaded = st.file_uploader("PDF or .txt file", type=["pdf", "txt"])

    if uploaded is not None:
        suffix = Path(uploaded.name).suffix.lower()
        max_bytes = MAX_UPLOAD_MB * 1024 * 1024

        if suffix not in SUPPORTED_EXTENSIONS:
            # Belt-and-suspenders: the `type=` filter above already
            # restricts the file picker, but doesn't stop a file with a
            # misleading extension from being dropped in, so we check
            # again ourselves using the same rule load_document() uses.
            st.error(f"Unsupported file type {suffix!r}.")
        elif uploaded.size > max_bytes:
            st.error(
                f"File is {uploaded.size / 1024 / 1024:.1f} MB; "
                f"the limit is {MAX_UPLOAD_MB} MB."
            )
        elif st.button("Add to knowledge base"):
            with st.spinner("Reading, chunking, and embedding..."):
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    docs = load_document(tmp_path)
                    for doc in docs:
                        # load_document() tags metadata with the TEMP
                        # file's random name; swap in the real filename
                        # the user uploaded, since that's what citations
                        # should show.
                        doc.metadata["source"] = uploaded.name
                    result = ingest_documents(chunk_documents(docs))
                finally:
                    tmp_path.unlink(missing_ok=True)
            st.success(
                f"**{uploaded.name}**: added {result['new']} new chunk(s), "
                f"refreshed {result['updated']} existing chunk(s)."
            )

    st.divider()
    count = document_count()
    if count:
        st.caption(f"Knowledge base has {count} chunk(s) ready to search.")
    else:
        st.caption("No documents ingested yet.")

    if not settings.anthropic_api_key:
        st.warning(
            "No `ANTHROPIC_API_KEY` set in `.env` — questions will fail "
            "until one is added.",
            icon="⚠️",
        )

st.header("2. Ask a question")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["sources"]:
            _render_sources(message["sources"])

question = st.chat_input("Ask a question about the uploaded document...")

if question and question.strip():
    st.session_state.messages.append(
        {"role": "user", "content": question, "sources": []}
    )
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        if document_count() == 0:
            # Distinct from qa_chain's own "I don't know" — that means
            # "retrieval ran and found nothing relevant." This means
            # retrieval never had anything to search in the first place,
            # which deserves a more actionable message than a generic
            # refusal.
            full_text = "Please upload and add a document before asking a question."
            sources = []
            st.write(full_text)
        else:
            # Streaming (Step 8's teaching point): Claude generates this
            # answer token by token regardless of whether we stream or
            # not. st.write_stream() prints each token as it arrives
            # instead of waiting for the whole response — the user starts
            # reading before generation finishes, which is what "feels
            # faster" actually means here (identical total wait, better
            # perceived latency).
            token_iterator, sources = stream_answer(question)
            full_text = st.write_stream(token_iterator)
            sources = sources if is_grounded_answer(full_text) else []
            if sources:
                _render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_text, "sources": sources}
    )
