# RAG-Based Document Q&A Assistant

Upload a document (PDF or text), ask questions about it in plain English, and
get answers with citations pointing to the part of the document they came from.

Built with Python, LangChain, ChromaDB, and Streamlit. Embeddings run
locally by default (free, no API key). Answer generation supports three
interchangeable LLM providers — pick whichever fits your budget/setup.

> 🚧 Work in progress — see [PROJECT_LOG.md](PROJECT_LOG.md) for current status.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set LLM_PROVIDER and the matching key/model below
```

### Choose an LLM provider

Set `LLM_PROVIDER` in `.env` to one of:

| Provider | Cost | Setup |
|---|---|---|
| `ollama` (local) | Free | Install [Ollama](https://ollama.com), run `ollama serve`, then `ollama pull llama3.1` (or set `OLLAMA_MODEL` to another pulled model). No API key, no network call. |
| `groq` | Free tier | Get a key at [console.groq.com/keys](https://console.groq.com/keys), set `GROQ_API_KEY` in `.env`. Fast hosted inference. |
| `anthropic` (default) | Paid, per-token | Get a key at [console.anthropic.com](https://console.anthropic.com/), set `ANTHROPIC_API_KEY` in `.env`. |

Then run the app:

```bash
streamlit run app/main.py
```
