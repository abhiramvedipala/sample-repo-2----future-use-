# RAG-Based Document Q&A Assistant

Upload a document (PDF or text), ask questions about it in plain English, and
get answers with citations pointing to the part of the document they came from.

Built with Python, LangChain, ChromaDB, the Claude API, and Streamlit.

> 🚧 Work in progress — see [PROJECT_LOG.md](PROJECT_LOG.md) for current status.

## Setup

```bash
cd rag-document-qa
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your API key
```
