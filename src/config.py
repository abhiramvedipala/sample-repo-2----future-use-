"""Central settings for the app, loaded from environment variables / .env.

Every other module imports `settings` from here instead of reading
os.environ or hardcoding numbers directly. See PROJECT_LOG.md for why.

Settings are added here as the step that needs them arrives — chunk_size
and chunk_overlap (Step 3), embeddings/vector store settings now (Step 4),
top_k in Step 5, LLM model name/API key in Step 6. An empty settings file
with no readers would just be speculative scaffolding.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Chunking (src/chunker.py)
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Embeddings + vector store (src/vectorstore.py)
    # "local" runs sentence-transformers on this machine, free, no API key.
    # "openai" calls OpenAI's API, small per-token cost, needs openai_api_key.
    embedding_provider: str = "local"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_api_key: str | None = None

    # Where ChromaDB writes its on-disk index, and what collection to use.
    persist_directory: str = "chroma_db"
    collection_name: str = "documents"

    # Retrieval (src/retriever.py): how many chunks to fetch per question.
    top_k: int = 4

    # Answer generation (src/qa_chain.py, src/llm_provider.py)
    # Which backend answers questions: "anthropic" (hosted, paid), "groq"
    # (hosted, free tier, fast), or "ollama" (local, free, needs `ollama
    # serve` running). Defaults to "anthropic" so existing setups with
    # ANTHROPIC_API_KEY configured keep working unchanged.
    llm_provider: str = "anthropic"

    anthropic_api_key: str | None = None
    # Haiku: fast and cheap. This task is mostly "read the provided context
    # and answer honestly" rather than open-ended reasoning, so it doesn't
    # need a larger model's extra capability — swap to a Sonnet model here
    # for harder documents without touching qa_chain.py.
    llm_model: str = "claude-haiku-4-5-20251001"

    # Ollama (local, free): runs entirely on this machine via `ollama serve`.
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"

    # Groq (hosted, free tier): OpenAI-compatible API, very fast inference.
    groq_model: str = "llama-3.1-8b-instant"
    groq_api_key: str | None = None

    # 0 = always pick the most likely next token (deterministic-ish output).
    # Grounded factual Q&A should give the same answer to the same question
    # every time, not vary creatively run to run. Shared across providers.
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 30.0


settings = Settings()
