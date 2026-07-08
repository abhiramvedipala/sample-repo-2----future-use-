"""Central settings for the app, loaded from environment variables / .env.

Every other module imports `settings` from here instead of reading
os.environ or hardcoding numbers directly. See PROJECT_LOG.md for why.

Settings are added here as the step that needs them arrives — chunk_size
and chunk_overlap now (Step 3), persist_directory and embedding model in
Step 4, top_k in Step 5, LLM model name/API key in Step 6. An empty
settings file with no readers would just be speculative scaffolding.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Chunking (src/chunker.py)
    chunk_size: int = 1000
    chunk_overlap: int = 200


settings = Settings()
