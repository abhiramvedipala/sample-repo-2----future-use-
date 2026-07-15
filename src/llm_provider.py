"""Pick which LLM backend answers questions, based on LLM_PROVIDER in .env.

Three options, cheapest/most-private to most-capable:
- "ollama": runs entirely on this machine via `ollama serve`. Free, no API
  key, no network call, but needs Ollama installed and the model pulled.
- "groq": hosted, free tier, very fast inference. Needs GROQ_API_KEY.
- "anthropic": the original setup (Step 6). Needs ANTHROPIC_API_KEY, small
  per-token cost.

Each provider's import is deferred into its own branch, same pattern as
src/vectorstore.py's embedding providers, so picking one provider doesn't
require the other two packages to be installed.
"""

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import settings


def get_llm() -> BaseChatModel:
    provider = settings.llm_provider

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER {provider!r}; expected 'ollama', 'groq', or 'anthropic'"
    )
