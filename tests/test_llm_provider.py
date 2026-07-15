"""Tests for src/llm_provider.py: LLM_PROVIDER picks the right client class.

Only construction is checked (no network call happens just building a
ChatOllama/ChatGroq/ChatAnthropic object), so this runs fast, offline, free.

Run from the rag-document-qa/ directory with:  .venv/bin/python -m pytest
"""

import pytest

from src.config import settings
from src.llm_provider import get_llm


def test_ollama_provider_returns_chat_ollama(monkeypatch):
    from langchain_ollama import ChatOllama

    monkeypatch.setattr(settings, "llm_provider", "ollama")
    llm = get_llm()
    assert isinstance(llm, ChatOllama)
    assert llm.model == settings.ollama_model


def test_groq_provider_returns_chat_groq(monkeypatch):
    from langchain_groq import ChatGroq

    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "fake-key-for-construction-only")
    llm = get_llm()
    assert isinstance(llm, ChatGroq)


def test_anthropic_provider_returns_chat_anthropic(monkeypatch):
    from langchain_anthropic import ChatAnthropic

    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key-for-construction-only")
    llm = get_llm()
    assert isinstance(llm, ChatAnthropic)


def test_unknown_provider_raises_value_error(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "not-a-real-provider")
    with pytest.raises(ValueError, match="not-a-real-provider"):
        get_llm()
