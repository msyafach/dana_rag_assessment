"""Factories for chat models and embedding models.

The LLM is selectable at runtime (Ollama / Gemini / DeepSeek). The embedding
model is fixed per index: changing it requires re-ingesting documents, because
vectors from different models are not comparable.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from .config import LLMProvider, Settings, get_settings

def default_model(provider: LLMProvider, settings: Settings | None = None) -> str:
    s = settings or get_settings()
    return {
        "ollama": s.ollama_model,
        "gemini": s.gemini_model,
        "deepseek": s.deepseek_model,
    }[provider]


def available_providers(settings: Settings | None = None) -> list[str]:
    """Providers that are usable with the current configuration."""
    s = settings or get_settings()
    out = ["ollama"]
    if s.google_api_key:
        out.append("gemini")
    if s.deepseek_api_key:
        out.append("deepseek")
    return out


def get_llm(
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
) -> BaseChatModel:
    s = settings or get_settings()
    provider = provider or s.llm_provider
    model = model or default_model(provider, s)
    temperature = s.llm_temperature if temperature is None else temperature

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        # reasoning=False keeps "thinking" models from emitting long traces.
        return ChatOllama(
            model=model, base_url=s.ollama_base_url, temperature=temperature, reasoning=False
        )
    if provider == "gemini":
        if not s.google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set; cannot use the Gemini provider.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, google_api_key=s.google_api_key, temperature=temperature
        )
    if provider == "deepseek":
        if not s.deepseek_api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set; cannot use the DeepSeek provider.")
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(model=model, api_key=s.deepseek_api_key, temperature=temperature)
    raise ValueError(f"Unknown LLM provider: {provider!r}")


class E5Embeddings(Embeddings):
    """Sentence-Transformers wrapper that adds the `query:`/`passage:` prefixes
    required by the E5 family (multilingual, works well for Indonesian)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._prefix = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True, batch_size=16)
        return vecs.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._prefix:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        if self._prefix:
            text = f"query: {text}"
        return self._encode([text])[0]


def embedding_model_name(settings: Settings | None = None) -> str:
    s = settings or get_settings()
    return {
        "huggingface": f"huggingface:{s.hf_embedding_model}",
        "ollama": f"ollama:{s.ollama_embedding_model}",
        "gemini": f"gemini:{s.gemini_embedding_model}",
    }[s.embedding_provider]


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    if s.embedding_provider == "huggingface":
        return E5Embeddings(s.hf_embedding_model)
    if s.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=s.ollama_embedding_model, base_url=s.ollama_base_url)
    if s.embedding_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=s.gemini_embedding_model, google_api_key=s.google_api_key
        )
    raise ValueError(f"Unknown embedding provider: {s.embedding_provider!r}")
