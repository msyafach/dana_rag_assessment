"""Central configuration, loaded from environment variables / `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "gemini", "deepseek"]
EmbeddingProvider = Literal["huggingface", "ollama", "gemini"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Storage -----------------------------------------------------------
    data_dir: Path = Path("data")
    chroma_collection: str = "documents"

    # --- LLM ---------------------------------------------------------------
    llm_provider: LLMProvider = "ollama"
    llm_temperature: float = 0.1

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e2b"

    google_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    deepseek_api_key: str | None = None
    deepseek_model: str = "deepseek-chat"

    # --- Embeddings --------------------------------------------------------
    embedding_provider: EmbeddingProvider = "huggingface"
    hf_embedding_model: str = "intfloat/multilingual-e5-small"
    ollama_embedding_model: str = "nomic-embed-text"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # --- Parsing (Docling) ---------------------------------------------------
    docling_ocr: bool = True
    docling_ocr_engine: Literal["rapidocr", "easyocr"] = "rapidocr"
    docling_force_ocr: bool = False  # full-page OCR even when the PDF has a text layer
    # rapidocr: one PP-OCR code (latin covers Indonesian); easyocr: comma list, e.g. "id,en"
    docling_ocr_lang: str = "latin"
    docling_table_structure: bool = True
    # Describe figures with a vision LLM (OpenAI-compatible endpoint, e.g. Ollama).
    docling_picture_description: bool = True
    picture_description_url: str = "http://localhost:11434/v1/chat/completions"
    picture_description_model: str = "gemma4:e2b"
    images_scale: float = 2.0

    # --- Chunking / retrieval ----------------------------------------------
    chunk_max_tokens: int = 384
    retrieval_k: int = 6

    # --- Derived paths -----------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "metadata.duckdb"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.parsed_dir, self.images_dir, self.chroma_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
