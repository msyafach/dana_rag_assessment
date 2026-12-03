"""Chroma vector store (persistent, local)."""

from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import get_settings
from .providers import get_embeddings


@lru_cache
def get_vector_store() -> Chroma:
    s = get_settings()
    return Chroma(
        collection_name=s.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=str(s.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_chunks(docs: list[Document], ids: list[str], batch_size: int = 64) -> None:
    store = get_vector_store()
    for i in range(0, len(docs), batch_size):
        store.add_documents(docs[i : i + batch_size], ids=ids[i : i + batch_size])


def delete_document(doc_id: str) -> None:
    get_vector_store().delete(where={"doc_id": doc_id})


def search(
    query: str, k: int, doc_ids: list[str] | None = None
) -> list[tuple[Document, float]]:
    """Return (document, relevance) pairs, relevance in [0, 1] (higher is better)."""
    flt = None
    if doc_ids:
        flt = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
    return get_vector_store().similarity_search_with_relevance_scores(query, k=k, filter=flt)


def count() -> int:
    return get_vector_store()._collection.count()
