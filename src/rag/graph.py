"""LangGraph RAG workflow.

    START -> contextualize -> retrieve -> (has context?) -> generate -> END
                                               \\-> no_answer ------------/

* contextualize: rewrites a follow-up question into a standalone one using
  chat history (skipped when there is no history).
* retrieve:      hybrid search: vector search in Chroma plus BM25 keyword search
                 (keyword_search.py), merged with Reciprocal Rank Fusion and
                 enriched with DuckDB metadata.
* generate:      grounded answer with numbered citations [1], [2], ...
* no_answer:     fallback when nothing relevant was retrieved.
"""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, START, StateGraph

from . import keyword_search, vector_store
from .config import get_settings
from .metadata_store import MetadataStore

RRF_K = 60  # the usual Reciprocal Rank Fusion constant

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and the latest user question, rewrite the question "
            "so it can be understood without the history. Keep the user's language. "
            "Do NOT answer it. Return only the rewritten question.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_SYSTEM = """You are a precise document assistant. Answer the user's question \
using ONLY the numbered context passages below. The passages come from parsed documents \
and may include text, tables (in Markdown) and figure descriptions.

Rules:
- Cite every claim with the passage number in square brackets, e.g. [1] or [2][3].
- If the context does not contain the answer, say so plainly; do not invent facts.
- Answer in the same language as the question.
- Be concise; use bullet points or short paragraphs when helpful.

Context:
{context}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", ANSWER_SYSTEM), MessagesPlaceholder("history"), ("human", "{question}")]
)

NO_ANSWER_TEXT = (
    "I couldn't find relevant information in the indexed documents to answer that. "
    "Try rephrasing the question or upload the relevant document."
)


class RAGState(TypedDict, total=False):
    question: str
    history: list[BaseMessage]
    doc_ids: list[str] | None
    standalone_question: str
    sources: list[dict[str, Any]]
    answer: str
    steps: Annotated[list[str], operator.add]


def _format_context(sources: list[dict[str, Any]]) -> str:
    blocks = []
    for i, s in enumerate(sources, 1):
        loc = f"{s['filename']}, page {s['page_start']}" if s.get("page_start") else s["filename"]
        head = " > ".join(s.get("headings") or [])
        header = f"[{i}] ({s['modality']}; {loc}{'; ' + head if head else ''})"
        blocks.append(f"{header}\n{s['text']}")
    return "\n\n".join(blocks)


def build_graph(
    llm: BaseChatModel,
    metadata: MetadataStore,
    k: int | None = None,
    min_relevance: float = 0.0,
):
    k = k or get_settings().retrieval_k

    def contextualize(state: RAGState) -> RAGState:
        history = state.get("history") or []
        if not history:
            return {"standalone_question": state["question"], "steps": ["contextualize:skip"]}
        msg = (CONTEXTUALIZE_PROMPT | llm).invoke(
            {"history": history, "question": state["question"]}
        )
        q = (msg.content if isinstance(msg.content, str) else str(msg.content)).strip()
        return {"standalone_question": q or state["question"], "steps": ["contextualize"]}

    def retrieve(state: RAGState) -> RAGState:
        query = state["standalone_question"]
        doc_ids = state.get("doc_ids")
        n = max(k * 4, 20)  # candidates taken from each search before fusing

        vector_hits = vector_store.search(query, k=n, doc_ids=doc_ids)
        vector_hits = [(d, score) for d, score in vector_hits if score >= min_relevance]
        keyword_hits = keyword_search.search(metadata, query, k=n, doc_ids=doc_ids)

        docs = {d.metadata["chunk_id"]: d for d, _ in vector_hits}
        fused = keyword_search.rrf(
            [[d.metadata["chunk_id"] for d, _ in vector_hits], [cid for cid, _ in keyword_hits]],
            k=RRF_K,
        )[:k]
        meta = metadata.get_chunks([cid for cid, _ in fused])
        # Shown as "relevance": the RRF score scaled so 1.0 = ranked first by both searches.
        best = 2 / (RRF_K + 1)
        sources = [
            _source(cid, meta.get(cid, {}), docs.get(cid), score / best)
            for cid, score in fused
            if cid in meta or cid in docs
        ]
        return {"sources": sources, "steps": [f"retrieve:{len(sources)}"]}

    def route(state: RAGState) -> str:
        return "generate" if state.get("sources") else "no_answer"

    def generate(state: RAGState) -> RAGState:
        msg = (ANSWER_PROMPT | llm).invoke(
            {
                "context": _format_context(state["sources"]),
                "history": state.get("history") or [],
                "question": state["question"],
            }
        )
        content = message_text(msg.content)
        answer = clean_citations(content.strip(), len(state["sources"]))
        return {"answer": answer, "steps": ["generate"]}

    def no_answer(state: RAGState) -> RAGState:
        return {"answer": NO_ANSWER_TEXT, "steps": ["no_answer"]}

    g = StateGraph(RAGState)
    g.add_node("contextualize", contextualize)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("no_answer", no_answer)
    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "retrieve")
    g.add_conditional_edges("retrieve", route, {"generate": "generate", "no_answer": "no_answer"})
    g.add_edge("generate", END)
    g.add_edge("no_answer", END)
    return g.compile()


def _source(cid: str, m: dict[str, Any], doc: Any, score: float) -> dict[str, Any]:
    dm = doc.metadata if doc is not None else {}
    return {
        "chunk_id": cid,
        "doc_id": m.get("doc_id") or dm.get("doc_id"),
        "filename": m.get("filename") or dm.get("filename", "?"),
        "modality": m.get("modality") or dm.get("modality", "text"),
        "page_start": m.get("page_start") or dm.get("page_start"),
        "page_end": m.get("page_end") or dm.get("page_end"),
        "headings": _parse_headings(m.get("headings")),
        "image_path": m.get("image_path"),
        "text": m.get("text") or (doc.page_content if doc is not None else ""),
        "score": round(float(score), 4),
    }


def to_history(turns: list[tuple[str, str]], max_turns: int = 4) -> list[BaseMessage]:
    """Convert [(question, answer), ...] into LangChain messages (last N turns)."""
    msgs: list[BaseMessage] = []
    for q, a in turns[-max_turns:]:
        msgs += [HumanMessage(q), AIMessage(a)]
    return msgs


_CITATION = re.compile(r"\[(\d+)\]")


def clean_citations(text: str, n_sources: int) -> str:
    """Drop citation markers that point at no retrieved source (small models
    sometimes invent e.g. [8] when only 6 passages were given)."""
    return _CITATION.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "", text)


def _parse_headings(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    import json

    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return []


def message_text(content: Any) -> str:
    """The visible text of a message (chunk).

    Ollama and DeepSeek send a plain string. Gemini sends a list of parts such as
    [{"type": "text", "text": "..."}], which may also hold "thinking" parts that
    must not be shown."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p if isinstance(p, str) else p.get("text", "")
            for p in content
            if isinstance(p, str) or (isinstance(p, dict) and p.get("type", "text") == "text")
        )
    return ""


__all__ = ["build_graph", "message_text", "to_history", "RAGState", "SystemMessage"]
