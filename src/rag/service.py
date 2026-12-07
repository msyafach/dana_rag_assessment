"""High-level API shared by the Chainlit UI and the CLI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from langchain_core.messages import BaseMessage

from .config import LLMProvider, get_settings
from .graph import build_graph, message_text
from .ingest import get_metadata_store
from .metadata_store import MetadataStore
from .providers import default_model, get_llm


@dataclass
class Answer:
    question: str
    standalone_question: str
    answer: str
    sources: list[dict[str, Any]]
    provider: str
    model: str
    latency_ms: int
    steps: list[str] = field(default_factory=list)


class RAGService:
    def __init__(self, metadata: MetadataStore | None = None):
        self.metadata = metadata or get_metadata_store()
        self._graphs: dict[tuple[str, str], Any] = {}

    def _graph(self, provider: str, model: str):
        key = (provider, model)
        if key not in self._graphs:
            llm = get_llm(provider, model)  # type: ignore[arg-type]
            self._graphs[key] = build_graph(llm, self.metadata)
        return self._graphs[key]

    def ask(
        self,
        question: str,
        history: list[BaseMessage] | None = None,
        provider: LLMProvider | None = None,
        model: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> Answer:
        s = get_settings()
        provider = provider or s.llm_provider
        model = model or default_model(provider)
        t0 = time.perf_counter()
        out = self._graph(provider, model).invoke(
            {"question": question, "history": history or [], "doc_ids": doc_ids, "steps": []}
        )
        latency = int((time.perf_counter() - t0) * 1000)
        ans = Answer(
            question=question,
            standalone_question=out.get("standalone_question", question),
            answer=out["answer"],
            sources=out.get("sources", []),
            provider=provider,
            model=model,
            latency_ms=latency,
            steps=out.get("steps", []),
        )
        self._log(ans)
        return ans

    async def astream(
        self,
        question: str,
        history: list[BaseMessage] | None = None,
        provider: LLMProvider | None = None,
        model: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Yield ("step", name), ("sources", list), ("token", str) and finally ("final", Answer)."""
        s = get_settings()
        provider = provider or s.llm_provider
        model = model or default_model(provider)
        graph = self._graph(provider, model)
        t0 = time.perf_counter()
        state: dict[str, Any] = {"question": question, "steps": []}
        async for mode, chunk in graph.astream(
            {"question": question, "history": history or [], "doc_ids": doc_ids, "steps": []},
            stream_mode=["updates", "messages"],
        ):
            if mode == "messages":
                msg, meta = chunk
                if meta.get("langgraph_node") == "generate":
                    text = message_text(msg.content)
                    if text:
                        yield "token", text
            elif mode == "updates":
                for node, update in chunk.items():
                    update = update or {}
                    for k, v in update.items():
                        if k == "steps":
                            state["steps"] = state.get("steps", []) + v
                        else:
                            state[k] = v
                    yield "step", node
                    if node == "retrieve":
                        yield "sources", update.get("sources", [])
        ans = Answer(
            question=question,
            standalone_question=state.get("standalone_question", question),
            answer=state.get("answer", ""),
            sources=state.get("sources", []),
            provider=provider,
            model=model,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            steps=state.get("steps", []),
        )
        self._log(ans)
        yield "final", ans

    def _log(self, ans: Answer) -> None:
        self.metadata.log_query(
            ans.question, ans.provider, ans.model, ans.answer,
            [x["chunk_id"] for x in ans.sources], ans.latency_ms,
        )
