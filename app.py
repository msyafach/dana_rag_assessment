"""Chainlit UI for the multimodal document RAG.

Run:  uv run chainlit run app.py -w
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import chainlit as cl  # noqa: E402
from chainlit.input_widget import Select, TextInput  # noqa: E402

from rag.config import get_settings  # noqa: E402
from rag.graph import to_history  # noqa: E402
from rag.ingest import SUPPORTED_SUFFIXES, get_metadata_store, ingest_file  # noqa: E402
from rag.providers import available_providers, default_model  # noqa: E402
from rag.service import RAGService  # noqa: E402

ALL_DOCS = "All documents"

_service: RAGService | None = None


def service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService(get_metadata_store())
    return _service


def _doc_options() -> tuple[list[str], dict[str, str]]:
    docs = service().metadata.list_documents()
    labels = {f"{d['filename']} ({d['doc_id'][:8]})": d["doc_id"] for d in docs}
    return [ALL_DOCS, *labels.keys()], labels


async def _send_settings() -> None:
    s = get_settings()
    providers = available_providers()
    provider = cl.user_session.get("provider") or (
        s.llm_provider if s.llm_provider in providers else providers[0]
    )
    options, labels = _doc_options()
    cl.user_session.set("doc_labels", labels)
    await cl.ChatSettings(
        [
            Select(id="provider", label="LLM provider", values=providers, initial_value=provider),
            TextInput(
                id="model",
                label="Model (empty = provider default)",
                initial=cl.user_session.get("model") or "",
                placeholder=default_model(provider),
            ),
            Select(
                id="document",
                label="Search scope",
                values=options,
                initial_value=cl.user_session.get("document") or ALL_DOCS,
            ),
        ]
    ).send()
    cl.user_session.set("provider", provider)


@cl.on_chat_start
async def on_chat_start() -> None:
    cl.user_session.set("history", [])
    await _send_settings()
    docs = service().metadata.list_documents()
    if docs:
        listing = "\n".join(
            f"- **{d['filename']}** - {d['num_pages']} pages, {d['num_chunks']} chunks"
            for d in docs
        )
        intro = f"Indexed documents:\n{listing}\n\nAsk a question, or attach a new document."
    else:
        intro = "No documents indexed yet. Attach a PDF/DOCX/PPTX/image to get started."
    provider = cl.user_session.get("provider")
    await cl.Message(
        content=(
            "## Multimodal Document RAG\n"
            "Docling - Chroma - DuckDB - LangGraph\n\n"
            f"{intro}\n\n_LLM: `{provider}` (change it in the settings panel)._"
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict) -> None:
    cl.user_session.set("provider", settings.get("provider"))
    cl.user_session.set("model", (settings.get("model") or "").strip() or None)
    cl.user_session.set("document", settings.get("document") or ALL_DOCS)
    await cl.Message(
        content=f"Settings updated: provider=`{settings.get('provider')}`, "
        f"model=`{(settings.get('model') or '').strip() or 'default'}`, "
        f"scope=`{settings.get('document')}`."
    ).send()


async def _ingest(files: list) -> None:
    for f in files:
        path = Path(f.path)
        name = f.name
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            await cl.Message(content=f"Skipped **{name}**: unsupported file type.").send()
            continue
        # Chainlit stores uploads without the original name; restore it.
        named = path.with_name(name)
        if path != named:
            path.replace(named)
        async with cl.Step(name=f"Ingest {name}", type="tool") as step:
            step.input = "Docling layout parsing, OCR, tables, figures -> Chroma + DuckDB"
            try:
                r = await cl.make_async(ingest_file)(named, service().metadata)
            except Exception as exc:  # surface parsing errors to the user
                step.output = f"Failed: {exc}"
                await cl.Message(content=f"Failed to ingest **{name}**: `{exc}`").send()
                continue
            if r.skipped:
                step.output = f"Already indexed as {r.doc_id}"
            else:
                step.output = (
                    f"{r.num_pages} pages, {r.num_chunks} chunks {r.by_modality} in {r.seconds}s"
                )
        await cl.Message(content=f"**{name}** ready - {step.output}.").send()
    await _send_settings()


def _source_elements(sources: list[dict]) -> tuple[list, str]:
    elements: list = []
    refs = []
    for i, s in enumerate(sources, 1):
        name = f"[{i}]"
        page = f"p.{s['page_start']}" if s.get("page_start") else ""
        head = " > ".join(s.get("headings") or [])
        body = (
            f"**{s['filename']}** {page} - _{s['modality']}_ - relevance {s['score']}\n\n"
            + (f"_{head}_\n\n" if head else "")
            + s["text"]
        )
        elements.append(cl.Text(name=name, content=body, display="side"))
        img = s.get("image_path")
        if img and Path(img).exists():
            elements.append(cl.Image(name=f"{name} image", path=img, display="side", size="large"))
            refs.append(f"{name} {page} ({s['modality']}, {name} image)")
        else:
            refs.append(f"{name} {page} ({s['modality']})")
    return elements, ("\n\n**Sources:** " + " | ".join(refs)) if refs else ""


@cl.on_message
async def on_message(message: cl.Message) -> None:
    files = [e for e in (message.elements or []) if getattr(e, "path", None)]
    if files:
        await _ingest(files)
    question = (message.content or "").strip()
    if not question:
        return

    provider = cl.user_session.get("provider")
    model = cl.user_session.get("model")
    doc_label = cl.user_session.get("document") or ALL_DOCS
    doc_ids = None
    if doc_label != ALL_DOCS:
        doc_id = (cl.user_session.get("doc_labels") or {}).get(doc_label)
        doc_ids = [doc_id] if doc_id else None

    turns: list[tuple[str, str]] = cl.user_session.get("history") or []
    out = cl.Message(content="")
    final = None
    try:
        async with cl.Step(name="RAG pipeline (LangGraph)", type="run") as step:
            step.input = question
            trace = []
            async for kind, payload in service().astream(
                question, to_history(turns), provider, model, doc_ids
            ):
                if kind == "step":
                    trace.append(payload)
                    step.output = " -> ".join(trace)
                    await step.update()
                elif kind == "token":
                    await out.stream_token(payload)
                elif kind == "final":
                    final = payload
    except Exception as exc:
        await cl.Message(content=f"Error from `{provider}`: `{exc}`").send()
        return

    if final is None:
        return
    # Replace the streamed draft with the final answer (citation markers that
    # point at no source are removed; also covers the no_answer path).
    out.content = final.answer
    elements, refs = _source_elements(final.sources)
    out.content += refs
    out.content += f"\n\n_`{final.provider}` / `{final.model}` - {final.latency_ms / 1000:.1f}s_"
    out.elements = elements
    await out.send()

    turns.append((question, final.answer))
    cl.user_session.set("history", turns[-10:])
