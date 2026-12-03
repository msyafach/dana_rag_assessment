"""Chainlit UI for the multimodal document RAG.

* Chat              - the Chainlit chat: ask the indexed documents (streaming, cited sources)
* Manage documents  - a regular page (public/sidebar.js) for uploading, re-indexing and
                      deleting documents, backed by the REST API in src/rag/manage_api.py

Run:  uv run chainlit run app.py -w
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import chainlit as cl  # noqa: E402
from chainlit.input_widget import Select, TextInput  # noqa: E402
from chainlit.server import app as fastapi_app  # noqa: E402

from rag import manage_api  # noqa: E402
from rag.config import get_settings  # noqa: E402
from rag.graph import to_history  # noqa: E402
from rag.ingest import (  # noqa: E402
    SUPPORTED_SUFFIXES,
    IngestResult,
    get_metadata_store,
    ingest_file,
)
from rag.providers import available_providers, default_model  # noqa: E402
from rag.service import RAGService  # noqa: E402

manage_api.mount(fastapi_app)

MANAGE = "Manage documents"  # the sidebar menu label
ALL_DOCS = "All documents"
# What each LangGraph node did, in plain words, for the step shown above an answer.
STEP_NOTES = {
    "contextualize": "Read your question together with the earlier messages",
    "generate": "Wrote the answer from those passages",
    "no_answer": "Nothing in the documents answers this, so no answer was made up",
}

_service: RAGService | None = None


def service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService(get_metadata_store())
    return _service


@cl.on_chat_start
async def on_chat_start() -> None:
    await _ask_start()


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


@cl.on_message
async def on_message(message: cl.Message) -> None:
    files = [e for e in (message.elements or []) if getattr(e, "path", None)]
    if files:
        await _ingest_uploads(files)
    elif _doc_set_changed():
        await _send_ask_settings()  # documents were added/removed on the Manage page
    question = (message.content or "").strip()
    if question:
        await _answer(question)


# =============================================================== ingestion core
async def _run_job(
    title: str, job: Callable[..., IngestResult], task: cl.Task, task_list: cl.TaskList
) -> IngestResult | None:
    """Run a blocking ingestion job in a worker thread, streaming its stages into a Step."""
    task.status = cl.TaskStatus.RUNNING
    await task_list.send()
    async with cl.Step(name=title, type="tool") as step:
        lines: list[str] = []

        async def _refresh() -> None:
            step.output = "\n".join(f"- {line}" for line in lines)
            await step.update()

        def progress(msg: str) -> None:  # called from the worker thread
            lines.append(f"{datetime.now():%H:%M:%S} {msg}")
            cl.run_sync(_refresh())

        try:
            # Same single worker as the Manage page, so ingestions never overlap.
            result = await manage_api.jobs.run_exclusive(lambda: job(progress))
        except Exception as exc:  # show the failure, keep processing other files
            lines.append(f"Failed: {exc}")
            await _refresh()
            task.status = cl.TaskStatus.FAILED
            await task_list.send()
            return None
        if result.skipped:
            lines.append(
                f"Already indexed as `{result.doc_id}`. Re-index it from {MANAGE} to redo it."
            )
        else:
            lines.append(
                f"Done: {result.num_pages} pages, {result.num_chunks} chunks "
                f"{result.by_modality} in {result.seconds}s"
            )
        await _refresh()
    task.status = cl.TaskStatus.DONE
    await task_list.send()
    return result


async def _ingest_uploads(files: list) -> None:
    valid = []
    for f in files:
        if Path(f.name).suffix.lower() in SUPPORTED_SUFFIXES:
            valid.append(f)
        else:
            await cl.Message(content=f"Skipped **{f.name}**: unsupported file type.").send()
    if not valid:
        return

    settings = get_settings()
    metadata = service().metadata
    task_list = cl.TaskList(status=f"Ingesting {len(valid)} file(s)")
    tasks = [cl.Task(title=f.name) for f in valid]
    for t in tasks:
        await task_list.add_task(t)
    await task_list.send()

    ok = 0
    for f, task in zip(valid, tasks):
        path, name = Path(f.path), f.name

        def job(progress, path=path, name=name):
            return ingest_file(
                path, metadata, settings=settings, progress=progress, display_name=name
            )

        if await _run_job(f"Ingest {name}", job, task, task_list):
            ok += 1
    task_list.status = f"Finished: {ok}/{len(valid)} file(s) ingested"
    await task_list.send()
    await cl.Message(content=task_list.status + ".").send()
    await _send_ask_settings()  # refresh the search-scope list


# ======================================================================== chat
def _doc_options() -> tuple[list[str], dict[str, str]]:
    docs = service().metadata.list_documents()
    labels = {f"{d['filename']} ({d['doc_id'][:8]})": d["doc_id"] for d in docs}
    return [ALL_DOCS, *labels.keys()], labels


def _doc_set_changed() -> bool:
    current = {d["doc_id"] for d in service().metadata.list_documents()}
    return current != cl.user_session.get("doc_set")


async def _send_ask_settings() -> None:
    s = get_settings()
    providers = available_providers()
    provider = cl.user_session.get("provider") or (
        s.llm_provider if s.llm_provider in providers else providers[0]
    )
    options, labels = _doc_options()
    cl.user_session.set("doc_labels", labels)
    cl.user_session.set("doc_set", set(labels.values()))
    current = cl.user_session.get("document") or ALL_DOCS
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
                initial_value=current if current in options else ALL_DOCS,
            ),
        ]
    ).send()
    cl.user_session.set("provider", provider)


async def _ask_start() -> None:
    cl.user_session.set("history", [])
    await _send_ask_settings()
    docs = service().metadata.list_documents()
    if docs:
        listing = "\n".join(
            f"- **{d['filename']}** - {d['num_pages']} pages, {d['num_chunks']} chunks"
            for d in docs
        )
        intro = f"Indexed documents:\n{listing}\n\nAsk a question about them."
    else:
        intro = (
            f"No documents indexed yet. Open **{MANAGE}** in the sidebar "
            "to upload some, or attach a file to a message."
        )
    provider = cl.user_session.get("provider")
    await cl.Message(
        content=(
            "## Multimodal Document RAG\n"
            "Docling - Chroma - DuckDB - LangGraph\n\n"
            f"{intro}\n\n_LLM: `{provider}` (change it in the settings panel). "
            f"Add or remove documents in **{MANAGE}** (sidebar)._"
        )
    ).send()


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


async def _answer(question: str) -> None:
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
        # The step header shows just its name (Chainlit's "Using"/"Used" prefix is
        # blanked in .chainlit/translations/en-US.json), so the name is a sentence.
        async with cl.Step(name="Looking through your documents", type="run") as step:
            notes: list[str] = []
            found = 0

            async def note(text: str) -> None:
                notes.append(text)
                step.output = "\n".join(f"- {n}" for n in notes)
                await step.update()

            async for kind, payload in service().astream(
                question, to_history(turns), provider, model, doc_ids
            ):
                if kind == "step" and payload in STEP_NOTES:
                    if payload != "contextualize" or turns:  # nothing to rewrite on turn one
                        await note(STEP_NOTES[payload])
                elif kind == "sources":
                    found = len(payload)
                    await note(
                        f"Found {found} passage{'s' if found != 1 else ''} that look relevant"
                        if found else "Didn't find anything relevant"
                    )
                elif kind == "token":
                    await out.stream_token(payload)
                elif kind == "final":
                    final = payload
            step.name = (
                f"Read {found} passage{'s' if found != 1 else ''} from your documents"
                if found else "Looked through your documents"
            )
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
