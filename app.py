"""Chainlit UI for the multimodal document RAG.

Two menus, shown as a left sidebar (public/sidebar.js drives Chainlit chat profiles):

* Chat              - chat with the indexed documents (streaming, cited sources)
* Manage documents  - upload and ingest files, re-index or delete documents

Run:  uv run chainlit run app.py -w
"""

from __future__ import annotations

import functools
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import chainlit as cl  # noqa: E402
from chainlit.input_widget import Select, Switch, TextInput  # noqa: E402

from rag.config import get_settings  # noqa: E402
from rag.graph import to_history  # noqa: E402
from rag.ingest import (  # noqa: E402
    SUPPORTED_SUFFIXES,
    IngestResult,
    delete_document,
    get_metadata_store,
    ingest_file,
    reindex_document,
)
from rag.providers import available_providers, default_model  # noqa: E402
from rag.service import RAGService  # noqa: E402

PROFILE_ASK = "Chat"  # must match the labels in public/sidebar.js
PROFILE_MANAGE = "Manage documents"
ALL_DOCS = "All documents"
UPLOAD_ACCEPT = {
    "application/pdf": [".pdf"],
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": [".pptx"],
    "text/html": [".html", ".htm"],
    "text/markdown": [".md"],
    "image/png": [".png"],
    "image/jpeg": [".jpg", ".jpeg"],
    "image/tiff": [".tiff"],
}
MAX_UPLOAD_MB = 100
MAX_UPLOAD_FILES = 10

_service: RAGService | None = None


def service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService(get_metadata_store())
    return _service


def _profile() -> str:
    return cl.user_session.get("chat_profile") or PROFILE_ASK


@cl.set_chat_profiles
async def chat_profiles(current_user: cl.User | None = None) -> list[cl.ChatProfile]:
    return [
        cl.ChatProfile(
            name=PROFILE_ASK,
            markdown_description="Chat with the indexed documents. Answers cite their sources.",
            default=True,
        ),
        cl.ChatProfile(
            name=PROFILE_MANAGE,
            markdown_description="Upload and ingest documents, re-index or delete them.",
        ),
    ]


@cl.on_chat_start
async def on_chat_start() -> None:
    if _profile() == PROFILE_MANAGE:
        await _manage_start()
    else:
        await _ask_start()


@cl.on_settings_update
async def on_settings_update(settings: dict) -> None:
    if _profile() == PROFILE_MANAGE:
        cl.user_session.set("ingest_options", settings)
        await cl.Message(content="Ingestion options updated for this session.").send()
        return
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
    if _profile() == PROFILE_MANAGE:
        if not files:
            await cl.Message(
                content="This is the document manager: use the buttons below or attach files "
                f"to a message. Pick **{PROFILE_ASK}** in the sidebar to ask questions."
            ).send()
        await _send_document_table()
        return
    question = (message.content or "").strip()
    if question:
        await _answer(question)


# =============================================================== ingestion core
def _ingest_settings():
    """Base settings with this session's ingestion switches applied."""
    s = get_settings()
    opts = cl.user_session.get("ingest_options") or {}
    return s.model_copy(
        update={
            "docling_picture_description": opts.get(
                "describe_figures", s.docling_picture_description
            ),
            "docling_force_ocr": opts.get("full_page_ocr", s.docling_force_ocr),
        }
    )


def _ingest_flags() -> tuple[bool, bool]:
    opts = cl.user_session.get("ingest_options") or {}
    return bool(opts.get("force", False)), bool(opts.get("reparse", False))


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
            result = await cl.make_async(job)(progress)
        except Exception as exc:  # show the failure, keep processing other files
            lines.append(f"Failed: {exc}")
            await _refresh()
            task.status = cl.TaskStatus.FAILED
            await task_list.send()
            return None
        if result.skipped:
            lines.append(f"Already indexed as `{result.doc_id}`. Enable re-indexing to redo it.")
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

    force, reparse = _ingest_flags()
    settings = _ingest_settings()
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
                path, metadata, force=force, reparse=reparse, settings=settings,
                progress=progress, display_name=name,
            )

        if await _run_job(f"Ingest {name}", job, task, task_list):
            ok += 1
    task_list.status = f"Finished: {ok}/{len(valid)} file(s) ingested"
    await task_list.send()
    await cl.Message(content=task_list.status + ".").send()
    if _profile() == PROFILE_ASK:
        await _send_ask_settings()  # refresh the search-scope list


# ============================================================ manage documents
async def _manage_start() -> None:
    s = get_settings()
    cl.user_session.set(
        "ingest_options",
        {
            "force": False,
            "reparse": False,
            "describe_figures": s.docling_picture_description,
            "full_page_ocr": s.docling_force_ocr,
        },
    )
    await cl.ChatSettings(
        [
            Switch(id="force", label="Re-index files that are already indexed", initial=False),
            Switch(
                id="reparse",
                label="Re-run Docling parsing (ignore the cached parse)",
                initial=False,
            ),
            Switch(
                id="describe_figures",
                label=f"Describe figures with the vision LLM ({s.picture_description_model})",
                initial=s.docling_picture_description,
            ),
            Switch(
                id="full_page_ocr",
                label="Full-page OCR (scans with a broken text layer)",
                initial=s.docling_force_ocr,
            ),
        ]
    ).send()
    await cl.Message(
        content=(
            "## Manage documents\n"
            "Upload files to parse them with **Docling** (layout, OCR, tables, figures) and "
            "index them into **Chroma** + **DuckDB**. Supported: "
            f"{', '.join(sorted(SUPPORTED_SUFFIXES))} (up to {MAX_UPLOAD_MB} MB each).\n\n"
            "Ingestion options are in the settings panel (gear icon). You can also attach "
            "files to any message."
        )
    ).send()
    await _send_document_table()


def _busy(func):
    """Show the UI as busy while an action callback runs, and always clear it.

    Chainlit runs action callbacks without a busy state, but AskFileMessage and
    AskActionMessage turn it back on when they finish; without this the stop
    button stays visible and every action button stays disabled."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> None:
        # Chainlit passes arguments by the wrapped function's parameter names.
        await cl.context.emitter.task_start()
        try:
            await func(*args, **kwargs)
        finally:
            await cl.context.emitter.task_end()

    return wrapper


def _fmt_date(value: Any) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if hasattr(value, "strftime") else str(value or "")


async def _send_document_table() -> None:
    docs = sorted(service().metadata.list_documents(), key=lambda d: d["filename"].lower())
    actions = [
        cl.Action(name="upload_docs", payload={}, label="Upload documents", icon="upload"),
        cl.Action(name="refresh_docs", payload={}, label="Refresh", icon="refresh-cw"),
    ]
    if not docs:
        content = "**No documents indexed yet.** Click *Upload documents* to add some."
    else:
        rows = [
            f"| {i} | {d['filename']} | `{d['doc_id'][:8]}` | {d['num_pages']} | "
            f"{d['num_chunks']} | {d['num_tables']} | {d['num_pictures']} | "
            f"{_fmt_date(d['ingested_at'])} |"
            for i, d in enumerate(docs, 1)
        ]
        content = (
            f"**Indexed documents ({len(docs)})**\n\n"
            "| # | Document | ID | Pages | Chunks | Tables | Figures | Ingested |\n"
            "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows)
        )
        for i, d in enumerate(docs, 1):
            payload = {"doc_id": d["doc_id"], "filename": d["filename"]}
            actions.append(
                cl.Action(name="reindex_doc", payload=payload, label=f"Re-index #{i}",
                          tooltip=f"Re-index {d['filename']}", icon="rotate-cw")
            )
            actions.append(
                cl.Action(name="delete_doc", payload=payload, label=f"Delete #{i}",
                          tooltip=f"Delete {d['filename']}", icon="trash-2")
            )
    await cl.Message(content=content, actions=actions).send()


@cl.action_callback("upload_docs")
@_busy
async def on_upload(_action: cl.Action) -> None:
    files = await cl.AskFileMessage(
        content="Select the documents to ingest.",
        accept=UPLOAD_ACCEPT,
        max_size_mb=MAX_UPLOAD_MB,
        max_files=MAX_UPLOAD_FILES,
        timeout=600,
    ).send()
    if files:
        await _ingest_uploads(files)
        await _send_document_table()


@cl.action_callback("refresh_docs")
@_busy
async def on_refresh(_action: cl.Action) -> None:
    await _send_document_table()


@cl.action_callback("reindex_doc")
@_busy
async def on_reindex(action: cl.Action) -> None:
    doc_id, name = action.payload["doc_id"], action.payload["filename"]
    _, reparse = _ingest_flags()
    settings = _ingest_settings()
    metadata = service().metadata
    task_list = cl.TaskList(status=f"Re-indexing {name}")
    task = cl.Task(title=name)
    await task_list.add_task(task)

    def job(progress):
        return reindex_document(doc_id, metadata, reparse=reparse, settings=settings,
                                progress=progress)

    result = await _run_job(f"Re-index {name}", job, task, task_list)
    task_list.status = "Re-indexed" if result else "Re-index failed"
    await task_list.send()
    await _send_document_table()


@cl.action_callback("delete_doc")
@_busy
async def on_delete(action: cl.Action) -> None:
    doc_id, name = action.payload["doc_id"], action.payload["filename"]
    res = await cl.AskActionMessage(
        content=(
            f"Delete **{name}**? This removes its vectors, metadata, original file and "
            "parsed output from `data/`. It cannot be undone."
        ),
        actions=[
            cl.Action(name="confirm", payload={"ok": True}, label="Delete", icon="trash-2"),
            cl.Action(name="cancel", payload={"ok": False}, label="Cancel"),
        ],
        timeout=120,
    ).send()
    if not res or not res.get("payload", {}).get("ok"):
        await cl.Message(content="Deletion cancelled.").send()
        return
    await cl.make_async(delete_document)(doc_id, service().metadata)
    await cl.Message(content=f"Deleted **{name}**.").send()
    await _send_document_table()


# =============================================================== ask documents
def _doc_options() -> tuple[list[str], dict[str, str]]:
    docs = service().metadata.list_documents()
    labels = {f"{d['filename']} ({d['doc_id'][:8]})": d["doc_id"] for d in docs}
    return [ALL_DOCS, *labels.keys()], labels


async def _send_ask_settings() -> None:
    s = get_settings()
    providers = available_providers()
    provider = cl.user_session.get("provider") or (
        s.llm_provider if s.llm_provider in providers else providers[0]
    )
    options, labels = _doc_options()
    cl.user_session.set("doc_labels", labels)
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
            f"No documents indexed yet. Open **{PROFILE_MANAGE}** in the sidebar "
            "to upload some, or attach a file to a message."
        )
    provider = cl.user_session.get("provider")
    await cl.Message(
        content=(
            "## Multimodal Document RAG\n"
            "Docling - Chroma - DuckDB - LangGraph\n\n"
            f"{intro}\n\n_LLM: `{provider}` (change it in the settings panel). "
            f"Add or remove documents in **{PROFILE_MANAGE}** (sidebar)._"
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
