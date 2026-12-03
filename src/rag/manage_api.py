"""REST API behind the "Manage documents" page (public/sidebar.js).

Uploads, re-index and delete run as jobs on one background worker, so only one
ingestion touches Docling, Chroma and DuckDB at a time. The page polls
``GET /rag-api/jobs`` to show progress.
"""

from __future__ import annotations

import asyncio
import contextvars
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .config import Settings, get_settings
from .ingest import (
    SUPPORTED_SUFFIXES,
    IngestResult,
    delete_document,
    get_metadata_store,
    ingest_file,
    reindex_document,
)

MAX_UPLOAD_MB = 100
MAX_JOBS_KEPT = 50


@dataclass
class Job:
    id: str
    kind: str  # "ingest" | "reindex"
    filename: str
    status: str = "queued"  # queued | running | done | skipped | failed
    log: list[str] = field(default_factory=list)
    summary: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class JobManager:
    """Runs ingestion jobs one at a time in a worker thread and remembers recent ones."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-ingest")
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def list(self) -> list[dict]:
        with self._lock:
            return [asdict(j) for j in reversed(self._jobs.values())]

    def submit(
        self, kind: str, filename: str, work: Callable[[Callable[[str], None]], IngestResult],
        cleanup: Callable[[], None] | None = None,
    ) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, filename=filename)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > MAX_JOBS_KEPT:
                oldest = next(iter(self._jobs))
                if self._jobs[oldest].status in ("queued", "running"):
                    break
                del self._jobs[oldest]
        self._executor.submit(self._run, job, work, cleanup)
        return job

    def run_exclusive(self, fn: Callable[[], Any]) -> asyncio.Future:
        """Run a task on the worker after queued jobs and await it (keeps context vars)."""
        ctx = contextvars.copy_context()
        return asyncio.wrap_future(self._executor.submit(ctx.run, fn))

    def _log(self, job: Job, msg: str) -> None:
        with self._lock:
            job.log.append(f"{datetime.now():%H:%M:%S} {msg}")

    def _run(self, job: Job, work, cleanup) -> None:
        with self._lock:
            job.status = "running"
        try:
            result = work(lambda msg: self._log(job, msg))
            if result.skipped:
                status = "skipped"
                summary = "Already indexed. Tick 'Re-index files that are already indexed' to redo it."
            else:
                status = "done"
                summary = (
                    f"{result.num_pages} pages, {result.num_chunks} chunks in {result.seconds}s"
                )
        except Exception as exc:  # report it on the page, keep the worker alive
            status, summary = "failed", str(exc)
        finally:
            if cleanup:
                cleanup()
        self._log(job, summary)
        with self._lock:
            job.status, job.summary = status, summary


jobs = JobManager()


def _settings_with(describe_figures: bool | None, full_page_ocr: bool | None) -> Settings:
    s = get_settings()
    update: dict[str, Any] = {}
    if describe_figures is not None:
        update["docling_picture_description"] = describe_figures
    if full_page_ocr is not None:
        update["docling_force_ocr"] = full_page_ocr
    return s.model_copy(update=update) if update else s


def _json_doc(d: dict) -> dict:
    out = dict(d)
    for k, v in out.items():
        if hasattr(v, "isoformat"):
            out[k] = v.isoformat(timespec="seconds")
    return out


# Uses Chainlit's auth: open when the app has no login, a valid token otherwise.
def _auth():
    from chainlit.auth import get_current_user

    return Depends(get_current_user)


router = APIRouter(prefix="/rag-api", dependencies=[_auth()])


@router.get("/options")
def options() -> dict:
    s = get_settings()
    return {
        "supported": sorted(SUPPORTED_SUFFIXES),
        "max_upload_mb": MAX_UPLOAD_MB,
        "describe_figures": s.docling_picture_description,
        "full_page_ocr": s.docling_force_ocr,
        "picture_model": s.picture_description_model,
    }


@router.get("/documents")
def list_documents() -> list[dict]:
    docs = get_metadata_store().list_documents()
    return [_json_doc(d) for d in sorted(docs, key=lambda d: d["filename"].lower())]


@router.get("/jobs")
def list_jobs() -> list[dict]:
    return jobs.list()


@router.post("/documents")
async def upload_documents(
    files: list[UploadFile] = File(...),
    force: bool = Form(False),
    reparse: bool = Form(False),
    describe_figures: bool | None = Form(None),
    full_page_ocr: bool | None = Form(None),
) -> dict:
    settings = _settings_with(describe_figures, full_page_ocr)
    metadata = get_metadata_store()
    created, rejected = [], []
    for f in files:
        name = Path(f.filename or "upload").name
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            rejected.append({"filename": name, "reason": "unsupported file type"})
            continue
        tmp_dir = settings.data_dir / "uploads" / uuid.uuid4().hex
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / name
        size = 0
        with tmp.open("wb") as out:
            while chunk := await f.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    break
                out.write(chunk)
        if size > MAX_UPLOAD_MB * 1024 * 1024:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            rejected.append({"filename": name, "reason": f"larger than {MAX_UPLOAD_MB} MB"})
            continue

        def work(progress, tmp=tmp, name=name):
            return ingest_file(
                tmp, metadata, force=force, reparse=reparse, settings=settings,
                progress=progress, display_name=name,
            )

        job = jobs.submit(
            "ingest", name, work, cleanup=lambda d=tmp_dir: shutil.rmtree(d, ignore_errors=True)
        )
        created.append(asdict(job))
    return {"jobs": created, "rejected": rejected}


class ReindexOptions(BaseModel):
    reparse: bool = False
    describe_figures: bool | None = None
    full_page_ocr: bool | None = None


@router.post("/documents/{doc_id}/reindex")
def reindex(doc_id: str, opts: ReindexOptions) -> dict:
    metadata = get_metadata_store()
    doc = metadata.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    settings = _settings_with(opts.describe_figures, opts.full_page_ocr)

    def work(progress):
        return reindex_document(
            doc_id, metadata, reparse=opts.reparse, settings=settings, progress=progress
        )

    return asdict(jobs.submit("reindex", doc["filename"], work))


@router.delete("/documents/{doc_id}")
async def remove(doc_id: str) -> dict:
    metadata = get_metadata_store()
    doc = metadata.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    await jobs.run_exclusive(lambda: delete_document(doc_id, metadata))
    return {"deleted": doc_id, "filename": doc["filename"]}


def mount(app) -> None:
    """Add the routes to Chainlit's FastAPI app, ahead of its catch-all page route."""
    if getattr(app.state, "rag_api_mounted", False):
        return  # already mounted (module reload)
    app.state.rag_api_mounted = True
    before = len(app.router.routes)
    app.include_router(router)
    added = app.router.routes[before:]
    del app.router.routes[before:]
    app.router.routes[0:0] = added
