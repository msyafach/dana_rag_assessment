"""Ingestion pipeline: raw file -> Docling -> chunks -> Chroma + DuckDB."""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from langchain_core.documents import Document

from . import vector_store
from .config import Settings, get_settings
from .metadata_store import ChunkRecord, DocumentRecord, MetadataStore
from .parsing import file_sha256, parse_document
from .providers import embedding_model_name

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".png", ".jpg", ".jpeg", ".tiff"}


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    skipped: bool
    num_pages: int = 0
    num_chunks: int = 0
    by_modality: dict[str, int] | None = None
    seconds: float = 0.0


def get_metadata_store() -> MetadataStore:
    return MetadataStore(get_settings().duckdb_path)


ProgressFn = Callable[[str], None]


def ingest_file(
    path: Path | str,
    metadata: MetadataStore | None = None,
    force: bool = False,
    reparse: bool = False,
    settings: Settings | None = None,
    progress: ProgressFn | None = None,
    display_name: str | None = None,
) -> IngestResult:
    """Index a file. ``force`` re-indexes an already known file (reusing the cached
    Docling parse); ``reparse`` also re-runs Docling (implies ``force``).

    ``settings`` overrides parsing options for this run (e.g. figure descriptions),
    ``progress`` receives a short message at each stage, and ``display_name`` is
    the name shown to users (defaults to the file name)."""
    force = force or reparse
    s = settings or get_settings()
    report = progress or (lambda _msg: None)
    path = Path(path)
    name = display_name or path.name
    suffix = Path(name).suffix.lower() or path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix or name}")
    metadata = metadata or get_metadata_store()

    sha = file_sha256(path)
    existing = metadata.get_document_by_hash(sha)
    if existing and not force:
        log.info("Skipping %s (already ingested as %s)", path.name, existing["doc_id"])
        report("Already indexed, skipped")
        return IngestResult(existing["doc_id"], existing["filename"], skipped=True,
                            num_pages=existing["num_pages"], num_chunks=existing["num_chunks"])

    t0 = time.perf_counter()
    report("Saving the original file")
    raw_path = s.raw_dir / f"{sha[:16]}{suffix}"
    if path.resolve() != raw_path.resolve():
        shutil.copyfile(path, raw_path)

    cached = (s.parsed_dir / f"{sha[:16]}.json").exists() and not reparse
    report(
        "Loading the cached Docling parse"
        if cached
        else "Parsing with Docling (layout, OCR, tables, figures); scans take minutes"
    )
    parsed = parse_document(raw_path, settings=s, reparse=reparse)
    parsed.filename = name  # keep the user-facing name, not the hashed copy
    report(f"Parsed {parsed.num_pages} pages into {len(parsed.chunks)} chunks")

    chunk_records: list[ChunkRecord] = []
    lc_docs: list[Document] = []
    ids: list[str] = []
    for c in parsed.chunks:
        chunk_id = f"{parsed.doc_id}:{c.index:05d}"
        image = c.image_path or parsed.page_images.get(c.page_start or -1)
        chunk_records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                doc_id=parsed.doc_id,
                chunk_index=c.index,
                modality=c.modality,
                page_start=c.page_start,
                page_end=c.page_end,
                headings=c.headings,
                text=c.raw_text,
                image_path=image,
            )
        )
        lc_docs.append(
            Document(
                page_content=c.text,
                metadata={
                    "chunk_id": chunk_id,
                    "doc_id": parsed.doc_id,
                    "filename": parsed.filename,
                    "modality": c.modality,
                    "page_start": c.page_start or 0,
                    "page_end": c.page_end or 0,
                },
            )
        )
        ids.append(chunk_id)

    # Replace any previous version of this document in both stores.
    report(f"Embedding {len(lc_docs)} chunks into Chroma")
    vector_store.delete_document(parsed.doc_id)
    if lc_docs:
        vector_store.add_chunks(lc_docs, ids)

    report("Saving metadata to DuckDB")
    metadata.add_document(
        DocumentRecord(
            doc_id=parsed.doc_id,
            filename=parsed.filename,
            sha256=parsed.sha256,
            num_pages=parsed.num_pages,
            num_chunks=len(chunk_records),
            num_tables=parsed.num_tables,
            num_pictures=parsed.num_pictures,
            parser="docling",
            embedding_model=embedding_model_name(),
            raw_path=str(raw_path),
            parsed_path=parsed.parsed_path,
        ),
        chunk_records,
    )

    by_mod: dict[str, int] = {}
    for c in parsed.chunks:
        by_mod[c.modality] = by_mod.get(c.modality, 0) + 1
    return IngestResult(
        doc_id=parsed.doc_id,
        filename=parsed.filename,
        skipped=False,
        num_pages=parsed.num_pages,
        num_chunks=len(chunk_records),
        by_modality=by_mod,
        seconds=round(time.perf_counter() - t0, 1),
    )


def reindex_document(
    doc_id: str,
    metadata: MetadataStore | None = None,
    reparse: bool = False,
    settings: Settings | None = None,
    progress: ProgressFn | None = None,
) -> IngestResult:
    """Re-index an already ingested document from its stored original file."""
    metadata = metadata or get_metadata_store()
    doc = metadata.get_document(doc_id)
    if doc is None:
        raise ValueError(f"Unknown document: {doc_id}")
    raw = Path(doc["raw_path"])
    if not raw.exists():
        raise FileNotFoundError(f"Original file is missing: {raw}")
    return ingest_file(
        raw, metadata, force=True, reparse=reparse, settings=settings,
        progress=progress, display_name=doc["filename"],
    )


def delete_document(doc_id: str, metadata: MetadataStore | None = None) -> None:
    """Remove a document from Chroma and DuckDB and delete its files in data/."""
    s = get_settings()
    metadata = metadata or get_metadata_store()
    doc = metadata.get_document(doc_id)
    vector_store.delete_document(doc_id)
    metadata.delete_document(doc_id)
    paths = [s.parsed_dir / f"{doc_id}.json", s.parsed_dir / f"{doc_id}.md"]
    if doc and doc.get("raw_path"):
        paths.append(Path(doc["raw_path"]))
    for p in paths:
        p.unlink(missing_ok=True)
    shutil.rmtree(s.images_dir / doc_id, ignore_errors=True)
