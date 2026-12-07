"""DuckDB-backed metadata store.

Holds everything that is *not* a vector: document registry, per-chunk
provenance (page, headings, modality, image path) and a query log.
Chroma stores the embeddings; the two are joined on ``chunk_id``.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id          VARCHAR PRIMARY KEY,
    filename        VARCHAR NOT NULL,
    sha256          VARCHAR NOT NULL UNIQUE,
    num_pages       INTEGER,
    num_chunks      INTEGER,
    num_tables      INTEGER,
    num_pictures    INTEGER,
    parser          VARCHAR,
    embedding_model VARCHAR,
    raw_path        VARCHAR,
    parsed_path     VARCHAR,
    ingested_at     TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     VARCHAR PRIMARY KEY,
    doc_id       VARCHAR NOT NULL,
    chunk_index  INTEGER NOT NULL,
    modality     VARCHAR NOT NULL,      -- text | table | picture
    page_start   INTEGER,
    page_end     INTEGER,
    headings     VARCHAR,               -- JSON array
    text         VARCHAR NOT NULL,
    image_path   VARCHAR
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE SEQUENCE IF NOT EXISTS query_log_seq;
CREATE TABLE IF NOT EXISTS query_log (
    id          BIGINT PRIMARY KEY DEFAULT nextval('query_log_seq'),
    asked_at    TIMESTAMP NOT NULL,
    question    VARCHAR NOT NULL,
    provider    VARCHAR,
    model       VARCHAR,
    answer      VARCHAR,
    chunk_ids   VARCHAR,                -- JSON array
    latency_ms  INTEGER
);
"""


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    sha256: str
    num_pages: int
    num_chunks: int
    num_tables: int
    num_pictures: int
    parser: str
    embedding_model: str
    raw_path: str
    parsed_path: str
    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    modality: str
    page_start: int | None
    page_end: int | None
    headings: list[str]
    text: str
    image_path: str | None = None


class MetadataStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._lock = threading.Lock()
        with self._conn() as con:
            con.execute(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        # One short-lived connection per operation, serialised by a lock:
        # simple and safe for Chainlit's threaded callbacks.
        with self._lock:
            con = duckdb.connect(self.path)
            try:
                yield con
            finally:
                con.close()

    # ---------------------------------------------------------------- docs
    def get_document_by_hash(self, sha256: str) -> dict[str, Any] | None:
        rows = self._query("SELECT * FROM documents WHERE sha256 = ?", [sha256])
        return rows[0] if rows else None

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        rows = self._query("SELECT * FROM documents WHERE doc_id = ?", [doc_id])
        return rows[0] if rows else None

    def list_documents(self) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM documents ORDER BY ingested_at DESC")

    def add_document(self, doc: DocumentRecord, chunks: list[ChunkRecord]) -> None:
        with self._conn() as con:
            con.begin()
            try:
                con.execute("DELETE FROM chunks WHERE doc_id = ?", [doc.doc_id])
                con.execute("DELETE FROM documents WHERE doc_id = ?", [doc.doc_id])
                con.execute(
                    "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        doc.doc_id, doc.filename, doc.sha256, doc.num_pages, doc.num_chunks,
                        doc.num_tables, doc.num_pictures, doc.parser, doc.embedding_model,
                        doc.raw_path, doc.parsed_path, doc.ingested_at,
                    ],
                )
                if chunks:
                    con.executemany(
                        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
                        [
                            [
                                c.chunk_id, c.doc_id, c.chunk_index, c.modality, c.page_start,
                                c.page_end, json.dumps(c.headings, ensure_ascii=False), c.text,
                                c.image_path,
                            ]
                            for c in chunks
                        ],
                    )
                con.commit()
            except Exception:
                con.rollback()
                raise

    def delete_document(self, doc_id: str) -> None:
        with self._conn() as con:
            con.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
            con.execute("DELETE FROM documents WHERE doc_id = ?", [doc_id])

    # -------------------------------------------------------------- chunks
    def get_chunks(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self._query(
            f"""SELECT c.*, d.filename FROM chunks c JOIN documents d USING (doc_id)
                WHERE c.chunk_id IN ({placeholders})""",
            chunk_ids,
        )
        return {r["chunk_id"]: r for r in rows}

    def all_chunks(self) -> list[dict[str, Any]]:
        """Every chunk's id, document, headings and text (for the BM25 index)."""
        return self._query("SELECT chunk_id, doc_id, headings, text FROM chunks")

    def chunks_version(self) -> tuple:
        """Changes whenever a document is added, re-indexed or deleted."""
        rows = self._query(
            "SELECT COUNT(*) AS n, SUM(num_chunks) AS c, MAX(ingested_at) AS t FROM documents"
        )
        r = rows[0]
        return (r["n"], r["c"], str(r["t"]))

    def chunk_stats(self) -> list[dict[str, Any]]:
        return self._query(
            "SELECT modality, COUNT(*) AS n FROM chunks GROUP BY modality ORDER BY n DESC"
        )

    # ----------------------------------------------------------- query log
    def log_query(
        self,
        question: str,
        provider: str,
        model: str,
        answer: str,
        chunk_ids: list[str],
        latency_ms: int,
    ) -> None:
        with self._conn() as con:
            con.execute(
                """INSERT INTO query_log (asked_at, question, provider, model, answer,
                   chunk_ids, latency_ms) VALUES (?,?,?,?,?,?,?)""",
                [datetime.now(timezone.utc), question, provider, model, answer,
                 json.dumps(chunk_ids), latency_ms],
            )

    def recent_queries(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM query_log ORDER BY id DESC LIMIT ?", [limit])

    # ------------------------------------------------------------- helpers
    def _query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        with self._conn() as con:
            cur = con.execute(sql, params or [])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
