import pytest

from rag import ingest
from rag.config import Settings
from rag.metadata_store import DocumentRecord, MetadataStore


@pytest.fixture
def env(tmp_path, monkeypatch):
    s = Settings(data_dir=tmp_path / "data")
    s.ensure_dirs()
    monkeypatch.setattr(ingest, "get_settings", lambda: s)
    deleted = []
    monkeypatch.setattr(ingest.vector_store, "delete_document", deleted.append)
    store = MetadataStore(s.duckdb_path)
    return s, store, deleted


def _add_doc(s, store, doc_id="abc123"):
    raw = s.raw_dir / f"{doc_id}.pdf"
    raw.write_bytes(b"%PDF")
    (s.parsed_dir / f"{doc_id}.json").write_text("{}")
    (s.parsed_dir / f"{doc_id}.md").write_text("# x")
    (s.images_dir / doc_id).mkdir()
    (s.images_dir / doc_id / "page-1.png").write_bytes(b"png")
    store.add_document(
        DocumentRecord(doc_id, "contoh.pdf", "sha", 1, 0, 0, 0, "docling", "hf", str(raw),
                       str(s.parsed_dir / f"{doc_id}.json")),
        [],
    )
    return raw


def test_delete_removes_vectors_metadata_and_files(env):
    s, store, deleted = env
    raw = _add_doc(s, store)
    ingest.delete_document("abc123", store)

    assert deleted == ["abc123"]
    assert store.get_document("abc123") is None
    assert not raw.exists()
    assert not (s.parsed_dir / "abc123.json").exists()
    assert not (s.images_dir / "abc123").exists()


def test_reindex_uses_stored_file_and_name(env, monkeypatch):
    s, store, _ = env
    raw = _add_doc(s, store)
    calls = {}

    def fake_ingest(path, metadata, **kw):
        calls.update(path=path, **kw)
        return ingest.IngestResult("abc123", kw["display_name"], skipped=False)

    monkeypatch.setattr(ingest, "ingest_file", fake_ingest)
    r = ingest.reindex_document("abc123", store, reparse=True)

    assert calls["path"] == raw
    assert calls["force"] and calls["reparse"]
    assert r.filename == "contoh.pdf"


def test_unsupported_suffix_rejected(env, tmp_path):
    _, store, _ = env
    f = tmp_path / "upload_without_ext"
    f.write_text("x")
    with pytest.raises(ValueError):
        ingest.ingest_file(f, store, display_name="notes.exe")
