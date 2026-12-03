from rag.metadata_store import ChunkRecord, DocumentRecord, MetadataStore


def _doc(doc_id="abc", sha="sha-abc"):
    return DocumentRecord(
        doc_id=doc_id, filename="x.pdf", sha256=sha, num_pages=2, num_chunks=2, num_tables=1,
        num_pictures=0, parser="docling", embedding_model="hf:test", raw_path="r", parsed_path="p",
    )


def _chunks(doc_id="abc"):
    return [
        ChunkRecord(f"{doc_id}:0", doc_id, 0, "text", 1, 1, ["BAB I"], "Pasal 1 ..."),
        ChunkRecord(f"{doc_id}:1", doc_id, 1, "table", 2, 2, [], "| a | b |", "t.png"),
    ]


def test_add_and_read(tmp_path):
    store = MetadataStore(tmp_path / "m.duckdb")
    store.add_document(_doc(), _chunks())

    assert store.get_document_by_hash("sha-abc")["doc_id"] == "abc"
    assert store.get_document_by_hash("nope") is None
    got = store.get_chunks(["abc:0", "abc:1"])
    assert got["abc:0"]["filename"] == "x.pdf"
    assert got["abc:1"]["modality"] == "table"
    assert {r["modality"] for r in store.chunk_stats()} == {"text", "table"}


def test_reingest_replaces_chunks(tmp_path):
    store = MetadataStore(tmp_path / "m.duckdb")
    store.add_document(_doc(), _chunks())
    store.add_document(_doc(), _chunks()[:1])
    assert len(store.get_chunks(["abc:0", "abc:1"])) == 1


def test_delete_and_query_log(tmp_path):
    store = MetadataStore(tmp_path / "m.duckdb")
    store.add_document(_doc(), _chunks())
    store.log_query("q?", "ollama", "m", "a", ["abc:0"], 12)
    assert store.recent_queries()[0]["question"] == "q?"
    store.delete_document("abc")
    assert store.list_documents() == []
