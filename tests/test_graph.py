from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from rag import graph as graph_mod
from rag.metadata_store import ChunkRecord, DocumentRecord, MetadataStore


def _store(tmp_path):
    store = MetadataStore(tmp_path / "m.duckdb")
    store.add_document(
        DocumentRecord("d1", "perpres.pdf", "sha", 1, 1, 0, 0, "docling", "hf", "r", "p"),
        [ChunkRecord("d1:0", "d1", 0, "text", 3, 3, ["BAB I"], "Pengaduan adalah ...")],
    )
    return store


def test_generate_path_with_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        graph_mod.vector_store,
        "search",
        lambda q, k, doc_ids=None: [(Document("x", metadata={"chunk_id": "d1:0"}), 0.9)],
    )
    llm = FakeListChatModel(responses=["Pengaduan adalah penyampaian keluhan [1]."])
    g = graph_mod.build_graph(llm, _store(tmp_path), k=3)
    out = g.invoke({"question": "Apa itu pengaduan?", "history": [], "steps": []})

    assert out["answer"].endswith("[1].")
    assert out["sources"][0]["filename"] == "perpres.pdf"
    assert out["sources"][0]["page_start"] == 3
    assert out["sources"][0]["headings"] == ["BAB I"]
    assert out["steps"] == ["contextualize:skip", "retrieve:1", "generate"]


def test_no_answer_when_nothing_retrieved(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_mod.vector_store, "search", lambda q, k, doc_ids=None: [])
    llm = FakeListChatModel(responses=["should not be called"])
    g = graph_mod.build_graph(llm, _store(tmp_path))
    out = g.invoke({"question": "?", "history": [], "steps": []})
    assert out["answer"] == graph_mod.NO_ANSWER_TEXT


def test_history_triggers_contextualize(tmp_path, monkeypatch):
    seen = {}

    def fake_search(q, k, doc_ids=None):
        seen["q"] = q
        return []

    monkeypatch.setattr(graph_mod.vector_store, "search", fake_search)
    llm = FakeListChatModel(responses=["Siapa yang mengelola pengaduan pelayanan publik?"])
    g = graph_mod.build_graph(llm, _store(tmp_path))
    hist = [HumanMessage("Apa itu pengaduan?"), AIMessage("...")]
    g.invoke({"question": "Siapa pengelolanya?", "history": hist, "steps": []})
    assert seen["q"] == "Siapa yang mengelola pengaduan pelayanan publik?"


def test_to_history_limits_turns():
    msgs = graph_mod.to_history([(f"q{i}", f"a{i}") for i in range(10)], max_turns=2)
    assert [m.content for m in msgs] == ["q8", "a8", "q9", "a9"]


def test_clean_citations_drops_out_of_range():
    assert graph_mod.clean_citations("A [1][8]. B [3].", 3) == "A [1]. B [3]."



def test_hybrid_retrieval_fuses_keyword_and_vector_hits(tmp_path, monkeypatch):
    store = MetadataStore(tmp_path / "m.duckdb")
    chunks = [
        ChunkRecord("d1:0", "d1", 0, "text", 2, 3, ["Pasal 1"], "1. Pelayanan publik adalah ..."),
        ChunkRecord("d1:1", "d1", 1, "text", 3, 4, ["Pasal 1"], "6. Pengelola pengaduan ..."),
        ChunkRecord("d1:2", "d1", 2, "text", 9, 9, ["Pasal 10"], "Pengaduan dapat dilakukan ..."),
    ]
    store.add_document(
        DocumentRecord("d1", "perpres.pdf", "sha", 14, 3, 0, 0, "docling", "hf", "r", "p"), chunks
    )
    # the vector search ranks Pasal 10 first and misses the first Pasal 1 chunk
    monkeypatch.setattr(
        graph_mod.vector_store,
        "search",
        lambda q, k, doc_ids=None: [
            (Document("x", metadata={"chunk_id": "d1:2"}), 0.85),
            (Document("x", metadata={"chunk_id": "d1:1"}), 0.80),
        ],
    )
    g = graph_mod.build_graph(FakeListChatModel(responses=["ok [1]"]), store, k=3)
    out = g.invoke({"question": "apa isi dari pasal 1", "history": [], "steps": []})
    ids = [s["chunk_id"] for s in out["sources"]]
    assert ids[0] == "d1:1"  # found by both searches
    assert "d1:0" in ids  # found only by BM25, the vector search missed it
    assert out["sources"][0]["headings"] == ["Pasal 1"]


def test_message_text_handles_gemini_parts():
    assert graph_mod.message_text("plain") == "plain"
    parts = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "Isi Pasal 3 "},
        {"type": "text", "text": "adalah ..."},
    ]
    assert graph_mod.message_text(parts) == "Isi Pasal 3 adalah ..."
    assert graph_mod.message_text(None) == ""
