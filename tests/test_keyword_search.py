from rag import keyword_search as ks


def _rows():
    return [
        {"chunk_id": "a", "doc_id": "d1", "headings": '["Pasal 1"]', "text": "Pelayanan publik adalah kegiatan"},
        {"chunk_id": "b", "doc_id": "d1", "headings": '["Pasal 10"]', "text": "Pengaduan dapat dilakukan oleh setiap orang"},
        {"chunk_id": "c", "doc_id": "d2", "headings": '["Pasal 2"]', "text": "Pengadu mempunyai hak, pasal 1 berlaku"},
    ]


def test_tokenize_joins_article_references():
    toks = ks.tokenize("Apa isi dari Pasal 1 ayat (2)?")
    assert "pasal_1" in toks and "ayat_2" in toks
    assert "apa" not in toks and "dari" not in toks


def test_bm25_prefers_the_exact_article():
    index = ks.BM25Index(_rows())
    ranked = [cid for cid, _ in index.search("apa isi dari pasal 1", k=3)]
    assert ranked[0] == "a"
    assert "b" not in ranked  # "Pasal 10" shares no token with "pasal 1"


def test_bm25_respects_document_filter_and_empty_query():
    index = ks.BM25Index(_rows())
    assert [cid for cid, _ in index.search("pasal 1", k=3, doc_ids=["d2"])] == ["c"]
    assert index.search("apa yang", k=3) == []


def test_rrf_rewards_agreement():
    fused = ks.rrf([["x", "y", "z"], ["y", "w"]], k=60)
    assert [cid for cid, _ in fused][:2] == ["y", "x"]
    assert abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-12


def test_words_in_most_chunks_are_ignored():
    rows = [
        {"chunk_id": str(i), "doc_id": "d", "headings": f'["Pasal {i}"]', "text": f"pengaduan nomor {i}"}
        for i in range(2, 12)
    ]
    rows.append({"chunk_id": "def", "doc_id": "d", "headings": '["Pasal 1"]', "text": "Pengaduan adalah keluhan"})
    index = ks.BM25Index(rows)
    assert {"pasal", "pengaduan"} <= index.common
    assert index.search("apa yang dimaksud dengan pengaduan", k=5) == []  # vector search decides
    assert index.search("isi pasal 1", k=5)[0][0] == "def"
