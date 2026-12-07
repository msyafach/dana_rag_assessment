from docling_core.types.doc import ContentLayer, DocItemLabel, DoclingDocument, ProvenanceItem
from docling_core.types.doc.base import BoundingBox, Size

from rag.parsing import drop_running_headers


def _prov(page):
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))


def test_running_header_and_page_numbers_leave_the_body():
    doc = DoclingDocument(name="t")
    for p in range(1, 6):
        doc.add_page(page_no=p, size=Size(width=100, height=100))
    doc.add_heading("Pasal 1", prov=_prov(1))
    doc.add_text(DocItemLabel.TEXT, "Dalam Peraturan ini yang dimaksud dengan:", prov=_prov(1))
    for p in range(2, 6):
        doc.add_heading("PRESIDEN REPUBLIK INDONESIA", prov=_prov(p))
        doc.add_text(DocItemLabel.TEXT, f"- {p} -", prov=_prov(p))
        doc.add_text(DocItemLabel.TEXT, f"Definisi nomor {p} yang panjang.", prov=_prov(p))
        doc.add_text(DocItemLabel.TEXT, "Cukup jelas.", prov=_prov(p))
        doc.add_text(DocItemLabel.TEXT, f"Isi lanjutan halaman {p}.", prov=_prov(p))
        doc.add_text(DocItemLabel.TEXT, f"Penutup halaman {p}.", prov=_prov(p))
        doc.add_text(DocItemLabel.TEXT, f"Akhir halaman {p}.", prov=_prov(p))

    assert drop_running_headers(doc) == 8
    body = [it.text for it, _ in doc.iterate_items() if hasattr(it, "text")]
    assert "PRESIDEN REPUBLIK INDONESIA" not in body
    assert not any(t.startswith("- ") for t in body)
    assert "Pasal 1" in body and body.count("Cukup jelas.") == 4  # mid-page text stays
    furniture = list(doc.iterate_items(included_content_layers={ContentLayer.FURNITURE}))
    assert len(furniture) == 8
