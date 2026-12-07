"""Docling-based multimodal parsing and chunking.

A PDF (or DOCX/PPTX/HTML/image) is converted by Docling's layout model into a
``DoclingDocument`` that keeps reading order, headings, tables and figures.
From it we derive three kinds of chunks:

* text    - Docling ``HybridChunker`` (structure-aware, token-bounded)
* table   - each table exported as Markdown (+ a cropped image of the table)
* picture - each figure: caption + optional VLM description (+ cropped image)

Page renders are also saved so the UI can show the cited page next to answers.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .config import Settings, get_settings

log = logging.getLogger(__name__)

TOKENIZER_FALLBACK = "sentence-transformers/all-MiniLM-L6-v2"
SKIP_LABELS = {"table", "picture", "chart", "page_header", "page_footer"}


@dataclass
class ParsedChunk:
    index: int
    modality: str  # text | table | picture
    text: str  # what gets embedded (contextualised with headings)
    raw_text: str  # what gets shown / sent to the LLM
    page_start: int | None
    page_end: int | None
    headings: list[str] = field(default_factory=list)
    image_path: str | None = None


@dataclass
class ParsedDocument:
    doc_id: str
    filename: str
    sha256: str
    num_pages: int
    num_tables: int
    num_pictures: int
    markdown: str
    parsed_path: str
    page_images: dict[int, str]
    chunks: list[ParsedChunk]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache
def _converter(
    ocr: bool,
    ocr_engine: str,
    force_ocr: bool,
    ocr_lang: str,
    tables: bool,
    describe_pictures: bool,
    pd_url: str,
    pd_model: str,
    images_scale: float,
):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = ocr
    if ocr:
        langs = [x.strip() for x in ocr_lang.split(",") if x.strip()]
        if ocr_engine == "easyocr":  # requires `uv pip install easyocr`
            from docling.datamodel.pipeline_options import EasyOcrOptions

            opts.ocr_options = EasyOcrOptions(lang=langs, force_full_page_ocr=force_ocr)
        else:
            from docling.datamodel.pipeline_options import OcrMode, RapidOcrOptions

            opts.ocr_options = RapidOcrOptions(
                lang=langs[:1] or ["latin"],
                mode=OcrMode.FULL_PAGE if force_ocr else OcrMode.DEFAULT,
                replace_broken_text_layer=True,
            )
    opts.do_table_structure = tables
    if tables:
        opts.table_structure_options.do_cell_matching = True
    opts.images_scale = images_scale
    opts.generate_page_images = True
    opts.generate_picture_images = True
    opts.generate_table_images = True

    if describe_pictures:
        from docling.datamodel.pipeline_options import PictureDescriptionApiOptions

        opts.enable_remote_services = True
        opts.do_picture_description = True
        opts.picture_description_options = PictureDescriptionApiOptions(
            url=pd_url,
            # reasoning_effort=none stops "thinking" VLMs (gemma4, qwen3...) from
            # spending the token budget on hidden reasoning.
            params={"model": pd_model, "reasoning_effort": "none", "max_tokens": 400},
            prompt=(
                "Describe this figure in detail for a search index: what it shows, any "
                "text, labels, numbers or relationships. Answer in the document's language."
            ),
            timeout=180,
            picture_area_threshold=0.05,  # skip logos / emblems
        )

    fmt = PdfFormatOption(pipeline_options=opts)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: fmt,
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
        }
    )


@lru_cache
def _chunker(tokenizer_model: str, max_tokens: int):
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_model)
    except Exception:  # embedding model is not a HF model (ollama/gemini)
        tok = AutoTokenizer.from_pretrained(TOKENIZER_FALLBACK)
    return HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tok, max_tokens=max_tokens), merge_peers=True
    )


def _pages(item) -> list[int]:
    return [p.page_no for p in getattr(item, "prov", []) or []]


def _label(item) -> str:
    lbl = getattr(item, "label", "")
    return str(getattr(lbl, "value", lbl)).lower()


_PAGE_NO = re.compile(r"^\W*(?:\d{1,4}\W*)?$")  # "2", "- 3 -", "\\", ".." ...


def _norm(text: str) -> str:
    return re.sub(r"[^\w ]", "", text).strip().lower()


def drop_running_headers(doc, min_pages: int = 3, max_len: int = 80, edge: int = 3) -> int:
    """Move page furniture that the layout model put in the body to the furniture layer.

    Scanned documents often repeat a letterhead on every page ("PRESIDEN REPUBLIK
    INDONESIA") and Docling reads it as a section header. Left in, it starts a new
    section on every page, so an article that runs across a page break is cut in
    two and its continuation loses its real heading ("Pasal 1"). Stray page numbers
    end up as body text too. Returns how many items were moved."""
    from docling_core.types.doc import ContentLayer

    # Only the first and last few items of each page (in reading order) can be
    # furniture; repeated text in the middle of a page ("Cukup jelas.") is content.
    by_page: dict[int, list] = defaultdict(list)
    for it, _ in doc.iterate_items():
        if getattr(it, "text", None) is not None and getattr(it, "prov", None):
            if _label(it) not in ("title", "caption"):
                by_page[_pages(it)[0]].append(it)
    edges = [it for items in by_page.values() for it in items[:edge] + items[-edge:]]
    edges = list({id(it): it for it in edges}.values())

    pages_of: dict[str, set[int]] = defaultdict(set)
    for it in edges:
        key = _norm(it.text)
        if key and len(it.text) <= max_len:
            pages_of[key].update(_pages(it))
    threshold = max(min_pages, len(doc.pages) // 4)
    repeated = {k for k, pages in pages_of.items() if len(pages) >= threshold}

    moved = 0
    for it in edges:
        text = it.text.strip()
        if _PAGE_NO.match(text) or (len(text) <= max_len and _norm(text) in repeated):
            it.content_layer = ContentLayer.FURNITURE
            moved += 1
    return moved


def _picture_description(pic) -> str:
    """Docling stores VLM output either in `meta.description` (new) or annotations (old)."""
    meta = getattr(pic, "meta", None)
    desc = getattr(meta, "description", None) if meta else None
    if desc is not None and getattr(desc, "text", None):
        return desc.text
    for ann in getattr(pic, "annotations", []) or []:
        if getattr(ann, "kind", "") == "description" and getattr(ann, "text", None):
            return ann.text
    return ""


def _picture_inner_text(pic, doc) -> str:
    """Text Docling found inside a figure (labels of a diagram, chart axes...)."""
    parts = []
    for child in getattr(pic, "children", []) or []:
        try:
            item = child.resolve(doc)
        except Exception:
            continue
        txt = getattr(item, "text", "")
        if txt and txt.strip():
            parts.append(txt.strip())
    return " | ".join(parts)


def parse_document(
    path: Path, settings: Settings | None = None, reparse: bool = False
) -> ParsedDocument:
    """Convert `path` with Docling and chunk it.

    The Docling result is cached in ``data/parsed/<doc_id>.json``; unless
    ``reparse`` is set, a cached parse is reused (OCR on scans is slow)."""
    s = settings or get_settings()
    path = Path(path)
    sha = file_sha256(path)
    doc_id = sha[:16]
    parsed_path = s.parsed_dir / f"{doc_id}.json"

    if parsed_path.exists() and not reparse:
        from docling_core.types.doc import DoclingDocument

        log.info("Docling: reusing cached parse %s", parsed_path.name)
        doc = DoclingDocument.load_from_json(parsed_path)
    else:
        doc = _convert(path, s)
        doc.save_as_json(parsed_path)
    return _build(doc, doc_id, sha, path.name, parsed_path, s)


def _convert(path: Path, s: Settings):
    converter = _converter(
        s.docling_ocr,
        s.docling_ocr_engine,
        s.docling_force_ocr,
        s.docling_ocr_lang,
        s.docling_table_structure,
        s.docling_picture_description,
        s.picture_description_url,
        s.picture_description_model,
        s.images_scale,
    )
    log.info("Docling: converting %s", path.name)
    return converter.convert(str(path)).document


def _build(doc, doc_id: str, sha: str, filename: str, parsed_path: Path, s: Settings):
    img_dir = s.images_dir / doc_id
    img_dir.mkdir(parents=True, exist_ok=True)
    moved = drop_running_headers(doc)
    if moved:
        log.info("Docling: moved %d running header/page-number item(s) out of the body", moved)
    markdown = doc.export_to_markdown()
    (s.parsed_dir / f"{doc_id}.md").write_text(markdown, encoding="utf-8")

    # ---- page renders -----------------------------------------------------
    page_images: dict[int, str] = {}
    for page_no, page in doc.pages.items():
        img = getattr(page, "image", None)
        if img is not None and img.pil_image is not None:
            p = img_dir / f"page-{page_no}.png"
            img.pil_image.save(p)
            page_images[page_no] = str(p)

    chunks: list[ParsedChunk] = []

    # ---- text chunks ------------------------------------------------------
    tok_model = s.hf_embedding_model if s.embedding_provider == "huggingface" else TOKENIZER_FALLBACK
    chunker = _chunker(tok_model, s.chunk_max_tokens)
    for ch in chunker.chunk(dl_doc=doc):
        items = ch.meta.doc_items
        if items and all(_label(it) in SKIP_LABELS for it in items):
            continue  # tables / pictures are indexed separately below
        raw = ch.text.strip()
        if len(raw) < 20:
            continue
        pages = sorted({p for it in items for p in _pages(it)})
        chunks.append(
            ParsedChunk(
                index=len(chunks),
                modality="text",
                text=chunker.contextualize(chunk=ch),
                raw_text=raw,
                page_start=pages[0] if pages else None,
                page_end=pages[-1] if pages else None,
                headings=list(ch.meta.headings or []),
            )
        )

    # ---- tables -----------------------------------------------------------
    for t_i, table in enumerate(doc.tables):
        md = table.export_to_markdown(doc=doc).strip()
        caption = table.caption_text(doc).strip()
        if not md:
            continue
        pages = _pages(table)
        image_path = None
        img = table.get_image(doc)
        if img is not None:
            image_path = str(img_dir / f"table-{t_i}.png")
            img.save(image_path)
        body = f"{caption}\n\n{md}" if caption else md
        chunks.append(
            ParsedChunk(
                index=len(chunks),
                modality="table",
                text=f"Table: {body}",
                raw_text=body,
                page_start=pages[0] if pages else None,
                page_end=pages[-1] if pages else None,
                image_path=image_path,
            )
        )

    # ---- pictures ---------------------------------------------------------
    for p_i, pic in enumerate(doc.pictures):
        pages = _pages(pic)
        image_path = None
        img = pic.get_image(doc)
        if img is not None:
            if img.width < 64 or img.height < 64:
                continue  # logos, bullets, stamps fragments
            image_path = str(img_dir / f"picture-{p_i}.png")
            img.save(image_path)
        caption = pic.caption_text(doc).strip()
        desc = _picture_description(pic).strip()
        body = "\n".join(x for x in (caption, desc) if x)
        if not body:
            continue  # nothing searchable; image still on disk
        chunks.append(
            ParsedChunk(
                index=len(chunks),
                modality="picture",
                text=f"Figure: {body}",
                raw_text=body,
                page_start=pages[0] if pages else None,
                page_end=pages[-1] if pages else None,
                image_path=image_path,
            )
        )

    return ParsedDocument(
        doc_id=doc_id,
        filename=filename,
        sha256=sha,
        num_pages=len(doc.pages),
        num_tables=len(doc.tables),
        num_pictures=len(doc.pictures),
        markdown=markdown,
        parsed_path=str(parsed_path),
        page_images=page_images,
        chunks=chunks,
    )
