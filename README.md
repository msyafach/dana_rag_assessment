# Multimodal Document RAG

A local-first **Retrieval-Augmented Generation** system for complex documents
(scanned regulations, reports with tables and figures). Documents are parsed by
**Docling**'s layout model, indexed into **Chroma** (vectors) and **DuckDB**
(metadata), and queried through a **LangGraph** workflow behind a **Chainlit**
chat UI. The LLM can be switched at runtime between **Ollama**, **Gemini** and
**DeepSeek**.

## 1. Overview

What it does:

- **Multimodal parsing**: Docling reconstructs the reading order, headings,
  tables and figures of PDF / DOCX / PPTX / HTML / image files, and runs OCR
  (RapidOCR, Latin script for Indonesian/English) on scanned pages, replacing
  broken embedded text layers.
- **Three chunk types**:
  - **text**: structure-aware chunks from Docling's `HybridChunker`, prefixed
    with their section headings
  - **table**: each table as Markdown, with a cropped image of it
  - **picture**: each figure's caption, the text found inside it (diagram
    labels, chart axes) and a description written by a vision LLM
    (`gemma4:e2b` via Ollama by default), with a cropped image of it
- **Grounded answers with citations**: every answer cites numbered sources
  (`[1]`, `[2]`, ...). In the UI each citation opens the passage plus the page,
  table or figure image it came from.
- **Conversational**: follow-up questions are rewritten into standalone
  questions using the chat history before retrieval.
- **Pluggable LLMs**: switch provider and model from the Chainlit settings
  panel, with no restart.
- **Traceable**: every document, chunk (page, headings, modality, image) and
  query (answer, cited chunks, latency, model) is recorded in DuckDB.

### Architecture

![Architecture: Chainlit UI, LangGraph orchestrator, Docling, Chroma, DuckDB and the selectable LLM](assets/diagrams/architecture.png)

The user asks questions and uploads files through Chainlit. The orchestrator
parses files with Docling (raw files, parsed JSON and page/figure images go to
the local file store), writes chunk vectors to Chroma and chunk metadata to
DuckDB, then answers by embedding the question, retrieving context and
prompting the selected LLM. Answers stream back with their sources.

LangGraph workflow (`src/rag/graph.py`):

![LangGraph workflow: contextualize, retrieve, then generate or no_answer](assets/diagrams/langgraph-flow.png)

| Node | Role |
|------|------|
| `contextualize` | Rewrites a follow-up into a standalone question (skipped on the first turn) |
| `retrieve` | Top-k similarity search in Chroma (optionally limited to one document), joined with DuckDB metadata |
| `generate` | Answers from the numbered context only, citing `[n]`, in the question's language |
| `no_answer` | Fallback when nothing is retrieved |

## 2. Tech stack

| Layer | Technology | Notes |
|-------|------------|-------|
| Document parser | [Docling](https://github.com/docling-project/docling) | Layout analysis, reading order, TableFormer tables, RapidOCR, figure extraction, VLM figure descriptions |
| UI | [Chainlit](https://chainlit.io) | Streaming chat, file upload, settings panel, citations with side panels |
| Vector database | [Chroma](https://www.trychroma.com) | Persistent local store, cosine distance (`langchain-chroma`) |
| Metadata store | [DuckDB](https://duckdb.org) | `documents`, `chunks`, `query_log` tables |
| Orchestration | [LangChain](https://python.langchain.com) + [LangGraph](https://langchain-ai.github.io/langgraph/) | Prompts, model abstractions, stateful graph with streaming |
| LLM | [Ollama](https://ollama.com) / [Gemini](https://ai.google.dev) / [DeepSeek](https://platform.deepseek.com) | Selectable at runtime |
| Embeddings | `intfloat/multilingual-e5-small` (default, local) / Ollama / Gemini | Multilingual, works well for Indonesian |
| Tooling | Python 3.11, [uv](https://docs.astral.sh/uv/), pytest | |

### Project layout

```
app.py                  Chainlit entry point
chainlit.md             UI welcome page
src/rag/
  config.py             Settings (env / .env)
  parsing.py            Docling conversion + text/table/picture chunking
  ingest.py             raw file → Docling → Chroma + DuckDB
  vector_store.py       Chroma wrapper
  metadata_store.py     DuckDB schema and queries
  providers.py          LLM and embedding factories (Ollama / Gemini / DeepSeek)
  graph.py              LangGraph workflow
  service.py            High-level ask / stream API used by the UI and CLI
scripts/
  ingest.py             CLI ingestion
  ask.py                CLI question answering
tests/                  pytest suite (no network or models needed)
docs/                   Your own documents to ingest (git-ignored)
assets/diagrams/        Diagram sources (HTML, diagram-design) and PNG exports
```

## 3. Setup and testing

### Prerequisites

- Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- At least one LLM:
  - **Ollama** (local): install from [ollama.com](https://ollama.com), then pull a
    chat model. The default is Gemma 4 E2B: `ollama pull gemma4:e2b` (any other model works via `OLLAMA_MODEL`)
  - **Gemini**: an API key from [Google AI Studio](https://aistudio.google.com/apikey)
  - **DeepSeek**: an API key from [platform.deepseek.com](https://platform.deepseek.com)

The first ingestion downloads Docling's layout/table models, RapidOCR weights and
the embedding model (about 1 GB in total). After that everything except the
Gemini and DeepSeek calls runs offline.

### Install

```bash
git clone https://github.com/msyafach/dana_rag_assessment.git
cd dana_rag_assessment
uv sync
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

Edit `.env`: set `OLLAMA_MODEL` to a model you have pulled, and/or add
`GOOGLE_API_KEY` / `DEEPSEEK_API_KEY`. A provider shows up in the UI only when
its key is set (Ollama is always listed). See `.env.example` for every option.

### Run the unit tests

```bash
uv run pytest -v
```

The tests cover the DuckDB store, the LangGraph routing (with a fake LLM and a
stubbed retriever) and the provider factory. They need no network and no models.

### Ingest a document

No documents ship with the repository. You can ingest from the UI (see
**Manage documents** below) or from the command line. For the CLI, put the file
in `docs/` (the folder is git-ignored); the examples below call it
`dokumen-contoh.pdf`:

```bash
mkdir docs                  # then copy your file to docs/dokumen-contoh.pdf
uv run python scripts/ingest.py docs/dokumen-contoh.pdf
uv run python scripts/ingest.py docs/          # or every supported file in the folder
```

Ingestion writes:

- `data/raw/`: copy of the original file
- `data/parsed/<doc_id>.json` and `.md`: the Docling document
- `data/images/<doc_id>/`: page renders, table and figure crops
- `data/chroma/`: vectors
- `data/metadata.duckdb`: documents, chunks, query log

Scanned PDFs are dominated by OCR: a 14-page scan took about 3-8 minutes on a
laptop CPU. Re-running skips files that are already indexed
(matched by SHA-256). `--force` re-indexes from the cached Docling parse in
`data/parsed/` (seconds); `--reparse` runs Docling again (needed after changing
OCR or figure-description settings).

### Ask from the command line

```bash
uv run python scripts/ask.py "Apa yang dimaksud dengan pengaduan?"
uv run python scripts/ask.py "Bagaimana pengelola wajib memberikan pelayanan?" --show-context
uv run python scripts/ask.py "Apa yang dimaksud dengan pengaduan?" --provider gemini
```

### Run the chat UI

```bash
uv run chainlit run app.py -w
```

Open http://localhost:8000. The menu at the top left switches between two
modes:

**Manage documents** (ingestion)

1. Click **Upload documents** and pick one or more files (PDF, DOCX, PPTX,
   HTML, Markdown or images, up to 100 MB each), e.g. `dokumen-contoh.pdf`.
2. Each file runs through Docling, Chroma and DuckDB. The *Tasks* panel shows
   per-file status, and each file's step lists the stages with timestamps
   (saving, parsing, chunking, embedding, metadata).
3. The **Indexed documents** table lists pages, chunks, tables and figures per
   document. Each row has **Re-index** (rebuilds from the stored original,
   reusing the cached parse) and **Delete** (asks for confirmation, then removes
   vectors, metadata and the files in `data/`).
4. Ingestion options are in the settings panel (gear icon): re-index files that
   are already indexed, re-run Docling, describe figures with the vision LLM,
   and force full-page OCR. They apply to this session only.

**Ask documents** (chat)

1. Ask a question about the indexed documents, for example
   *"Siapa yang wajib menyediakan sarana pengaduan?"*
2. Click a citation such as `[1]` to see the source passage and its page image.
3. Ask a follow-up, for example *"Bagaimana mekanismenya?"*, to check that
   history-aware rewriting works.
4. Open the settings panel (gear icon) to switch the LLM provider or model, or
   to limit the search to one document.
5. You can also attach a file to any message to index it on the fly.

The example questions come from the document this project was tested with:
Presidential Regulation (Perpres) No. 76/2013 on public service complaint
management, a 14-page scanned PDF, saved as `docs/dokumen-contoh.pdf`. With
that file, expect:

| Question | Expected (from the regulation) |
|----------|--------------------------------|
| Apa yang dimaksud dengan pengaduan? | Definition in Article 1 (complaint about service not meeting the service standard) |
| Apa saja kewajiban penyelenggara dalam pengelolaan pengaduan? | Article 2(2) a-f: announce the handler's office, socialise procedures, receive and resolve complaints, ... |
| Bagaimana pengelola wajib memberikan pelayanan? | Article 13: empathetic, fast, free of charge, confidential, professional, ... |
| Kapan Peraturan Presiden ini ditetapkan dan oleh siapa? | Jakarta, 6 December 2013, President Susilo Bambang Yudhoyono |
| Apa saja asas pengelolaan pengaduan? | Not stated in the regulation: the assistant should say so rather than invent an answer |

### Inspect the metadata store

```bash
uv run python -c "import duckdb; c=duckdb.connect('data/metadata.duckdb', read_only=True); print(c.sql('select filename,num_pages,num_chunks from documents')); print(c.sql('select modality,count(*) from chunks group by 1')); print(c.sql('select question,model,latency_ms from query_log order by id desc limit 5'))"
```

DuckDB allows only one writing process at a time, so stop the Chainlit app
before running the CLI ingestion (or ingest through the UI instead).

### Configuration notes

- **Changing the embedding model** requires re-indexing: delete `data/` and ingest again.
- **Figure descriptions** (`DOCLING_PICTURE_DESCRIPTION`, on by default): a
  vision model behind any OpenAI-compatible endpoint (Ollama's `/v1` with
  `gemma4:e2b` by default) describes every figure larger than 5% of the page,
  so charts and diagrams become searchable. Small logos and emblems are skipped.
  Set it to `false` if no vision model is available.
- **GPU**: Docling and the embedding model use CUDA automatically when a
  CUDA-enabled PyTorch is installed; CPU works, just slower.
