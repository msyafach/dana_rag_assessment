# Multimodal Document RAG

Ask questions about your own documents and get answers that point back to the
exact page they came from. It's built for the messy kind of document: scanned
regulations, reports full of tables, PDFs with diagrams.

Everything runs locally by default. Docling parses the files, Chroma and DuckDB
store them, LangGraph runs the question-answering flow, and Chainlit gives you
a chat UI. For the LLM you can pick Ollama, Gemini or DeepSeek, and switch
between them while the app is running.

## 1. What it does

- **Reads documents the way a person would.** Docling works out the layout:
  reading order, headings, tables and figures. Scanned pages get OCR, which
  matters more than you'd think: the sample PDF I tested with had a broken
  embedded text layer, and OCR gave much cleaner text.
- **Handles more than text.** Tables are stored as Markdown. Figures are stored
  with their caption, any text inside them (diagram labels, chart axes) and a
  short description written by a vision model (`gemma4:e2b` on Ollama by
  default), so a question about a chart can still find it.
- **Shows its sources.** Every answer cites numbered sources (`[1]`, `[2]`, ...).
  Click one in the UI to see the passage and a picture of the page, table or
  figure it came from. If the answer isn't in the documents, it says so instead
  of making something up.
- **Finds exact references too.** Embeddings are good at meaning but can't
  tell "Pasal 1" from "Pasal 10". So every question also runs a BM25 keyword
  search (`src/rag/keyword_search.py`), and the two result lists are merged
  with Reciprocal Rank Fusion. Words that show up in most chunks are left out
  of the keyword search, so they can't push unrelated chunks up the list.
- **Understands follow-ups.** "What about the deadline?" gets rewritten into a
  full question using the chat history before searching.
- **Lets you manage documents from the UI.** The *Manage documents* page has
  a drag-and-drop upload, live progress for each file, and a table of what's
  indexed with Re-index and Delete buttons. No terminal needed.
- **Keeps a record.** Documents, chunks (page, headings, type, image) and every
  question asked (answer, sources, model, latency) are stored in DuckDB.

### How it fits together

![Architecture: Chainlit UI, LangGraph orchestrator, Docling, Chroma, DuckDB and the selectable LLM](assets/diagrams/architecture.png)

You talk to Chainlit. When you upload a file, it goes through Docling; the
original, the parsed JSON and the page/figure images are kept under `data/`,
the chunk vectors go into Chroma, and the chunk details go into DuckDB. When
you ask something, the question is embedded, the closest chunks are pulled
back, and the LLM writes an answer from them. The answer streams back to the
chat along with its sources.

The question-answering part is a small LangGraph graph (`src/rag/graph.py`):

![LangGraph workflow: contextualize, retrieve, then generate or no_answer](assets/diagrams/langgraph-flow.png)

| Step | What happens |
|------|--------------|
| `contextualize` | Turns a follow-up into a standalone question. Skipped on the first message. |
| `retrieve` | Runs two searches: a vector search in Chroma and a BM25 keyword search over the same chunks. The two rankings are merged with Reciprocal Rank Fusion, and the top chunks get their details from DuckDB. You can limit it to one document. |
| `generate` | Answers using only those chunks, cites them as `[n]`, and replies in the language you asked in. |
| `no_answer` | Used when nothing relevant was found. |

## 2. Tech stack

| Part | Tool | Why / notes |
|------|------|-------------|
| Parsing | [Docling](https://github.com/docling-project/docling) | Layout analysis, tables, OCR (RapidOCR), figure extraction and descriptions |
| UI | [Chainlit](https://chainlit.io) | Streaming chat, file upload, settings panel, clickable sources |
| Vector DB | [Chroma](https://www.trychroma.com) | Local and persistent, cosine similarity |
| Metadata | [DuckDB](https://duckdb.org) | Tables for documents, chunks and the query log |
| Orchestration | [LangChain](https://python.langchain.com) + [LangGraph](https://langchain-ai.github.io/langgraph/) | Prompts and model wrappers, plus the graph above |
| LLM | [Ollama](https://ollama.com), [Gemini](https://ai.google.dev), [DeepSeek](https://platform.deepseek.com) | Pick one in the UI |
| Embeddings | `intfloat/multilingual-e5-small` | Runs locally and handles Indonesian well. Ollama or Gemini embeddings also work. |
| Tooling | Python 3.11, [uv](https://docs.astral.sh/uv/), pytest | |

Where things live:

```
app.py                  Chainlit app (the chat) and API mounting
public/                 sidebar and the Manage documents page (plain JS/CSS)
src/rag/
  config.py             settings, read from .env
  parsing.py            Docling conversion and chunking (text, tables, figures)
  ingest.py             file -> Docling -> Chroma + DuckDB; re-index and delete
  vector_store.py       Chroma
  metadata_store.py     DuckDB
  providers.py          LLM and embedding setup (Ollama / Gemini / DeepSeek)
  graph.py              the LangGraph flow
  keyword_search.py     BM25 keyword search and Reciprocal Rank Fusion
  service.py            ask/stream API used by the UI and the CLI
  manage_api.py         REST API for the Manage page (upload, jobs, re-index, delete)
scripts/                ingest.py and ask.py for the command line
tests/                  unit tests (no network or models needed)
assets/diagrams/        the diagrams above (HTML source + PNG)
docs/                   put your own documents here (git-ignored)
```

## 3. Setup and testing

### What you need

- Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- At least one LLM:
  - **Ollama** (local, free): install it from [ollama.com](https://ollama.com),
    then run `ollama pull gemma4:e2b`. That's the default model; any other chat
    model works too, just set `OLLAMA_MODEL`.
  - **Gemini**: get an API key from [Google AI Studio](https://aistudio.google.com/apikey).
  - **DeepSeek**: get an API key from [platform.deepseek.com](https://platform.deepseek.com).

The first time you ingest something, it downloads Docling's models, the OCR
weights and the embedding model (about 1 GB). After that it works offline,
except for Gemini and DeepSeek calls, of course.

### Install

```bash
git clone https://github.com/msyafach/dana_rag_assessment.git
cd dana_rag_assessment
uv sync
cp .env.example .env        # on Windows PowerShell: Copy-Item .env.example .env
```

Open `.env` and set `OLLAMA_MODEL` to a model you've pulled, and/or paste in
`GOOGLE_API_KEY` or `DEEPSEEK_API_KEY`. Gemini and DeepSeek only show up in the
UI once their key is set. Everything else in `.env.example` has a sensible
default.

### Run the tests

```bash
uv run pytest -v
```

These check the DuckDB store, the graph's routing (with a fake LLM), the model
setup, re-indexing and deleting, and the Manage page's API and job queue. They
don't need Ollama or internet.

### Add a document

The repo doesn't include any documents, so bring your own. The easiest way is
the UI (next section). If you'd rather use the terminal, drop the file into a
`docs/` folder and point the script at it. I'll use `dokumen-contoh.pdf` as the
example name:

```bash
mkdir docs
# copy your PDF into docs/ and name it dokumen-contoh.pdf, then:
uv run python scripts/ingest.py docs/dokumen-contoh.pdf
```

You can also pass the whole folder (`scripts/ingest.py docs/`) to ingest
everything in it.

A heads-up on speed: scanned PDFs spend most of their time in OCR. A 14-page
scan took me about 3 to 8 minutes on a laptop CPU. Running the script again on
the same file is instant because it's skipped. Use `--force` to rebuild the
index from the saved parse (seconds), or `--reparse` to run Docling again
(needed if you change the OCR or figure settings).

Everything ends up under `data/`: the original file, Docling's output
(`.json` and `.md`), page and figure images, the Chroma index and the DuckDB
file.

### Use the chat UI

```bash
uv run chainlit run app.py -w
```

Then open http://localhost:8000. The sidebar on the left has two menus,
**Chat** and **Manage documents**. Switching between them doesn't clear your
chat.

**Manage documents**: a normal page (not a chat) for adding and removing files.

- Drop files on the upload box, or click it to browse. PDF, DOCX, PPTX, HTML,
  Markdown and images are accepted, up to 100 MB each.
- Each file becomes a job in the *Jobs* list with its status (Queued, Working,
  Done, Failed) and a log you can expand. Files are processed one at a time,
  and you can switch to Chat while they run.
- The table lists what's indexed. **Re-index** is quick because it reuses the
  saved parse. **Delete** asks you to confirm, then removes the document from
  the index and deletes its files from `data/`.
- *Ingestion options* (under the upload box) let you re-index files that are
  already in, run Docling again, describe figures with the vision model, or
  force full-page OCR.

The page talks to a small REST API under `/rag-api` (see
`src/rag/manage_api.py`), so you can script uploads too:

```bash
curl -F "files=@docs/dokumen-contoh.pdf" http://localhost:8000/rag-api/documents
curl http://localhost:8000/rag-api/jobs
```

**Chat**: this is where you ask questions.

- Ask something, e.g. *"Siapa yang wajib menyediakan sarana pengaduan?"*
- Click a citation like `[1]` to see the passage and its page.
- Try a follow-up like *"Bagaimana mekanismenya?"* to see the history-aware
  rewriting.
- The gear icon lets you switch LLM provider or model, limit the search to
  one document, or turn off streaming (then the answer shows up in one go
  when it's finished instead of word by word).
- You can also attach a file to any message and it'll be indexed on the spot.

### Ask from the terminal

```bash
uv run python scripts/ask.py "Apa yang dimaksud dengan pengaduan?"
uv run python scripts/ask.py "Bagaimana pengelola wajib memberikan pelayanan?" --show-context
uv run python scripts/ask.py "Apa yang dimaksud dengan pengaduan?" --provider gemini
```

### Questions to try

I tested with Perpres No. 76/2013 (Presidential Regulation on public service
complaint management, a 14-page scan). If you use the same file, these are the
answers to expect:

| Question | What a good answer says |
|----------|-------------------------|
| Apa yang dimaksud dengan pengaduan? | The definition in Article 1: a complaint about service that doesn't meet the service standard |
| Apa saja kewajiban penyelenggara dalam pengelolaan pengaduan? | Article 2(2), points a-f: announce who handles complaints, explain the procedure, receive and resolve complaints, ... |
| Bagaimana pengelola wajib memberikan pelayanan? | Article 13: with empathy, quickly, free of charge, keeping the reporter's identity confidential, ... |
| Kapan Peraturan Presiden ini ditetapkan dan oleh siapa? | In Jakarta on 6 December 2013, by President Susilo Bambang Yudhoyono |
| Apa saja asas pengelolaan pengaduan? | The regulation doesn't list any, so the assistant should say that rather than invent some |

### Peeking at the data

To see what's in DuckDB:

```bash
uv run python -c "import duckdb; print(duckdb.connect('data/metadata.duckdb', read_only=True).sql('select filename, num_pages, num_chunks from documents'))"
```

DuckDB only lets one process write at a time, so stop the Chainlit app before
running the CLI ingest script (or just ingest through the UI).

### Good to know

- **Changing the embedding model?** Vectors from different models don't mix
  (e5-small makes 384-dim vectors, `gemini-embedding-001` 3072). Set a new
  `CHROMA_COLLECTION` in `.env` (e.g. `documents_gemini`) next to the new
  `EMBEDDING_PROVIDER`, restart, and click **Re-index** on each document. The
  old collection stays, so switching back is just changing the two lines again.
- **No vision model?** Set `DOCLING_PICTURE_DESCRIPTION=false`. Figures are then
  indexed by their caption and inner text only. When it's on, only figures
  bigger than 5% of the page are described, so logos and stamps are skipped.
- **GPU**: Docling and the embedding model use CUDA if you have a CUDA build of
  PyTorch. CPU works fine, it's just slower.
