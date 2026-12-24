# DocumentAssistant

A beginner-friendly, fully local Retrieval-Augmented Generation (RAG) backend built with FastAPI, SQLite, Sentence Transformers, ChromaDB, and Ollama. Upload `.txt`, `.md`, or text-based `.pdf` documents, search semantically across chunks, and ask grounded questions with traceable source citations—without any paid API keys.

## Features Implemented

- **Health Check (`GET /health`)**: Service readiness endpoint.
- **Document Ingestion (`POST /documents`, `POST /documents/upload`)**: Creates documents from JSON or validates `.txt`, `.md` (UTF-8), and text-based `.pdf` uploads up to `5 MB` via bounded async reads (`5 MB + 1`), extracts text, chunks, embeds, saves to SQLite, and indexes into ChromaDB.
- **Authoritative SQLite Storage (`db.py`)**: Stores documents, processing lifecycle metadata (`status`, `summary`, `summary_is_partial`, `processing_error`), canonical chunk text/offsets, `pending_delete`, and `chroma_indexed` flags in `data/documents.db` using native `sqlite3`, parameterized SQL (`?` placeholders), and `PRAGMA foreign_keys = ON` (`ON DELETE CASCADE`). **No embeddings are stored in SQLite.**
- **Processing Lifecycle & Local AI Summaries (`summary.py`, `POST /documents/{doc_id}/process`)**: Tracks real synchronous lifecycle states (`pending`, `processing`, `done`, `failed`) kept separate from `pending_delete`. After indexing, generates a concise factual summary using local Ollama (`qwen2.5:1.5b`, single call, no fake fallbacks). Summary failure leaves the document accepted and searchable (`HTTP 201`, `status: "failed"`, `summary: null`). Explicit retries run via `POST /documents/{doc_id}/process`.
- **Sliding-Window Chunking (`chunking.py`)**: Splits document text into overlapping chunks (default `1000` characters, `200` overlap, step `800`), preserving exact `start_char` and `end_char` offsets and stopping immediately when a chunk reaches the end of the document (no redundant trailing chunk).
- **Local CPU Embeddings (`embeddings.py`)**: Lazily caches `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized vectors) on CPU with batch size `32`.
- **Persistent ChromaDB Vector Index (`vector_store.py`)**: Sole vector store and semantic retrieval engine; stores deterministic IDs (`{doc_id}:{chunk_index}`), chunk text, 384-D vectors, and metadata (`doc_id`, `chunk_index`, `title`, `start_char`, `end_char`) in one persistent `chunks` collection (`data/chroma`, cosine distance).
- **Document Deletion (`DELETE /documents/{doc_id}`)**: Uses a durable `pending_delete` flag in SQLite, deletes matching ChromaDB chunks (`collection.delete(where={"doc_id": doc_id})`), verifies none remain, and then removes the SQLite chunks and document record atomically (`204 No Content`, `404`, or `503` on incomplete deletion).
- **Semantic Search (`search.py` / `POST /search`)**: Queries ChromaDB for top-`k` relevant chunks globally or restricted to one `doc_id` via metadata filtering, returns `chunk_id` (`doc_id:chunk_index`), and validates returned chunks against canonical SQLite rows to exclude deleted, stale, or mismatched entries.
- **RAG Question Answering (`rag.py`, `llm.py` / `POST /ask`)**: Retrieves top-`5` chunks, deduplicates redundant overlapping passages, constructs a numbered prompt with grounding and prompt-injection rules, calls local Ollama (`qwen2.5:1.5b`, `temperature=0.0`), validates structural inline `[n]` citation references (with one bounded retry), and returns source metadata derived from the retrieved chunks.
- **Cross-Store Recovery (`db.py`)**: Initializes tables cleanly on startup, finishes any durable pending deletions, removes stale ChromaDB entries, and rebuilds missing ChromaDB vectors locally by re-embedding canonical SQLite chunk text (`all-MiniLM-L6-v2`).

## System Architecture

```text
DocumentAssistant/
├── main.py          # FastAPI app, lifespan sync/recovery, endpoints, HTTP error mapping
├── extract.py       # .txt / .md UTF-8 decoding and pypdf multi-page PDF text extraction
├── chunking.py      # Deterministic sliding-window character chunker (size=1000, overlap=200)
├── embeddings.py    # Lazy-loaded CPU SentenceTransformer (all-MiniLM-L6-v2, 384-D)
├── db.py            # Canonical SQLite store (documents, chunks, pending_delete, chroma_indexed; no vectors)
├── vector_store.py  # Persistent ChromaDB vector store ('chunks', cosine, doc_id:chunk_index IDs)
├── search.py        # ChromaDB semantic retrieval + optional doc_id filter + cosine math helper
├── llm.py           # Common /v1/chat/completions client (local Ollama default + disabled OpenAI)
├── summary.py       # Bounded chat summarization (temperature=0.2, single call)
├── rag.py           # Numbered grounding prompt, overlap dedup, citation validation, answer()
└── tests/           # Pytest unit and integration suites
```

## Technology Stack

- **Language**: Python 3.11+
- **API & Validation**: FastAPI, Uvicorn, Pydantic, `python-multipart`
- **Extraction**: `pypdf`
- **Storage & Vector DB**: Built-in `sqlite3`, `chromadb`
- **Embeddings & Math**: `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch (CPU), NumPy
- **Local LLM Runtime**: Ollama (`qwen2.5:1.5b` default)
- **Testing**: Pytest, `httpx` (`TestClient`)

## Installation & Execution (Windows PowerShell)

1. Clone the repository and enter the folder:

```powershell
git clone https://github.com/SivaChandraGanesh/DocumentAssistant.git
cd DocumentAssistant
```

2. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, invoke `.\.venv\Scripts\python.exe` directly.

3. Install Python dependencies (install CPU PyTorch first to avoid unused CUDA binaries):

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

4. **Embedding Model Setup**: `sentence-transformers/all-MiniLM-L6-v2` (384-D, ~90 MB) downloads automatically on first use into `%USERPROFILE%\.cache\huggingface\hub` (outside the Git repository).

5. **Ollama LLM Setup (Zero-Cost Local-Only Guarantee)**:

This project strictly uses free local CPU inference via Ollama—**no paid APIs (OpenAI, Anthropic, Gemini), no API keys, no billing accounts, and no external provider fallback**.

```powershell
winget install --id Ollama.Ollama -e
[Environment]::SetEnvironmentVariable("OLLAMA_NO_CLOUD", "1", "User")
ollama pull qwen2.5:1.5b
ollama serve
```

You can also disable Ollama cloud features permanently in `%USERPROFILE%\.ollama\server.json`:

```json
{"disable_ollama_cloud": true}
```

Restart Ollama after applying `OLLAMA_NO_CLOUD=1` or updating `server.json` so its server log reports `Ollama cloud disabled: true`.

In addition, `llm.py` uses one OpenAI-compatible `/v1/chat/completions` chat interface (`generate_chat(messages, temperature=0.0)`) and enforces strict safeguards:
- Defaults to free local Ollama (`LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://127.0.0.1:11434/v1`, `LLM_MODEL=qwen2.5:1.5b`); only loopback hosts (`127.0.0.1`, `localhost`, `::1`) are allowed, cloud tags (`*:cloud`, `*-cloud`) are rejected, and API keys are never sent to Ollama.
- Hosted OpenAI support (`LLM_PROVIDER=openai`) is **disabled by default** (`LLM_ALLOW_HOSTED=false`). Enabling it requires both `LLM_ALLOW_HOSTED=true` and `LLM_API_KEY`, and restricts requests strictly to `https://api.openai.com/v1`. No automatic fallback exists between providers.
- HTTP proxies (`ProxyHandler({})`) and HTTP redirects (`_NoRedirectHandler`) are disabled for all requests, with zero hidden retries.
- Prompt, completion, and total token counts are returned in `ChatResult` and logged via `logger.info` when provided by the server (never logging prompts, document text, or credentials).

6. **Environment Variable Configuration**: Copy `.env.example` to `.env` (or export variables in your shell). Never commit `.env` or real credentials. (The older `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `OLLAMA_TIMEOUT_SECONDS` variables were replaced by the unified `LLM_*` variables below.)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Chat provider (`ollama` or `openai`) |
| `LLM_MODEL` | `qwen2.5:1.5b` (Ollama) / `gpt-4o-mini` (OpenAI) | Model identifier (cloud tags blocked on Ollama) |
| `LLM_BASE_URL` | `http://127.0.0.1:11434/v1` (Ollama) / `https://api.openai.com/v1` (OpenAI) | OpenAI-compatible base URL |
| `LLM_TIMEOUT_SECONDS` | `120` | Bounded HTTP request timeout |
| `LLM_ALLOW_HOSTED` | `false` | Must be `true` to allow `LLM_PROVIDER=openai` |
| `LLM_API_KEY` | *(unset)* | Required only for `openai`; never sent to Ollama |
| `OLLAMA_NO_CLOUD` | `1` (set on Ollama service) | Disables Ollama cloud features (remote inference & web search) |
| `DOCUMENT_ASSISTANT_DB_PATH` | `data/documents.db` | Optional SQLite database file override |
| `DOCUMENT_ASSISTANT_CHROMA_DIR` | `data/chroma` | Optional embedded ChromaDB directory override |
| `CHROMA_SERVER_URL` | *(unset)* | Optional local Chroma HTTP server URL (e.g., `http://127.0.0.1:8001`) |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Local Redis Streams URL |
| `REDIS_STREAM_NAME` | `document_jobs` | Redis Stream key for document jobs |
| `REDIS_CONSUMER_GROUP` | `document_workers` | Redis consumer group name |
| `REDIS_CONSUMER_NAME` | `worker-1` | Stable single-worker consumer identity |

### Local Redis & Chroma HTTP Services (Foundations for Background Worker)

```powershell
# Start local Redis (AOF persistence, localhost-only port, 128 MB cap)
docker compose up -d redis

# Start single Chroma HTTP server owning data/chroma (uses installed chromadb CLI)
.\.venv\Scripts\chroma.exe run --host 127.0.0.1 --port 8001 --path data/chroma

# Stop local Redis (preserves named volume)
docker compose stop redis
```

- **Queue recovery (`queue_store.py`)**: Uses Redis Streams consumer groups with a stable consumer name (`worker-1`) so unacknowledged jobs remain pending and are recovered via `recover_pending_jobs()` (`XREADGROUP ... 0`) without trimming or auto-acknowledging. A per-document dedup key prevents uncontrolled duplicate enqueueing and clears on `ack_job()`. If SQLite commits `status='pending'` and Redis enqueue fails, the future worker sweeps SQLite for active `pending` rows and re-enqueues them safely.
- **Shared storage**: SQLite runs in WAL mode with a `15s` busy timeout. `db.storage_lock` uses a re-entrant thread lock backed by a crash-releasing OS file lock (`<db_path>.lock`) on a single local host; it is not for distributed filesystems. When running separate API and worker processes, set `CHROMA_SERVER_URL=http://127.0.0.1:8001` instead of sharing embedded `data/chroma`.

7. **Run the Server**:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- API base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

## Complete API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/documents` | Creates, chunks, embeds, stores (`pending`), indexes, and summarizes synchronously (`201`) |
| `POST` | `/documents/upload` | Uploads `.txt`/`.md`/`.pdf` (`<= 5 MB`), extracts, chunks, embeds, indexes, and summarizes synchronously (`201`) |
| `GET` | `/documents` | Lists metadata, `status`, `summary`, `summary_is_partial`, and `processing_error` newest-first (no full text) (`200`) |
| `GET` | `/documents/{doc_id}` | Returns `doc_id`, `title`, full `text`, `created_at`, `status`, `summary`, `summary_is_partial`, and `processing_error` (`200` or `404`) |
| `GET` | `/documents/{doc_id}/summary` | Returns stored `status`, `summary`, `summary_is_partial`, and `processing_error` without invoking the LLM (`200` or `404`) |
| `POST` | `/documents/{doc_id}/process` | Retries incomplete indexing/summarization (`200`, `400`, `404`, `409`, `502`, `503`) |
| `GET` | `/documents/{doc_id}/chunks` | Returns ordered chunks (`chunk_index`, `text`, `start_char`, `end_char`) (`200` or `404`) |
| `DELETE` | `/documents/{doc_id}` | Deletes a document from ChromaDB and SQLite with pending-delete recovery (`204`, `404`, or `503`) |
| `POST` | `/search` | Semantic ChromaDB search across all docs or filtered by optional `doc_id` (`200`, `422`, `503`) |
| `POST` | `/ask` | Grounded RAG question answering with verifiable source citations (`200`, `422`, `502`, `503`) |

### Example Upload Request

```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/upload" -F "file=@machine_learning.txt"
```

### Example Semantic Search Request

```json
{
  "question": "How do computers learn patterns from training data?",
  "k": 3,
  "doc_id": "optional-document-id"
}
```

### Example Question-Answering Request & Citation Response (`POST /ask`)

Request:

```json
{
  "question": "What is supervised learning?",
  "doc_id": "optional-document-id"
}
```

Illustrative response (`200 OK`):

```json
{
  "answer": "Supervised learning uses labeled examples and iteratively adjusts weights to minimize prediction errors. [1]",
  "sources": [
    {
      "number": 1,
      "doc_id": "actual-document-id",
      "title": "machine_learning.txt",
      "chunk_index": 0,
      "snippet": "Machine learning is a core branch of artificial intelligence where computers learn statistical patte"
    }
  ]
}
```

When no supporting chunks exist or the retrieved context does not answer the question, `/ask` returns an explicit not-found message with `"sources": []`.

## Automated Testing

Run the complete Pytest suite (uses isolated SQLite & ChromaDB directories and controlled mocks for embeddings and LLM calls):

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Consistency, Limitations, and RAG Failure Modes

- **SQLite / ChromaDB consistency & deletion recovery**: SQLite and ChromaDB do not share one atomic transaction.
  - **Ingestion**: SQLite stores canonical document and chunk text (no embeddings) with `chroma_indexed = 0`; ChromaDB stores embeddings with ID `doc_id:chunk_index` and marks `chroma_indexed = 1`. Outages return `HTTP 503` without losing SQLite text. If `data/chroma` is deleted or out of sync, startup/search reconciliation removes stale IDs and re-embeds only missing active chunks locally via `all-MiniLM-L6-v2` (no paid API required).
  - **Deletion**: `DELETE /documents/{doc_id}` records `pending_delete = 1` in SQLite first (immediately hiding the document from reads, search, and RAG), calls `collection.delete(where={"doc_id": doc_id})`, verifies zero ChromaDB entries remain, and then removes the SQLite chunks and document row (`HTTP 204`). Failures return `HTTP 503` and retain `pending_delete = 1` so retries and restarts finish cleanup without resurrecting deleted data.
  - **Processing lifecycle & synchronous summaries**: Processing runs synchronously (no background queue or worker). `pending` = accepted in SQLite awaiting processing; `processing` = indexing or summarization in progress; `done` = indexing and local summary completed; `failed` = processing did not complete and can be retried via `POST /documents/{doc_id}/process`. `pending_delete` is tracked separately from `status`.
  - **Upload acceptance vs complete processing**: `POST /documents` and `POST /documents/upload` return `HTTP 201` once stored and indexed even if Ollama summarization fails (`status: "failed"`, `summary: null`, safe `processing_error`); semantic search and RAG remain usable for indexed chunks.
  - **Retry semantics (`POST /documents/{doc_id}/process`)**: Returns `200` on success (or immediately without re-inference if already `done`), `400` for empty text, `404` if missing or deleted during inference, `409` if `pending_delete` or already `processing`, `502` on invalid/empty LLM output, and `503` if Ollama/ChromaDB is unavailable. Interrupted `processing` rows are marked `failed` on startup for explicit retry.
  - **Long-document summary limit**: Inputs over `MAX_SUMMARY_INPUT_CHARS` (`6000`) are summarized from three representative slices (start, middle, end) in a single LLM call; `summary_is_partial` is set to `true` and the summary explicitly notes it is based on selected excerpts rather than full-document coverage. Summaries are stored in SQLite only (never embedded in ChromaDB).
- **Single-process concurrency limitation**: A process-level `threading.RLock` (`db.storage_lock`) coordinates SQLite/ChromaDB mutations and search checks without being held across `await` boundaries or slow LLM calls (`llm.generate`). Summary persistence checks `pending_delete = 0 AND status = 'processing'` so a summary finishing after deletion never resurrects the document. Process-level locking does **not** coordinate multiple worker processes or distributed deployments.
- **Legacy schemas & ChromaDB IDs**: Startup inspects SQLite table columns and ChromaDB chunk IDs and fails loudly (`SchemaCompatibilityError` / `VectorStoreError`) without modifying existing data if an older schema (e.g., missing `pending_delete` or lifecycle columns, or containing SQLite embedding columns) or non-canonical/malformed chunk IDs (e.g., `doc_id_0`) are found. Safe transition options: first back up `data/documents.db` and `data/chroma`, then either start with a fresh `data/` directory and re-upload your source files, or apply an explicit user-approved migration/rebuild script.
- **No universal relevance threshold**: `POST /search` and `POST /ask` rank candidates by cosine similarity without an arbitrary global cutoff, because cosine scores vary by model, phrasing, and topic. For retrieved passages that lack the requested fact, `POST /ask` relies on prompt grounding and abstention rather than deterministic factual verification; citation validation verifies structural `[n]` reference validity, not clause-level entailment.
- **PDF & model limitations**: Only text-based PDFs are supported (no OCR for scanned/encrypted PDFs). `all-MiniLM-L6-v2` truncates inputs exceeding `256` wordpiece tokens. Cosine similarity ranks candidates but is not a calibrated probability of factual correctness.
- **Possible RAG failure modes**:
  - **Relevant information not retrieved**: Semantic search misses the best passage due to phrasing mismatch or vocabulary gaps.
  - **Information split across chunks**: An answer spanning chunk boundaries may lack complete context in a single chunk.
  - **Incorrect or outdated document content**: Grounded RAG faithfully reflects errors present in uploaded source files.
  - **LLM ignoring supplied context**: Small local models can occasionally rely on pretraining memory instead of `<SOURCES>`.
  - **Unsupported or incorrect citations**: Models may omit `[n]` tags or cite out-of-range numbers (`rag.py` mitigates this with validation + one retry + `HTTP 502` on persistent failure).
  - **Model context limitations**: Very large multi-document questions can exceed the `MAX_CONTEXT_CHARS` (`6000`) prompt budget or model context window.
