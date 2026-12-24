# DocumentAssistant

A beginner-friendly, fully local Retrieval-Augmented Generation (RAG) backend built with FastAPI, SQLite, Sentence Transformers, ChromaDB, and Ollama. Upload `.txt`, `.md`, or text-based `.pdf` documents, search semantically across chunks, and ask grounded questions with traceable source citations—without any paid API keys.

## Features Implemented

- **Health Check (`GET /health`)**: Service readiness endpoint.
- **Immediate Async Document Ingestion (`POST /documents`, `POST /documents/upload`)**: Fast-validates request fields, filename, bounded size (`<= 5 MiB + 1`), non-empty body, and supported extensions (`.txt`, `.md`, `.pdf`), persists a `pending` record (staging uploaded bytes in SQLite `raw_bytes`), enqueues only `doc_id` to Redis Streams, and returns `HTTP 202` immediately without fabricating `character_count` before extraction.
- **Authoritative SQLite Storage (`db.py`)**: Stores documents, staged `raw_bytes` (cleared after canonical text commits), processing lifecycle metadata (`status`, `attempts`, `summary`, `summary_is_partial`, `processing_error`), canonical chunk text/offsets, `pending_delete`, and `chroma_indexed` flags in `data/documents.db` using native `sqlite3`, WAL mode, parameterized SQL (`?` placeholders), and `PRAGMA foreign_keys = ON` (`ON DELETE CASCADE`). **No embeddings are stored in SQLite.**
- **Standalone Redis Worker & Lifecycle (`worker.py`, `queue_store.py`, `summary.py`)**: One singleton worker process consumes `doc_id` jobs via Redis Streams, extracts text, chunks, embeds, indexes into ChromaDB, generates a local Ollama summary (`qwen2.5:1.5b`, single call, no fake fallbacks), commits terminal status (`done`/`failed`), and only then ACKs. Uses durable `attempts` (default max `3`) with bounded retries for transient errors and immediate `failed` for permanent errors (e.g., invalid UTF-8, blank/encrypted/corrupt PDF, empty text). Documents indexed before a summary failure remain searchable. Explicit retries run via `POST /documents/{doc_id}/process`.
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
├── main.py          # FastAPI app, lifespan init/pending-delete cleanup, endpoints, HTTP error mapping
├── extract.py       # .txt / .md UTF-8 decoding and pypdf multi-page PDF text extraction
├── chunking.py      # Deterministic sliding-window character chunker (size=1000, overlap=200)
├── embeddings.py    # Lazy-loaded CPU SentenceTransformer (all-MiniLM-L6-v2, 384-D)
├── db.py            # Canonical SQLite store (documents, chunks, pending_delete, chroma_indexed; no vectors)
├── vector_store.py  # Persistent ChromaDB vector store ('chunks', cosine, doc_id:chunk_index IDs)
├── search.py        # ChromaDB semantic retrieval + optional doc_id filter + cosine math helper
├── llm.py           # Common /v1/chat/completions client (local Ollama default + disabled OpenAI)
├── summary.py       # Bounded chat summarization (temperature=0.2, single call)
├── rag.py           # Numbered grounding prompt, overlap dedup, citation validation, answer()
├── queue_store.py   # Redis Streams queue with atomic Lua enqueue/ACK and consumer recovery
├── worker.py        # Singleton background worker (extract, chunk, embed, index, summarize, retries)
└── tests/           # Pytest unit and integration suites
```

## Technology Stack

- **Language**: Python 3.11+
- **API & Validation**: FastAPI, Uvicorn, Pydantic, `python-multipart`
- **Extraction**: `pypdf`
- **Storage, Queue & Vector DB**: Built-in `sqlite3` (WAL), Redis Streams (`redis` / Docker Compose `redis:7-alpine`), `chromadb` (HTTP server mode for multi-process runtime)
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
| `WORKER_MAX_ATTEMPTS` | `3` | Bounded retry limit per processing request |
| `WORKER_RETRY_DELAY_SECONDS` | `1.0` | Base linear retry delay (capped at `10s`) |
| `WORKER_POLL_BLOCK_MS` | `1000` | Redis `XREADGROUP` poll wait in milliseconds |
| `WORKER_RECONCILE_INTERVAL_SECONDS` | `10.0` | Interval for sweeping unqueued SQLite `pending` rows |

### Running Redis, Chroma HTTP, Ollama, API, and Background Worker

Multi-process runtime (API + worker) requires local Redis, one Chroma HTTP server owning `data/chroma`, and cloud-disabled Ollama. Set the **same** database path, Chroma endpoint, and Redis namespace in **both** the API and worker PowerShell terminals (new terminals do not inherit `$env:...` variables from other windows):

```powershell
# 1. Start local Redis (AOF persistence, localhost-only port, 128 MB cap)
docker compose up -d redis

# 2. Terminal 1 — Start single Chroma HTTP server owning data/chroma (uses installed chromadb CLI)
.\.venv\Scripts\chroma.exe run --host 127.0.0.1 --port 8001 --path data/chroma

# 3. Terminal 2 — Start local cloud-disabled Ollama (free local inference only)
$env:OLLAMA_NO_CLOUD = "1"
ollama serve

# 4. Terminal 3 — Start the API (hosted inference stays disabled by default)
$env:DOCUMENT_ASSISTANT_DB_PATH = "$PWD\data\documents.db"
$env:CHROMA_SERVER_URL = "http://127.0.0.1:8001"
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
$env:REDIS_STREAM_NAME = "document_jobs"
$env:REDIS_CONSUMER_GROUP = "document_workers"
$env:LLM_PROVIDER = "ollama"
$env:LLM_MODEL = "qwen2.5:1.5b"
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_ALLOW_HOSTED = "false"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1

# 5. Terminal 4 — Start the single background worker (same DB, Chroma, and Redis namespace)
$env:DOCUMENT_ASSISTANT_DB_PATH = "$PWD\data\documents.db"
$env:CHROMA_SERVER_URL = "http://127.0.0.1:8001"
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
$env:REDIS_STREAM_NAME = "document_jobs"
$env:REDIS_CONSUMER_GROUP = "document_workers"
$env:REDIS_CONSUMER_NAME = "worker-1"
$env:LLM_PROVIDER = "ollama"
$env:LLM_MODEL = "qwen2.5:1.5b"
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_ALLOW_HOSTED = "false"
# Optional once all-MiniLM-L6-v2 is cached locally:
# $env:HF_HUB_OFFLINE = "1"
# $env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe worker.py
```

Clean shutdown (preserves user databases in `data/` and the Redis named Docker volume):

```powershell
# Press Ctrl+C in the worker, API, Ollama, and Chroma terminals, then stop Redis:
docker compose stop redis
```

Pass `--allow-embedded` to `worker.py` only for isolated single-process development when `CHROMA_SERVER_URL` is unset.

- **Queue atomicity & recovery (`queue_store.py`)**: Uses small Redis Lua scripts so enqueue atomically checks the dedup key, appends `doc_id` to the stream (no trimming), and stores the exact stream `message_id` with **no TTL**; ACK atomically runs `XACK`, removes only that acknowledged entry via `XDEL` (preventing unbounded stream growth in this single-group design without ever discarding unacknowledged jobs), and deletes the dedup marker **only** when its stored value matches that `message_id`. Duplicate delivery is handled safely at the worker/SQLite layer rather than claiming exactly-once execution. If SQLite commits `pending` while Redis is unreachable, `worker.py` periodically sweeps active `pending` rows and re-enqueues them safely.
- **Worker singleton & retries (`worker.py`)**: Acquires a crash-releasing OS file lock (`<db_path>.worker.lock`) so two workers cannot run concurrently with the same consumer identity. Only this locked worker reclaims interrupted `processing` rows on startup; API restarts never mark a live worker's document `failed`. Transient failures increment durable `attempts`, return `status` to `pending`, leave the Redis entry unacked, and retry with bounded backoff up to `WORKER_MAX_ATTEMPTS`. Permanent failures (e.g., invalid UTF-8, blank/encrypted/unreadable PDF, empty text) or exhausted attempts commit `status='failed'` and a safe `processing_error` before ACKing.
- **Shared storage**: SQLite runs in WAL mode with a `15s` busy timeout. `db.storage_lock` uses a re-entrant thread lock backed by a crash-releasing OS file lock (`<db_path>.lock`) on one local host (not distributed filesystems) and is never held during extraction, embedding, LLM inference, retry waits, or blocking Redis reads.

7. **Single-Process API Dev Server** (without background worker, accepted docs remain `pending` until `worker.py` runs):

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- API base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

## Complete API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/documents` | Saves JSON doc as `pending`, enqueues `doc_id`, returns immediately (`202`) |
| `POST` | `/documents/upload` | Fast-validates `.txt`/`.md`/`.pdf` (`<= 5 MiB`), stages bytes, enqueues `doc_id`, returns immediately (`202`, no `character_count` before extraction) |
| `GET` | `/documents` | Lists metadata, `status`, `attempts`, `summary`, `summary_is_partial`, and `processing_error` newest-first (no full text or `raw_bytes`) (`200`) |
| `GET` | `/documents/{doc_id}` | Returns `doc_id`, `title`, full `text`, `created_at`, `status`, `attempts`, `summary`, `summary_is_partial`, and `processing_error` (`200` or `404`) |
| `GET` | `/documents/{doc_id}/summary` | Returns stored `status`, `attempts`, `summary`, `summary_is_partial`, and `processing_error` without invoking the LLM (`200` or `404`) |
| `POST` | `/documents/{doc_id}/process` | Resets `attempts` (only from `failed`) and enqueues retry (`202`), returns existing `done` doc without inference (`200`), or returns `404`/`409` |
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
  - **Ingestion**: `POST /documents` and `POST /documents/upload` persist canonical SQLite state (`status="pending"`, staged `raw_bytes` for uploads) and return `HTTP 202` immediately. If Redis is temporarily unreachable after SQLite commit, the durable `pending` record is swept and re-enqueued by `worker.py`. Worker indexing stores vectors in ChromaDB under `doc_id:chunk_index` and marks `chroma_indexed = 1`; transient embedding/Chroma outages retry up to `WORKER_MAX_ATTEMPTS` before marking `status="failed"`. If `data/chroma` is deleted or out of sync, startup/search reconciliation removes stale IDs and re-embeds only missing eligible chunks locally via `all-MiniLM-L6-v2` (no paid API required).
  - **Deletion**: `DELETE /documents/{doc_id}` records `pending_delete = 1` in SQLite first (immediately hiding the document from reads, search, and RAG), calls `collection.delete(where={"doc_id": doc_id})`, verifies zero ChromaDB entries remain, and then removes the SQLite chunks and document row (`HTTP 204`). Failures return `HTTP 503` and retain `pending_delete = 1` so retries and restarts finish cleanup without resurrecting deleted data.
  - **Processing lifecycle & async extraction**: `POST /documents` and `POST /documents/upload` persist `pending` immediately (`HTTP 202`, `attempts: 0`, no `character_count` before extraction); uploaded file bytes are staged in SQLite `raw_bytes` and cleared only after canonical `text` commits. Invalid/encrypted/blank PDFs or bad UTF-8 `.txt`/`.md` files are discovered asynchronously by `worker.py` and transition to `status: "failed"` with a safe `processing_error` rather than failing the upload request or disappearing silently. `pending_delete` is tracked separately from `status`.
  - **Ordinary search & API startup**: Neither API startup (`db.init_db(sync_vectors=False)`) nor `POST /search` processes or embeds unindexed `pending` uploads, and API restarts never mark a live worker's `processing` row as `failed`. Documents already indexed (`chroma_indexed = 1`) whose summary generation fails remain searchable.
  - **Retry semantics (`POST /documents/{doc_id}/process`)**: Returns `200` immediately without inference if already `done`; returns `404` if missing or `409` if `pending_delete` or actively `processing`; resets `attempts = 0` only when retrying from `failed`, enqueues `doc_id`, and returns `202` promptly.
  - **Long-document summary limit**: Inputs over `MAX_SUMMARY_INPUT_CHARS` (`6000`) are summarized from three representative slices (start, middle, end) in a single LLM call; `summary_is_partial` is set to `true` and the summary explicitly notes it is based on selected excerpts rather than full-document coverage. Summaries are stored in SQLite only (never embedded in ChromaDB).
- **Single-worker & namespace limitation**: Supports **one deployment per configured SQLite database, Chroma collection, and Redis queue namespace**, with one API process and one background worker (`worker.py`) on a single local host coordinated by crash-releasing OS file locks (`<db_path>.lock` and `<db_path>.worker.lock`) and Chroma HTTP mode (`CHROMA_SERVER_URL`). Not designed for multiple concurrent workers or distributed deployments.
- **Legacy schemas & ChromaDB IDs**: Startup inspects SQLite table columns (including `raw_bytes` and `attempts`) and ChromaDB chunk IDs and fails loudly (`SchemaCompatibilityError` / `VectorStoreError`) without modifying existing data if an older schema or non-canonical/malformed chunk IDs (e.g., `doc_id_0`) are found. Safe transition options: first back up `data/documents.db` and `data/chroma`, then either start with a fresh `data/` directory and re-upload your source files, or apply an explicit user-approved migration/rebuild script.
- **No universal relevance threshold**: `POST /search` and `POST /ask` rank candidates by cosine similarity without an arbitrary global cutoff, because cosine scores vary by model, phrasing, and topic. For retrieved passages that lack the requested fact, `POST /ask` relies on prompt grounding and abstention rather than deterministic factual verification; citation validation verifies structural `[n]` reference validity, not clause-level entailment.
- **PDF & model limitations**: Only text-based PDFs are supported (no OCR for scanned/encrypted PDFs). `all-MiniLM-L6-v2` truncates inputs exceeding `256` wordpiece tokens. Cosine similarity ranks candidates but is not a calibrated probability of factual correctness.
- **Possible RAG failure modes**:
  - **Relevant information not retrieved**: Semantic search misses the best passage due to phrasing mismatch or vocabulary gaps.
  - **Information split across chunks**: An answer spanning chunk boundaries may lack complete context in a single chunk.
  - **Incorrect or outdated document content**: Grounded RAG faithfully reflects errors present in uploaded source files.
  - **LLM ignoring supplied context**: Small local models can occasionally rely on pretraining memory instead of `<SOURCES>`.
  - **Unsupported or incorrect citations**: Models may omit `[n]` tags or cite out-of-range numbers (`rag.py` mitigates this with validation + one retry + `HTTP 502` on persistent failure).
  - **Model context limitations**: Very large multi-document questions can exceed the `MAX_CONTEXT_CHARS` (`6000`) prompt budget or model context window.
