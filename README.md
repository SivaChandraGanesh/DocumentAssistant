# DocumentAssistant

A beginner-friendly FastAPI backend for ingesting documents, extracting text, chunking, persisting embeddings in SQLite, and running local semantic chunk retrieval—built incrementally across five checkpoints.

## Features Implemented

- **Health Check (`GET /health`)**: Service readiness endpoint.
- **JSON Document Ingestion (`POST /documents`)**: Accepts a title and text body, chunks and embeds it, and stores everything atomically in SQLite.
- **File Uploads & Extraction (`POST /documents/upload`)**: Validates `.txt`, `.md` (UTF-8), and text-based `.pdf` files up to `5 MB` using bounded async reads (`5 MB + 1`), extracts text cleanly, chunks, embeds, and persists atomically.
- **Persistent SQLite Storage (`db.py`)**: Stores documents and chunks in `data/documents.db` using native `sqlite3`, parameterized SQL (`?` placeholders), foreign keys (`PRAGMA foreign_keys = ON`), and atomic transactions.
- **Sliding-Window Chunking (`chunking.py`)**: Splits document text into overlapping chunks (default `1000` characters, `200` overlap, step `800`) preserving exact character offsets (`start_char`, `end_char`).
- **Local CPU Embeddings (`embeddings.py`)**: Generates normalized 384-dimensional vectors locally using `sentence-transformers/all-MiniLM-L6-v2` without any paid API keys.
- **Semantic Search (`search.py` / `POST /search`)**: Performs vectorized NumPy cosine similarity search against stored chunk embeddings and returns the top-`k` matching chunks ranked by similarity score.
- **Automatic Startup Migration & Backfill**: Safely upgrades older databases on startup and backfills missing chunks and embeddings in batches without holding write locks open during model inference.

## Architecture

```text
DocumentAssistant/
├── main.py          # FastAPI app, lifespan initialization, request/response models, HTTP endpoints
├── extract.py       # .txt / .md UTF-8 decoding and pypdf multi-page PDF text extraction
├── chunking.py      # Deterministic sliding-window character chunker (size=1000, overlap=200)
├── embeddings.py    # Lazy-loaded CPU SentenceTransformer (all-MiniLM-L6-v2, 384-D, batching)
├── db.py            # Native sqlite3 persistence, foreign keys, schema migration, and backfill
├── search.py        # NumPy cosine similarity and top-k semantic chunk retrieval
└── tests/           # Pytest unit and FastAPI TestClient integration suites
```

## Tech Stack

- **Language**: Python 3.11+
- **Web Framework & Server**: FastAPI, Uvicorn, Pydantic, `python-multipart`
- **Document Extraction**: `pypdf`
- **Database**: Python built-in `sqlite3`
- **Embeddings & Math**: `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch (CPU), NumPy
- **Testing**: Pytest, `httpx` (`TestClient`)

## Installation & Virtual Environment Setup (Windows PowerShell)

1. Clone the repository and enter the workspace:

```powershell
git clone https://github.com/SivaChandraGanesh/DocumentAssistant.git
cd DocumentAssistant
```

2. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts, you can run `.\.venv\Scripts\python.exe` directly.

3. Install runtime and development dependencies (optional CPU-only PyTorch first to avoid a multi-gigabyte CUDA download):

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Embedding Model Setup & Initial Download

- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized embeddings, runs on CPU).
- **Automatic Download & Caching**: On the first call to `embed_texts()` (when creating/uploading a document, searching, or backfilling legacy chunks), `sentence-transformers` downloads the model weights once to your local Hugging Face cache directory outside the project repository (`%USERPROFILE%\.cache\huggingface\hub`).
- **Pre-download check (optional)**:

```powershell
.\.venv\Scripts\python.exe -c "import embeddings; print(len(embeddings.embed_texts(['warmup'])[0]))"
```

## Running the Application

Start Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- API base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/documents` | Creates, chunks, embeds, and stores a JSON document (`201 Created`) |
| `POST` | `/documents/upload` | Uploads, validates (`<= 5 MB`, `.txt`/`.md`/`.pdf`), extracts, chunks, embeds, and stores a file (`201 Created`) |
| `GET` | `/documents` | Lists metadata (`doc_id`, `title`, `created_at`) newest-first without full text (`200 OK`) |
| `GET` | `/documents/{doc_id}` | Returns `doc_id`, `title`, and full `text` (`200 OK` or `404 Not Found`) |
| `GET` | `/documents/{doc_id}/chunks` | Returns ordered chunks (`chunk_index`, `text`, `start_char`, `end_char`) (`200 OK` or `404 Not Found`) |
| `POST` | `/search` | Semantic cosine-similarity search returning top-`k` chunks (`200 OK` or `422 Unprocessable Content`) |

### Example Document Upload

```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/upload" -F "file=@sample.txt"
```

Example response (`201 Created`):

```json
{
  "doc_id": "02260d9a842e4e9488117a74369b55f7",
  "character_count": 1204
}
```

### Example Semantic Search Request & Response

Request (`POST /search`):

```json
{
  "question": "How do computers learn patterns from training data?",
  "k": 3
}
```

Illustrative response (`200 OK`):

```json
{
  "results": [
    {
      "doc_id": "02260d9a842e4e9488117a74369b55f7",
      "title": "machine_learning.txt",
      "chunk_index": 0,
      "text": "Machine learning is a core branch of artificial intelligence...",
      "start_char": 0,
      "end_char": 1000,
      "score": 0.523886
    }
  ]
}
```

- `question` must be non-empty / non-whitespace (`422` otherwise).
- `k` defaults to `3` and accepts integers from `1` to `100` (`422` otherwise).

## SQLite Persistence & Embedding Storage

- Database path defaults to `data/documents.db` relative to the repository root (overridable via `DOCUMENT_ASSISTANT_DB_PATH`).
- `chunks` stores `doc_id`, `chunk_index`, `text`, `start_char`, `end_char`, `embedding` (JSON-serialized float list, not pickle), and `embedding_model` (`sentence-transformers/all-MiniLM-L6-v2`).
- Existing documents created in earlier checkpoints are preserved and automatically backfilled on startup. Raw embedding vectors are never exposed in `GET /documents/{doc_id}`, `GET /documents/{doc_id}/chunks`, or `POST /search` responses.

## Running Automated Tests

All automated Pytest suites use isolated temporary SQLite databases and deterministic mock embeddings (so running Pytest does not touch `data/documents.db` or repeatedly load PyTorch weights):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Or:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Current Limitations

- **Brute-force search**: `POST /search` computes cosine similarity in memory across all stored chunk embeddings in SQLite (`matrix @ query_vec`). This is intended as a lightweight initial implementation for small-to-medium local collections rather than a million-scale vector index.
- **Embedding model truncation**: `all-MiniLM-L6-v2` truncates inputs beyond `256` wordpiece tokens; our `1,000`-character chunk size aligns well for typical prose, though dense token sequences beyond 256 tokens are truncated during embedding without modifying stored character chunks.
- **PDF extraction**: Only text-based PDFs are supported; scanned (image-only) and encrypted PDFs return `HTTP 400` (OCR is not implemented).
- **No LLM answer generation**: The project currently stops at semantic chunk retrieval (`POST /search`); LLM question-answering (`POST /ask`) is outside the current scope.
