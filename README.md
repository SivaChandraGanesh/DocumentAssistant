# DocumentAssistant

A beginner-friendly FastAPI backend for ingesting documents, extracting text, chunking, persisting embeddings in SQLite, indexing vectors in persistent ChromaDB, and running semantic chunk search with optional document filtering.

## Features Implemented

- **Health Check (`GET /health`)**: Service readiness endpoint.
- **JSON & Multipart File Ingestion (`POST /documents`, `POST /documents/upload`)**: Accepts JSON text or validated `.txt`, `.md` (UTF-8), and text-based `.pdf` files up to `5 MB` using bounded async reads (`5 MB + 1`), extracts text cleanly, chunks, embeds, stores in SQLite, and indexes into ChromaDB.
- **Authoritative SQLite Storage (`db.py`)**: Stores documents, chunks, 384-D JSON embeddings, and a durable `chroma_indexed` sync flag in `data/documents.db` using native `sqlite3` and parameterized SQL (`?` placeholders) with `PRAGMA foreign_keys = ON`.
- **Persistent ChromaDB Vector Index (`vector_store.py`)**: Stores derived vectors in a local persistent ChromaDB collection named `chunks` configured with cosine distance (`"hnsw:space": "cosine"`) under `data/chroma`, reusing explicit `all-MiniLM-L6-v2` embeddings.
- **Sliding-Window Chunking (`chunking.py`)**: Splits document text into overlapping chunks (default `1000` characters, `200` overlap, step `800`) preserving exact `start_char` and `end_char` offsets.
- **Local CPU Embeddings (`embeddings.py`)**: Lazily loads and caches `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized vectors) on CPU with batch size `32` and zero paid API keys.
- **Semantic Search & Document Filtering (`search.py` / `POST /search`)**: Queries ChromaDB for top-`k` semantically nearest chunks across all documents or restricted to a single `doc_id` using ChromaDB metadata filtering (`where={"doc_id": ...}`).
- **Automatic Migration, Backfill & Recovery**: Safely migrates older SQLite schemas on startup, backfills missing chunks/embeddings, syncs pending ChromaDB entries, and automatically rebuilds `data/chroma` from SQLite if the vector directory is deleted.

## Architecture: SQLite vs ChromaDB Responsibilities

```text
DocumentAssistant/
├── main.py          # FastAPI app, lifespan sync/recovery, endpoints, HTTP error mapping
├── extract.py       # .txt / .md UTF-8 decoding and pypdf multi-page PDF text extraction
├── chunking.py      # Deterministic sliding-window character chunker (size=1000, overlap=200)
├── embeddings.py    # Lazy-loaded CPU SentenceTransformer (all-MiniLM-L6-v2, 384-D)
├── db.py            # Authoritative SQLite store (documents, chunks, embeddings, chroma_indexed)
├── vector_store.py  # Derived persistent ChromaDB collection ('chunks', cosine distance)
├── search.py        # ChromaDB semantic search + optional doc_id filter + NumPy math utility
└── tests/           # Pytest unit and integration suites (39 tests)
```

- **SQLite (`data/documents.db`)** is the authoritative source of truth for all documents, chunks, raw embeddings, and sync state (`chroma_indexed`).
- **ChromaDB (`data/chroma`)** is the derived persistent vector index holding chunk IDs (`{doc_id}_{chunk_index}`), chunk text, 384-D embeddings, and metadata (`doc_id`, `chunk_index`, `title`, `start_char`, `end_char`).

## Tech Stack

- **Language**: Python 3.11+
- **Web Framework & Server**: FastAPI, Uvicorn, Pydantic, `python-multipart`
- **Document Extraction**: `pypdf`
- **Relational & Vector Storage**: Built-in `sqlite3`, `chromadb`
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

If PowerShell blocks activation scripts, run `.\.venv\Scripts\python.exe` directly.

3. Install dependencies (install CPU-only PyTorch first to avoid downloading unused CUDA binaries):

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Storage Paths & Environment Overrides

- **SQLite database**: `data/documents.db` relative to the project root (override via `DOCUMENT_ASSISTANT_DB_PATH`).
- **ChromaDB vector directory**: `data/chroma` relative to the project root (override via `DOCUMENT_ASSISTANT_CHROMA_DIR`).
- Both paths resolve independently of the directory where Uvicorn is launched.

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
| `POST` | `/documents` | Creates, chunks, embeds, stores in SQLite, and indexes in ChromaDB (`201 Created`) |
| `POST` | `/documents/upload` | Uploads, validates (`<= 5 MB`, `.txt`/`.md`/`.pdf`), extracts, chunks, embeds, stores, and indexes (`201 Created`) |
| `GET` | `/documents` | Lists metadata (`doc_id`, `title`, `created_at`) newest-first without full text (`200 OK`) |
| `GET` | `/documents/{doc_id}` | Returns `doc_id`, `title`, and full `text` (`200 OK` or `404 Not Found`) |
| `GET` | `/documents/{doc_id}/chunks` | Returns ordered chunks (`chunk_index`, `text`, `start_char`, `end_char`) (`200 OK` or `404 Not Found`) |
| `POST` | `/search` | Semantic ChromaDB search across all docs or filtered by optional `doc_id` (`200 OK`, `422`, or `503`) |

### Example Document Upload

```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/upload" -F "file=@machine_learning.txt"
```

### Example Semantic Search Requests

Global search across all indexed documents:

```json
{
  "question": "How does machine learning work?",
  "k": 3
}
```

Document-specific search restricted to one `doc_id` via ChromaDB metadata filtering:

```json
{
  "question": "How does machine learning work?",
  "k": 3,
  "doc_id": "02260d9a842e4e9488117a74369b55f7"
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
- `k` defaults to `3` and accepts integers `1 <= k <= 100` (`422` otherwise).
- `doc_id` is optional; if provided, must be non-empty / non-whitespace (`422` otherwise). If the document has no indexed chunks, returns `{"results": []}`.

## Running Automated Tests

All Pytest suites use isolated temporary SQLite and ChromaDB paths and controlled mock embeddings:

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Consistency, Recovery Behavior, and Known Limitations

- **Cross-store consistency & recovery**: SQLite commits documents, chunks, and embeddings first with `chroma_indexed = 0`, then upserts into ChromaDB and sets `chroma_indexed = 1`.
  - If ChromaDB fails during upload/creation, the SQLite document is **not** lost (`chroma_indexed = 0` remains pending), and the endpoint returns `HTTP 503`.
  - Before executing `POST /search`, any pending (`chroma_indexed = 0`) or missing ChromaDB entries are synchronized automatically from SQLite; if ChromaDB remains unavailable, `POST /search` returns `HTTP 503` rather than silently returning incomplete results.
  - If the `data/chroma` folder is deleted, `init_db()` or the next search automatically rebuilds the entire ChromaDB collection from SQLite's stored embeddings without regenerating vectors.
- **Embedding truncation**: `all-MiniLM-L6-v2` truncates tokens past `256` wordpiece tokens.
- **PDF limitation**: Only text-based PDFs are supported; scanned and encrypted PDFs return `HTTP 400` (no OCR).
- **No LLM answer generation yet**: `POST /search` returns ranked semantic chunks only (`POST /ask` is not implemented).
