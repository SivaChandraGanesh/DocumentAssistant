# DocumentAssistant

A beginner-friendly FastAPI backend service for ingesting, extracting, chunking, persisting, and retrieving documents in SQLite, built step by step as the foundation for a Retrieval-Augmented Generation (RAG) Document Assistant.

## Current Scope (Checkpoint 4)

- Health check endpoint (`GET /health`)
- Persistent SQLite storage (`data/documents.db`) with `documents` and `chunks` tables initialized via FastAPI lifespan
- Automatic text chunking (`chunking.py`) on document creation and upload, plus startup backfilling for pre-existing documents
- Create document from JSON (`POST /documents`)
- Upload and extract text from `.txt`, `.md`, and `.pdf` files (`POST /documents/upload`)
- List stored document metadata without full text (`GET /documents`)
- Retrieve full stored document title and text (`GET /documents/{doc_id}`)
- Retrieve ordered document chunks with character offsets (`GET /documents/{doc_id}/chunks`)
- Automated unit and integration tests using `pytest` and FastAPI `TestClient`
- Interactive API documentation via Swagger UI (`/docs`)

## Prerequisites

- Python 3.11 or later
- Git

## Installation (Windows PowerShell)

1. Clone the repository and enter the project folder:

```powershell
git clone https://github.com/SivaChandraGanesh/DocumentAssistant.git
cd DocumentAssistant
```

2. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution for activation, invoke `.\.venv\Scripts\python.exe` directly without activating.

3. Install runtime dependencies (and optionally development/test dependencies):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Database Storage, Schema, and Backfill

- Documents and chunks are stored persistently in SQLite at `data/documents.db` relative to the project root directory (independent of the working directory where Uvicorn is launched).
- You can override the database path via the `DOCUMENT_ASSISTANT_DB_PATH` environment variable (used by automated tests for isolation).
- `documents` table: `id TEXT PRIMARY KEY`, `title TEXT NOT NULL`, `filename TEXT`, `text TEXT NOT NULL`, `created_at TEXT NOT NULL`.
- `chunks` table: `doc_id TEXT NOT NULL`, `chunk_index INTEGER NOT NULL`, `text TEXT NOT NULL`, `start_char INTEGER NOT NULL`, `end_char INTEGER NOT NULL`, with composite primary key `(doc_id, chunk_index)` and foreign key `doc_id -> documents(id)` (`PRAGMA foreign_keys = ON` enforced per connection).
- Document and chunk inserts execute atomically inside a single SQLite transaction (`executemany()`).
- **Existing-document backfill**: On startup (`init_db()`), any pre-existing non-empty document in `documents` that has no rows in `chunks` is automatically chunked and backfilled once while preserving its original `id`, `text`, and `created_at`. Repeated restarts do not create duplicate chunks.

## Text Chunking Behavior

- **Default chunk size**: `1000` characters
- **Default overlap**: `200` characters
- **Step size**: `size - overlap` (`800` characters by default)
- **Character offsets**:
  - `start_char`: zero-based **inclusive** starting character index in the original text (`text[start_char:end_char]`)
  - `end_char`: zero-based **exclusive** ending character index (`min(start_char + size, len(text))`)
  - `chunk_index`: zero-based sequential chunk index (`0, 1, 2, ...`)
- Empty documents produce `0` chunks. Text is never stripped or normalized so offsets remain exact slices of the stored document text.

## Running the Application

Start the FastAPI server with Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Once running:

- API base URL: `http://127.0.0.1:8000`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/documents` | Accepts JSON `{"title": "...", "text": "..."}`, persists document + chunks atomically (`201 Created`) |
| `POST` | `/documents/upload` | Accepts `multipart/form-data` (`file`) for `.txt`, `.md`, or `.pdf`, persists document + chunks (`201 Created`) |
| `GET` | `/documents` | Lists metadata (`doc_id`, `title`, `created_at`) ordered newest-first without full text (`200 OK`) |
| `GET` | `/documents/{doc_id}` | Returns `{"doc_id": "...", "title": "...", "text": "..."}` or `404 Not Found` |
| `GET` | `/documents/{doc_id}/chunks` | Returns chunks ordered by `chunk_index` (`chunk_index`, `text`, `start_char`, `end_char`), `[]` if empty, or `404 Not Found` |

## File Upload Validations (`POST /documents/upload`)

- **Supported file formats**: `.txt`, `.md`, and `.pdf` (case-insensitive)
- **Maximum file size**: `5 MB` (`5 * 1024 * 1024` bytes = `5,242,880` bytes)
- **Error status codes**:
  - `400 Bad Request`: Empty file, invalid filename, invalid UTF-8 bytes in `.txt`/`.md`, unreadable/corrupted PDF, encrypted PDF, or PDF with no extractable text (`No text found; the PDF may contain scanned images.`)
  - `413 Content Too Large`: File exceeds `5 MB`
  - `415 Unsupported Media Type`: File extension is not `.txt`, `.md`, or `.pdf`
  - `422 Unprocessable Content`: Missing required `file` upload field

## Running Automated Tests

Run the full Pytest unit and integration test suite (all tests use isolated temporary SQLite databases and do not modify `data/documents.db`):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Or using the virtual environment `pytest` executable directly:

```powershell
.\.venv\Scripts\pytest.exe -v
```

## Current Limitations

- Only **text-based PDFs** are supported; scanned (image-only) and encrypted PDFs return `HTTP 400` (OCR is not implemented).
- Embeddings, vector similarity search, and LLM question answering are deferred to future checkpoints.
