# Checkpoint 3 Completion Report (December 8)

## 1. Implementation Summary

Checkpoint 3 transitions **DocumentAssistant** from volatile in-memory dictionary storage to persistent **SQLite** storage (`sqlite3` with explicit parameterized SQL) and adds **PDF text extraction** (`pypdf`):

- Installed `pypdf==7.3.1` in `.venv` and updated `requirements.txt`.
- Updated `.gitignore` to exclude `data/`, SQLite database/journal files, temporary uploads, and test artifacts.
- Created `db.py` using Python's built-in `sqlite3` module with explicit parameterized SQL (`?` placeholders), UTC ISO-8601 timestamps, CWD-independent `data/documents.db` path resolution (`DOCUMENT_ASSISTANT_DB_PATH` override supported for isolated tests), reliable transaction handling, and guaranteed per-call connection closing.
- Extended `extract.py` to support `.pdf` alongside `.txt` and `.md` (case-insensitive) via `BytesIO` and `pypdf.PdfReader`, raising `PDFExtractionError` cleanly for empty/scanned, encrypted, or corrupted/malformed PDFs.
- Updated `main.py` with FastAPI `lifespan` initialization (`db.init_db()`), replaced the in-memory dictionary with `db.py` functions, added `GET /documents` metadata listing (`doc_id`, `title`, `created_at` without full text), used `run_in_threadpool` inside `async def upload_document`, and preserved all Checkpoint 1 & 2 contracts.
- Executed isolated database tests, SQLite schema/query inspection, live PDF/API tests, a real two-process Uvicorn server restart persistence test, and full regression tests.

---

## 2. Final Project Structure

```text
DocumentAssistant/
├── .git/
├── .venv/                         (ignored by Git)
├── __pycache__/                   (ignored by Git)
├── notes/
│   ├── checkpoint-01.md
│   ├── checkpoint-02.md
│   └── checkpoint-03.md
├── reports/
│   ├── checkpoint-01-dec-06.md
│   ├── checkpoint-02-dec-07.md
│   └── checkpoint-03-dec-08.md
├── .gitignore
├── db.py
├── extract.py
├── main.py
├── README.md
└── requirements.txt
```

---

## 3. New and Modified Files

| File | Action | Purpose |
|---|---|---|
| `db.py` | Created | Plain-SQL `sqlite3` persistence layer (`init_db`, `save_document`, `get_document`, `list_documents`) |
| `extract.py` | Modified | Added `PDFExtractionError` and `.pdf` multi-page extraction using `BytesIO` + `pypdf.PdfReader` |
| `main.py` | Modified | Added FastAPI `lifespan`, replaced in-memory dict with SQLite persistence, added `GET /documents`, added `PDFExtractionError` -> `400` mapping |
| `requirements.txt` | Modified | Added `pypdf==7.3.1` |
| `.gitignore` | Modified | Excluded `data/`, `*.db`, `*.sqlite*`, `-wal`/`-shm`/`-journal`, `uploads/`, `test_data/`, `tmp/`, `temp/` |
| `README.md` | Modified | Documented SQLite persistence, DB location, `.pdf` support, `GET /documents`, validations, and PDF/OCR limitations |
| `notes/checkpoint-03.md` | Created | Study notes for SQLite, relational schema, constraints, SQL queries, parameterized queries, transactions, connections, UTC timestamps, FastAPI lifespan, and `BytesIO`/PDF extraction |
| `reports/checkpoint-03-dec-08.md` | Created | This Checkpoint 3 technical completion report |

---

## 4. Complete `db.py`

```python
"""SQLite persistence layer for DocumentAssistant (Checkpoint 3).

Uses Python's built-in sqlite3 module with explicit parameterized SQL queries
and per-operation connections so database handles are never shared across threads.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "documents.db"
DB_PATH_ENV_VAR = "DOCUMENT_ASSISTANT_DB_PATH"


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Return the configured SQLite file path independent of working directory."""
    if db_path is not None:
        return Path(db_path)

    env_path = os.environ.get(DB_PATH_ENV_VAR)
    if env_path:
        return Path(env_path)

    return DEFAULT_DB_PATH


@contextmanager
def _get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Open a fresh SQLite connection with transaction handling and close it on exit."""
    resolved_path = resolve_db_path(db_path)
    conn = sqlite3.connect(resolved_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path | str | None = None) -> None:
    """Create the data directory and documents table if they do not exist."""
    resolved_path = resolve_db_path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    with _get_connection(resolved_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                filename TEXT,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_document(
    doc_id: str,
    title: str,
    text: str,
    filename: str | None = None,
    created_at: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, str | None]:
    """Insert a document into SQLite using parameterized SQL and return its metadata."""
    timestamp = created_at or _utc_now_iso()

    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (id, title, filename, text, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, title, filename, text, timestamp),
        )

    return {
        "doc_id": doc_id,
        "title": title,
        "filename": filename,
        "created_at": timestamp,
    }


def get_document(
    doc_id: str,
    db_path: Path | str | None = None,
) -> dict[str, str | None] | None:
    """Retrieve a single document by ID, or return None if it does not exist."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, title, filename, text, created_at
            FROM documents
            WHERE id = ?
            """,
            (doc_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "doc_id": row["id"],
        "title": row["title"],
        "filename": row["filename"],
        "text": row["text"],
        "created_at": row["created_at"],
    }


def list_documents(db_path: Path | str | None = None) -> list[dict[str, str]]:
    """Return metadata for all documents ordered newest-first without full text."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, title, created_at
            FROM documents
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()

    return [
        {
            "doc_id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]
```

---

## 5. Complete Updated `main.py`

```python
"""DocumentAssistant FastAPI application (Checkpoint 3).

Provides a SQLite-backed API for checking service health, creating documents
from JSON payloads, uploading validated .txt, .md, and .pdf files, listing
stored document metadata, and retrieving full documents by ID.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

import db
from extract import PDFExtractionError, UnsupportedFileType, extract_text

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite storage when the FastAPI application starts."""
    db.init_db()
    yield


app = FastAPI(title="DocumentAssistant", lifespan=lifespan)


class DocumentIn(BaseModel):
    """Request payload schema for creating a new document via JSON."""

    title: str
    text: str


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def create_document(document: DocumentIn) -> dict[str, str]:
    """Persist a JSON document in SQLite and return its generated unique ID."""
    doc_id = uuid4().hex
    db.save_document(
        doc_id=doc_id,
        title=document.title,
        text=document.text,
        filename=None,
    )
    return {"doc_id": doc_id}


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Validate, extract text from, and store an uploaded .txt, .md, or .pdf file."""
    safe_filename = Path(file.filename or "").name
    if not safe_filename:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    try:
        # Read at most MAX_FILE_SIZE_BYTES + 1 so oversized files are rejected
        # without loading arbitrarily large payloads into memory.
        data = await file.read(MAX_FILE_SIZE_BYTES + 1)
    finally:
        await file.close()

    if len(data) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the maximum allowed size of {MAX_FILE_SIZE_BYTES} bytes (5 MB).",
        )

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        text = await run_in_threadpool(extract_text, safe_filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be valid UTF-8 encoded text.",
        ) from exc

    doc_id = uuid4().hex
    await run_in_threadpool(
        db.save_document,
        doc_id=doc_id,
        title=safe_filename,
        text=text,
        filename=safe_filename,
    )
    return {
        "doc_id": doc_id,
        "character_count": len(text),
    }


@app.get("/documents")
def list_all_documents() -> list[dict[str, str]]:
    """Return document metadata (doc_id, title, created_at) without full text."""
    return db.list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, str]:
    """Retrieve a stored document by ID or raise 404 if it does not exist."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return {
        "doc_id": str(document["doc_id"]),
        "title": str(document["title"]),
        "text": str(document["text"]),
    }
```

---

## 6. Complete Updated `extract.py`

```python
"""Text extraction utilities for uploaded documents (Checkpoint 3).

Supports UTF-8 plain text (.txt), Markdown (.md), and text-based PDF (.pdf)
files.
"""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".pdf"})


class UnsupportedFileType(Exception):
    """Raised when an uploaded file has an unsupported file extension."""


class PDFExtractionError(Exception):
    """Raised when text cannot be extracted from an uploaded PDF file."""


def _extract_pdf_text(data: bytes) -> str:
    """Extract and join readable text across all pages of a PDF document."""
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise PDFExtractionError(
                "Encrypted PDF documents are not supported."
            )

        page_texts: list[str] = []
        for page in reader.pages:
            extracted = (page.extract_text() or "").strip()
            if extracted:
                page_texts.append(extracted)
    except PDFExtractionError:
        raise
    except PyPdfError as exc:
        raise PDFExtractionError(
            "Unable to read PDF file; it may be corrupted or malformed."
        ) from exc
    except Exception as exc:
        raise PDFExtractionError(
            "Unable to read PDF file; it may be corrupted or malformed."
        ) from exc

    combined_text = "\n\n".join(page_texts).strip()
    if not combined_text:
        raise PDFExtractionError(
            "No text found; the PDF may contain scanned images."
        )

    return combined_text


def extract_text(filename: str, data: bytes) -> str:
    """Validate file extension and extract text from supported file bytes.

    Args:
        filename: Original name of the uploaded file.
        data: Raw file contents in bytes.

    Returns:
        Extracted text string.

    Raises:
        UnsupportedFileType: If the file extension is not .txt, .md, or .pdf.
        UnicodeDecodeError: If a .txt or .md file is not valid UTF-8.
        PDFExtractionError: If a .pdf file is unreadable, encrypted, or has no text.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type '{extension or 'none'}'. Only .txt, .md, and .pdf files are supported."
        )

    if extension == ".pdf":
        return _extract_pdf_text(data)

    return data.decode("utf-8")
```

---

## 7. Updated `requirements.txt`

```text
fastapi==0.166.0
uvicorn==0.56.0
python-multipart==0.0.34
pypdf==7.3.1
```

---

## 8. Database Schema

Table `documents`:

```sql
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
)
```

Column metadata (`PRAGMA table_info(documents)`):

| cid | name | type | notnull | dflt_value | pk |
|---|---|---|---|---|---|
| `0` | `id` | `TEXT` | `0` (`PRIMARY KEY`) | `None` | `1` |
| `1` | `title` | `TEXT` | `1` | `None` | `0` |
| `2` | `filename` | `TEXT` | `0` (nullable) | `None` | `0` |
| `3` | `text` | `TEXT` | `1` | `None` | `0` |
| `4` | `created_at` | `TEXT` | `1` | `None` | `0` |

---

## 9. SQL Queries Used and Their Purposes

1. **Table Initialization (`init_db`)**:
   ```sql
   CREATE TABLE IF NOT EXISTS documents (
       id TEXT PRIMARY KEY,
       title TEXT NOT NULL,
       filename TEXT,
       text TEXT NOT NULL,
       created_at TEXT NOT NULL
   )
   ```
   Creates the `documents` table if absent without altering existing rows.

2. **Document Insertion (`save_document`)**:
   ```sql
   INSERT INTO documents (id, title, filename, text, created_at)
   VALUES (?, ?, ?, ?, ?)
   ```
   Safely inserts JSON (`filename=None`) or uploaded documents using `?` placeholders.

3. **Single Document Lookup (`get_document`)**:
   ```sql
   SELECT id, title, filename, text, created_at
   FROM documents
   WHERE id = ?
   ```
   Retrieves one full document by primary key `id`.

4. **Document Metadata Listing (`list_documents`)**:
   ```sql
   SELECT id, title, created_at
   FROM documents
   ORDER BY created_at DESC, rowid DESC
   ```
   Returns metadata only (omitting `text`) in deterministic newest-first order.

---

## 10. Terminal Commands Executed

```powershell
# Pre-implementation Git, PR #1, reference files, and Checkpoint 2 baseline check
git branch --show-current
git rev-parse HEAD
git ls-remote origin
git status
Invoke-RestMethod -Uri 'https://api.github.com/repos/SivaChandraGanesh/DocumentAssistant/pulls/1'
Invoke-RestMethod -Uri 'https://api.github.com/repos/SivaChandraGanesh/DocumentAssistant/pulls/1/commits'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/database/sqlite.py'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/services/document/extractors.py'
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'

# Install pypdf and inspect capabilities
.\.venv\Scripts\python.exe -m pip install pypdf
.\.venv\Scripts\python.exe -m pip show pypdf

# Run full isolated database, PDF, listing, restart persistence, and regression suite
.\.venv\Scripts\python.exe <scratch>\test_cp3_all.py
```

---

## 11. Actual Database Inspection Results

Isolated unit SQLite inspection (`sqlite3` module):

- **Table Schema (`sqlite_master`)**:
  `CREATE TABLE documents (id TEXT PRIMARY KEY, title TEXT NOT NULL, filename TEXT, text TEXT NOT NULL, created_at TEXT NOT NULL)`
- **Columns (`PRAGMA table_info(documents)`)**:
  `[(0, 'id', 'TEXT', 0, None, 1), (1, 'title', 'TEXT', 1, None, 0), (2, 'filename', 'TEXT', 0, None, 0), (3, 'text', 'TEXT', 1, None, 0), (4, 'created_at', 'TEXT', 1, None, 0)]`
- **Parameterized `INSERT` & `SELECT` check**:
  Inserted `('doc-sql-inspect', 'Inspect Title', None, 'Direct parameterized insert', ...)` -> Selected `('doc-sql-inspect', 'Inspect Title', None, '2026-12-10T15:58:13.443667+00:00')`.
- **SQL injection string check**:
  Saved title `"'; DROP TABLE documents; --"` via `db.save_document()`; table remained intact and returned exact literal title.
- **Record Count**: `4`
- **Metadata Rows**:
  - `('doc-sql-inspect', 'Inspect Title', None, '2026-12-10T15:58:13.443667+00:00')`
  - `('doc-md-1', 'guide.md', 'guide.md', '2026-12-10T15:58:13.420916+00:00')`
  - `('doc-txt-1', 'readme.txt', 'readme.txt', '2026-12-10T15:58:13.412017+00:00')`
  - `('doc-json-1', "'; DROP TABLE documents; --", None, '2026-12-10T15:58:13.395491+00:00')`

Live test database inspection after server restart:
- **Record Count**: `6` (`single.pdf`, `multi.PDF`, `Restart JSON Doc`, `restart_note.txt`, `notes.md`, `exact_5mb.txt`).

---

## 12. Actual PDF and API Test Results

Executed against live Uvicorn (`http://127.0.0.1:8000`) with an isolated temporary SQLite database (`DOCUMENT_ASSISTANT_DB_PATH`):

| Test Case | Expected Status | Observed Status | Result Summary |
|---|---|---|---|
| `GET /documents` on empty database | `200` | `200` | `[]` |
| Upload valid `single.pdf` | `201` | `201` | `{"doc_id":"43b16b334cdc402aa71f63d3937877e9","character_count":21}`; `GET` returned exact text |
| Upload multipage `multi.PDF` (3 pages, page 2 blank) | `201` | `201` | `{"doc_id":"22424e33e9504a27b56a04182f3cf6d3","character_count":34}`; `GET` returned `"First page text.\n\nThird page text."` |
| Upload `blank.pdf` (no extractable text) | `400` | `400` | `{"detail":"No text found; the PDF may contain scanned images."}` |
| Upload `malformed.pdf` | `400` | `400` | `{"detail":"Unable to read PDF file; it may be corrupted or malformed."}` |
| Upload `encrypted.pdf` | `400` | `400` | `{"detail":"Encrypted PDF documents are not supported."}` |
| Verify failed PDF uploads did not persist | `2` stored docs | `2` stored docs | `GET /documents` count stayed `2` after all 3 failed PDF uploads |
| `GET /documents` with JSON + TXT + MD + PDFs | `200` | `200` | Returned 6 items; each item had keys `{"doc_id", "title", "created_at"}` and excluded `text` |
| CWD-independent `resolve_db_path()` | `<repo>\data\documents.db` | Passed | Returned `C:\Users\manna\OneDrive\Desktop\DocumentAssistant\data\documents.db` while `os.chdir` pointed to temp dir |

---

## 13. Server Restart Persistence Evidence

1. Started Uvicorn server #1 (`DOCUMENT_ASSISTANT_DB_PATH=<tmpdir>\live_persistence.db`) and stored:
   - JSON doc `050becccadf148cfa03fbba64a33fd5b` (`"Restart JSON Doc"`)
   - TXT upload `3a4d78a76481471baf2058b83f002c95` (`"restart_note.txt"`, Unicode `"Unicode TXT survives restart: 世界 café 🚀 résumé"`)
   - Multipage PDF `22424e33e9504a27b56a04182f3cf6d3` (`"multi.PDF"`, `"First page text.\n\nThird page text."`)
2. Terminated server #1 (`proc1.terminate(); proc1.wait()`) and confirmed `http://127.0.0.1:8000/health` failed (`URLError`).
3. Started Uvicorn server #2 pointing to the exact same `live_persistence.db` file.
4. Retrieved all three documents by original ID and listed all documents:
   - `GET /documents/050becccadf148cfa03fbba64a33fd5b` -> `200 OK` (exact JSON title & text)
   - `GET /documents/3a4d78a76481471baf2058b83f002c95` -> `200 OK` (exact filename & Unicode text)
   - `GET /documents/22424e33e9504a27b56a04182f3cf6d3` -> `200 OK` (exact PDF filename & multi-page extracted text)
   - `GET /documents` -> `200 OK` with all `6` records intact.

---

## 14. Regression Test Results

| Check | Expected Status | Observed Status | Observed Response Summary |
|---|---|---|---|
| `GET /health` | `200` | `200` | `{"status":"ok"}` |
| `POST /documents` (JSON) | `201` | `201` | `{"doc_id":"050becccadf148cfa03fbba64a33fd5b"}` |
| `POST /documents/upload` (`.txt` UTF-8) | `201` | `201` | `character_count: 46` |
| `POST /documents/upload` (`.md`) | `201` | `201` | `character_count: 39` |
| `POST /documents/upload` (exact `5 MB`) | `201` | `201` | `character_count: 5242880` |
| `POST /documents/upload` (`empty.txt`) | `400` | `400` | `{"detail":"Uploaded file is empty."}` |
| `POST /documents/upload` (`image.jpg`) | `415` | `415` | `{"detail":"Unsupported file type '.jpg'. Only .txt, .md, and .pdf files are supported."}` |
| `POST /documents/upload` (`5 MB + 1`) | `413` | `413` | `{"detail":"File exceeds the maximum allowed size of 5242880 bytes (5 MB)."}` |
| `POST /documents/upload` (invalid UTF-8) | `400` | `400` | `{"detail":"File must be valid UTF-8 encoded text."}` |
| `POST /documents/upload` (missing `file`) | `422` | `422` | Validation error detail |
| `GET /documents/does-not-exist` | `404` | `404` | `{"detail":"Document with ID 'does-not-exist' was not found."}` |
| `GET /docs` & `GET /openapi.json` | `200` | `200` | Swagger UI served; OpenAPI includes `/documents`, `/documents/upload`, `/documents/{doc_id}`, `/health` |

---

## 15. Errors Encountered and Fixes

- **Test script connection closing on Windows (`WinError 32`)**: During the first test run, `TemporaryDirectory` cleanup failed on `live_persistence.db` because the test runner's inspection block used `with sqlite3.connect(live_db) as conn:` (which commits transactions but does not close the underlying connection). Fixed the test script to wrap `sqlite3.connect(...)` in `contextlib.closing(...)`. Production `db.py` already closed every connection inside `finally: conn.close()`, so re-running the full suite exited cleanly with code `0`.

---

## 16. Known Limitations

- Scanned PDFs (image-only PDFs without embedded text streams) return HTTP `400` because OCR is intentionally out of scope.
- Encrypted/password-protected PDFs are not supported and return HTTP `400`.
- Text chunking, embeddings, semantic search, vector databases, and LLM integration are deferred to upcoming checkpoints.

---

## 17. Acceptance Checklist

- [x] Verified branch `feature/document-assistant`, remote commit, PR #1 status, and baseline API
- [x] Created `db.py` using `sqlite3` with explicit parameterized SQL, CWD-independent DB path, transaction safety, and guaranteed connection closing
- [x] Updated `.gitignore` to exclude generated SQLite files and test artifacts
- [x] Integrated FastAPI `lifespan` (`db.init_db()`), replaced in-memory dict, added `GET /documents`, and used `run_in_threadpool` in upload handler
- [x] Installed `pypdf==7.3.1`, updated `requirements.txt`, and implemented `.pdf` multi-page extraction and clean error handling in `extract.py`
- [x] Executed isolated DB tests, DB inspection, PDF tests, listing tests, real two-process restart persistence test, and full regression suite
- [x] Updated `README.md` and created `notes/checkpoint-03.md` and `reports/checkpoint-03-dec-08.md`

---

## 18. Concepts to Study Later

- SQLite architecture & relational tables, rows, columns
- `PRIMARY KEY`, `NOT NULL`, and nullable columns
- SQL `CREATE TABLE`, `INSERT`, `SELECT`, `UPDATE`, `DELETE`, and indexes
- Parameterized queries (`?` placeholders) vs SQL injection
- Database transactions (`with conn:` / `commit()` / `rollback()`) and explicit connection closing
- UTC ISO-8601 timestamps
- FastAPI `lifespan` and `run_in_threadpool`
- `BytesIO` and PDF text extraction with `pypdf`
