# Checkpoint 4 Completion Report (December 9)

## 1. Implementation Summary

Checkpoint 4 adds deterministic sliding-window text chunking, persistent SQLite chunk storage with foreign-key enforcement and atomic transactions, startup backfilling for pre-existing documents, a new chunk retrieval API endpoint, and automated unit + integration tests:

- Installed `pytest==9.2.0` and `httpx==0.29.0` in `.venv` and recorded them in `requirements-dev.txt` (without upgrading runtime dependencies).
- Followed Test-Driven Development (TDD): wrote `tests/test_chunking.py` first, ran `pytest` and captured the initial `ModuleNotFoundError`, then implemented `chunking.py` (`chunk_text(text: str, size: int = 1000, overlap: int = 200)`).
- Updated `db.py` to enable `PRAGMA foreign_keys = ON;` on every connection, create the `chunks` table (`PRIMARY KEY (doc_id, chunk_index)`, `FOREIGN KEY (doc_id) REFERENCES documents (id)`), backfill pre-existing unchunked documents non-destructively in `init_db()`, save documents and chunks atomically via `executemany()` in a single transaction, and provide `get_document_chunks(doc_id)`.
- Updated `main.py` to generate and persist chunks on `POST /documents` and `POST /documents/upload` (preserving existing API responses and threadpool offloading), and added `GET /documents/{doc_id}/chunks`.
- Created `tests/test_integration.py` covering schema initialization, legacy backfill idempotency, atomic rollback on failed chunk insertion, foreign key enforcement, JSON/TXT/MD/PDF chunking, document isolation, empty text handling, `404` behavior, and rejected upload non-storage.
- Added `pytest.ini` (`pythonpath = .`) so both `pytest` CLI and `python -m pytest` resolve imports cleanly.
- Verified all 19 Pytest tests plus live Uvicorn HTTP tests, server restart persistence, Swagger UI / OpenAPI visibility, and Checkpoint 1–3 regressions.

---

## 2. Final Project Directory Structure

```text
DocumentAssistant/
├── .git/
├── .pytest_cache/                 (ignored by Git)
├── .venv/                         (ignored by Git)
├── __pycache__/                   (ignored by Git)
├── notes/
│   ├── checkpoint-01.md
│   ├── checkpoint-02.md
│   ├── checkpoint-03.md
│   └── checkpoint-04.md
├── reports/
│   ├── checkpoint-01-dec-06.md
│   ├── checkpoint-02-dec-07.md
│   ├── checkpoint-03-dec-08.md
│   └── checkpoint-04-dec-09.md
├── tests/
│   ├── test_chunking.py
│   └── test_integration.py
├── .gitignore
├── chunking.py
├── db.py
├── extract.py
├── main.py
├── pytest.ini
├── README.md
├── requirements-dev.txt
└── requirements.txt
```

---

## 3. New and Modified Files

| File | Action | Purpose |
|---|---|---|
| `chunking.py` | Created | Standalone `chunk_text()` sliding-window character chunker with parameter validation and exact offsets |
| `db.py` | Modified | Added `PRAGMA foreign_keys = ON`, `chunks` table, idempotent backfill in `init_db()`, atomic `save_document()`, and `get_document_chunks()` |
| `main.py` | Modified | Integrated `chunk_text()` into `POST /documents` and `POST /documents/upload`, added `GET /documents/{doc_id}/chunks` |
| `requirements-dev.txt` | Created | Records `-r requirements.txt`, `pytest==9.2.0`, and `httpx==0.29.0` |
| `pytest.ini` | Created | Configures `pythonpath = .` so `pytest` CLI and `python -m pytest` both import project modules cleanly |
| `tests/test_chunking.py` | Created | TDD unit tests for `chunk_text()` (12 test cases including parametrized invalid configurations) |
| `tests/test_integration.py` | Created | Automated database and FastAPI `TestClient` integration tests (7 test cases) |
| `README.md` | Modified | Documented chunking defaults, offsets, `chunks` schema, `GET /documents/{doc_id}/chunks`, backfill behavior, and Pytest commands |
| `notes/checkpoint-04.md` | Created | Beginner learning notes for RAG chunking, offsets, slicing, composite/foreign keys, transactions, `executemany()`, and TDD/Pytest |
| `reports/checkpoint-04-dec-09.md` | Created | This Checkpoint 4 completion report |

---

## 4. Complete `chunking.py`

```python
"""Character-based text chunking utility for DocumentAssistant (Checkpoint 4).

Provides an independent, deterministic sliding-window chunker with exact
character offsets, suitable for downstream persistence and RAG workflows.
"""


def chunk_text(
    text: str,
    size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, str | int]]:
    """Split text into overlapping character chunks with exact offsets.

    Args:
        text: Input document text to split. Exact whitespace and characters
            are preserved so offsets remain valid slices of the original text.
        size: Maximum number of characters per chunk. Must be greater than 0.
        overlap: Number of overlapping characters between consecutive chunks.
            Must be at least 0 and strictly smaller than size.

    Returns:
        List of chunk dictionaries containing chunk_index, text, start_char,
        and end_char. Returns an empty list when text is empty.

    Raises:
        ValueError: If size <= 0, overlap < 0, or overlap >= size.
    """
    if size <= 0:
        raise ValueError("Chunk size must be greater than 0.")
    if overlap < 0:
        raise ValueError("Chunk overlap must be non-negative.")
    if overlap >= size:
        raise ValueError("Chunk overlap must be less than chunk size.")

    if not text:
        return []

    text_length = len(text)
    if text_length <= size:
        return [
            {
                "chunk_index": 0,
                "text": text,
                "start_char": 0,
                "end_char": text_length,
            }
        ]

    step = size - overlap
    chunks: list[dict[str, str | int]] = []
    for chunk_index, start_char in enumerate(range(0, text_length, step)):
        end_char = min(start_char + size, text_length)
        chunks.append(
            {
                "chunk_index": chunk_index,
                "text": text[start_char:end_char],
                "start_char": start_char,
                "end_char": end_char,
            }
        )

    return chunks
```

---

## 5. Complete Updated `db.py` and `main.py`

### `db.py`

```python
"""SQLite persistence layer for DocumentAssistant (Checkpoint 4).

Uses Python's built-in sqlite3 module with explicit parameterized SQL queries,
foreign key enforcement, atomic document-and-chunk transactions, and per-call
connections so database handles are never shared across threads.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

from chunking import chunk_text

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
    """Open a fresh SQLite connection with foreign keys and transaction handling."""
    resolved_path = resolve_db_path(db_path)
    conn = sqlite3.connect(resolved_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path | str | None = None) -> None:
    """Create documents and chunks tables if missing and backfill unchunked docs."""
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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                PRIMARY KEY (doc_id, chunk_index),
                FOREIGN KEY (doc_id) REFERENCES documents (id)
            )
            """
        )

        # Backfill chunks only for pre-existing documents that have no chunks yet.
        unchunked_docs = conn.execute(
            """
            SELECT d.id, d.text
            FROM documents AS d
            WHERE d.text != ''
              AND NOT EXISTS (
                  SELECT 1
                  FROM chunks AS c
                  WHERE c.doc_id = d.id
              )
            """
        ).fetchall()

        for row in unchunked_docs:
            doc_chunks = chunk_text(row["text"])
            if doc_chunks:
                conn.executemany(
                    """
                    INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            row["id"],
                            chunk["chunk_index"],
                            chunk["text"],
                            chunk["start_char"],
                            chunk["end_char"],
                        )
                        for chunk in doc_chunks
                    ],
                )


def save_document(
    doc_id: str,
    title: str,
    text: str,
    filename: str | None = None,
    created_at: str | None = None,
    db_path: Path | str | None = None,
    chunks: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, str | None]:
    """Insert a document and its chunks atomically in a single SQLite transaction."""
    timestamp = created_at or _utc_now_iso()
    chunks_to_save = chunk_text(text) if chunks is None else chunks

    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (id, title, filename, text, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, title, filename, text, timestamp),
        )
        if chunks_to_save:
            conn.executemany(
                """
                INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        chunk["chunk_index"],
                        chunk["text"],
                        chunk["start_char"],
                        chunk["end_char"],
                    )
                    for chunk in chunks_to_save
                ],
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


def get_document_chunks(
    doc_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, str | int]]:
    """Return all chunks for a document ordered by ascending chunk_index."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT chunk_index, text, start_char, end_char
            FROM chunks
            WHERE doc_id = ?
            ORDER BY chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()

    return [
        {
            "chunk_index": row["chunk_index"],
            "text": row["text"],
            "start_char": row["start_char"],
            "end_char": row["end_char"],
        }
        for row in rows
    ]
```

### `main.py`

```python
"""DocumentAssistant FastAPI application (Checkpoint 4).

Provides a SQLite-backed API for checking service health, creating documents
from JSON payloads, uploading validated .txt, .md, and .pdf files, chunking
document text automatically, listing metadata, and retrieving documents or
their ordered chunks.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from chunking import chunk_text
import db
from extract import PDFExtractionError, UnsupportedFileType, extract_text

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite storage and backfill chunks when the app starts."""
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
    """Persist a JSON document and its chunks atomically and return its ID."""
    doc_id = uuid4().hex
    chunks = chunk_text(document.text)
    db.save_document(
        doc_id=doc_id,
        title=document.title,
        text=document.text,
        filename=None,
        chunks=chunks,
    )
    return {"doc_id": doc_id}


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Validate, extract text, chunk, and store an uploaded .txt, .md, or .pdf file."""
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
    chunks = await run_in_threadpool(chunk_text, text)
    await run_in_threadpool(
        db.save_document,
        doc_id=doc_id,
        title=safe_filename,
        text=text,
        filename=safe_filename,
        chunks=chunks,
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


@app.get("/documents/{doc_id}/chunks")
def get_document_chunks(doc_id: str) -> list[dict[str, str | int]]:
    """Return all chunks for a stored document ordered by ascending chunk_index."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return db.get_document_chunks(doc_id)
```

---

## 6. Complete Automated Test Files

### `tests/test_chunking.py`

```python
"""Unit tests for text chunking behavior (written test-first for Checkpoint 4)."""

import pytest

from chunking import chunk_text


def _build_deterministic_text(length: int) -> str:
    """Create deterministic, non-uniform text of an exact character length."""
    parts: list[str] = []
    index = 0
    while sum(len(part) for part in parts) < length:
        parts.append(f"[{index:04d}:abcXYZ-]")
        index += 1
    return "".join(parts)[:length]


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_text("") == []


def test_text_shorter_than_size_produces_single_chunk() -> None:
    text = "  Leading spaces and\nnewlines are preserved exactly.  "
    chunks = chunk_text(text, size=100, overlap=20)

    assert len(chunks) == 1
    assert chunks[0] == {
        "chunk_index": 0,
        "text": text,
        "start_char": 0,
        "end_char": len(text),
    }


def test_text_equal_to_size_produces_single_chunk() -> None:
    text = _build_deterministic_text(1000)
    chunks = chunk_text(text, size=1000, overlap=200)

    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["start_char"] == 0
    assert chunks[0]["end_char"] == 1000
    assert chunks[0]["text"] == text


def test_2500_character_document_explicit_positions_and_overlaps() -> None:
    text = _build_deterministic_text(2500)
    chunks = chunk_text(text, size=1000, overlap=200)

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2, 3]
    assert [chunk["start_char"] for chunk in chunks] == [0, 800, 1600, 2400]
    assert [chunk["end_char"] for chunk in chunks] == [1000, 1800, 2500, 2500]
    assert [len(chunk["text"]) for chunk in chunks] == [1000, 1000, 900, 100]

    for chunk in chunks:
        assert chunk["text"] == text[chunk["start_char"] : chunk["end_char"]]

    # Consecutive full-size chunks share exactly 200 overlapping characters.
    assert chunks[0]["text"][-200:] == chunks[1]["text"][:200]
    assert chunks[1]["text"][-200:] == chunks[2]["text"][:200]

    # Final 100-character chunk overlaps completely with the end of chunk 2.
    assert len(chunks[3]["text"]) == 100
    assert chunks[3]["text"] == chunks[2]["text"][-100:]


def test_zero_overlap_produces_contiguous_non_overlapping_chunks() -> None:
    text = _build_deterministic_text(250)
    chunks = chunk_text(text, size=100, overlap=0)

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert [chunk["start_char"] for chunk in chunks] == [0, 100, 200]
    assert [chunk["end_char"] for chunk in chunks] == [100, 200, 250]
    assert "".join(chunk["text"] for chunk in chunks) == text


def test_unicode_text_preservation_and_character_offsets() -> None:
    unit = "Hello 世界 café 🚀 résumé | "
    text = (unit * 12)[:250]
    chunks = chunk_text(text, size=100, overlap=20)

    assert len(chunks) == 4
    assert [chunk["start_char"] for chunk in chunks] == [0, 80, 160, 240]
    assert [chunk["end_char"] for chunk in chunks] == [100, 180, 250, 250]

    for idx, chunk in enumerate(chunks):
        assert chunk["chunk_index"] == idx
        assert chunk["text"] == text[chunk["start_char"] : chunk["end_char"]]
        assert len(chunk["text"]) == chunk["end_char"] - chunk["start_char"]

    assert chunks[0]["text"][-20:] == chunks[1]["text"][:20]
    assert chunks[1]["text"][-20:] == chunks[2]["text"][:20]
    assert chunks[3]["text"] == chunks[2]["text"][-10:]


@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, -50),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunking_configuration_raises_value_error(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("sample text", size=size, overlap=overlap)
```

### `tests/test_integration.py`

```python
"""Automated database and FastAPI integration tests for Checkpoint 4."""

from contextlib import closing
import io
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

import db
from main import app


def _build_pdf_bytes(pages_text: list[str], password: str | None = None) -> bytes:
    """Create a real in-memory PDF fixture using pypdf."""
    writer = pypdf.PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font_dict = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
            )
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_deterministic_text(length: int) -> str:
    """Create deterministic, varied text of an exact length."""
    parts: list[str] = []
    idx = 0
    while sum(len(part) for part in parts) < length:
        parts.append(f"[chunk-seg-{idx:04d}]")
        idx += 1
    return "".join(parts)[:length]


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point DocumentAssistant at a temporary isolated SQLite database."""
    test_db = tmp_path / "isolated_test.db"
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    return test_db


def test_init_db_creates_documents_and_chunks_tables(isolated_db: Path) -> None:
    db.init_db()

    with closing(sqlite3.connect(isolated_db)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"documents", "chunks"}.issubset(tables)


def test_legacy_documents_survive_init_and_backfill_without_duplicates(
    isolated_db: Path,
) -> None:
    # Simulate a pre-Checkpoint-4 database containing only the documents table.
    legacy_id = "legacy-doc-001"
    legacy_text = _build_deterministic_text(2500)
    legacy_ts = "2026-12-08T10:00:00+00:00"

    with closing(sqlite3.connect(isolated_db)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO documents (id, title, filename, text, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (legacy_id, "Legacy Doc", "legacy.txt", legacy_text, legacy_ts),
            )

    # First initialization creates chunks table and backfills legacy_doc.
    db.init_db()
    # Second initialization must be idempotent and create no duplicate chunks.
    db.init_db()

    stored_doc = db.get_document(legacy_id)
    assert stored_doc is not None
    assert stored_doc["doc_id"] == legacy_id
    assert stored_doc["title"] == "Legacy Doc"
    assert stored_doc["text"] == legacy_text
    assert stored_doc["created_at"] == legacy_ts

    chunks = db.get_document_chunks(legacy_id)
    assert len(chunks) == 4
    assert [c["start_char"] for c in chunks] == [0, 800, 1600, 2400]
    assert [c["end_char"] for c in chunks] == [1000, 1800, 2500, 2500]


def test_failed_chunk_insertion_rolls_back_new_document(isolated_db: Path) -> None:
    db.init_db()

    bad_chunks = [
        {"chunk_index": 0, "text": "ok", "start_char": 0, "end_char": 2},
        # Duplicate chunk_index violates composite PRIMARY KEY (doc_id, chunk_index).
        {"chunk_index": 0, "text": "duplicate", "start_char": 0, "end_char": 9},
    ]

    with pytest.raises(sqlite3.IntegrityError):
        db.save_document(
            doc_id="atomic-fail-doc",
            title="Should Roll Back",
            text="ok duplicate",
            chunks=bad_chunks,
        )

    assert db.get_document("atomic-fail-doc") is None
    assert db.list_documents() == []
    assert db.get_document_chunks("atomic-fail-doc") == []


def test_foreign_key_enforcement_prevents_orphaned_chunks(isolated_db: Path) -> None:
    db.init_db()

    with pytest.raises(sqlite3.IntegrityError):
        with db._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("nonexistent-parent-id", 0, "orphan chunk", 0, 12),
            )


def test_json_txt_md_and_pdf_documents_are_chunked_and_isolated(
    isolated_db: Path,
) -> None:
    json_text = _build_deterministic_text(2500)
    txt_text = "TXT upload content: Hello 世界 🚀"
    md_text = "# Heading\n\nMarkdown body content."
    pdf_bytes = _build_pdf_bytes(["PDF Page 1 text.", "PDF Page 2 text."])

    with TestClient(app) as client:
        # JSON document (2,500 chars -> 4 chunks)
        r_json = client.post(
            "/documents",
            json={"title": "JSON 2500", "text": json_text},
        )
        assert r_json.status_code == 201
        json_id = r_json.json()["doc_id"]

        # TXT upload
        r_txt = client.post(
            "/documents/upload",
            files={"file": ("note.txt", txt_text.encode("utf-8"), "text/plain")},
        )
        assert r_txt.status_code == 201
        txt_id = r_txt.json()["doc_id"]

        # Markdown upload
        r_md = client.post(
            "/documents/upload",
            files={"file": ("readme.md", md_text.encode("utf-8"), "text/markdown")},
        )
        assert r_md.status_code == 201
        md_id = r_md.json()["doc_id"]

        # PDF upload
        r_pdf = client.post(
            "/documents/upload",
            files={"file": ("multi.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 201
        pdf_id = r_pdf.json()["doc_id"]

        # Verify JSON 2,500-char chunks
        c_json = client.get(f"/documents/{json_id}/chunks")
        assert c_json.status_code == 200
        json_chunks = c_json.json()
        assert [c["chunk_index"] for c in json_chunks] == [0, 1, 2, 3]
        assert [c["start_char"] for c in json_chunks] == [0, 800, 1600, 2400]
        assert [c["end_char"] for c in json_chunks] == [1000, 1800, 2500, 2500]
        for chunk in json_chunks:
            assert chunk["text"] == json_text[chunk["start_char"] : chunk["end_char"]]

        # Verify TXT, Markdown, and PDF chunks remain isolated per doc_id
        c_txt = client.get(f"/documents/{txt_id}/chunks")
        assert c_txt.status_code == 200
        assert c_txt.json() == [
            {
                "chunk_index": 0,
                "text": txt_text,
                "start_char": 0,
                "end_char": len(txt_text),
            }
        ]

        c_md = client.get(f"/documents/{md_id}/chunks")
        assert c_md.status_code == 200
        assert c_md.json()[0]["text"] == md_text

        c_pdf = client.get(f"/documents/{pdf_id}/chunks")
        assert c_pdf.status_code == 200
        expected_pdf_text = "PDF Page 1 text.\n\nPDF Page 2 text."
        assert c_pdf.json() == [
            {
                "chunk_index": 0,
                "text": expected_pdf_text,
                "start_char": 0,
                "end_char": len(expected_pdf_text),
            }
        ]


def test_empty_json_document_returns_empty_chunk_list_and_unknown_returns_404(
    isolated_db: Path,
) -> None:
    with TestClient(app) as client:
        r_empty = client.post("/documents", json={"title": "Empty", "text": ""})
        assert r_empty.status_code == 201
        empty_id = r_empty.json()["doc_id"]

        r_chunks = client.get(f"/documents/{empty_id}/chunks")
        assert r_chunks.status_code == 200
        assert r_chunks.json() == []

        r_missing = client.get("/documents/nonexistent-doc-id/chunks")
        assert r_missing.status_code == 404


def test_rejected_uploads_create_neither_documents_nor_chunks(
    isolated_db: Path,
) -> None:
    blank_pdf = _build_pdf_bytes([""])
    encrypted_pdf = _build_pdf_bytes(["Secret"], password="pw")

    with TestClient(app) as client:
        assert client.post(
            "/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("image.jpg", b"not-an-image", "image/jpeg")},
        ).status_code == 415
        assert client.post(
            "/documents/upload",
            files={"file": ("bad_utf8.txt", b"\xff\xfe\x80", "text/plain")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("blank.pdf", blank_pdf, "application/pdf")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("enc.pdf", encrypted_pdf, "application/pdf")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("bad.pdf", b"%PDF-1.4 corrupt", "application/pdf")},
        ).status_code == 400
        assert client.post(
            "/documents/upload",
            files={"file": ("big.txt", b"X" * (5 * 1024 * 1024 + 1), "text/plain")},
        ).status_code == 413

        assert client.get("/documents").json() == []

    with closing(sqlite3.connect(isolated_db)) as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert doc_count == 0
        assert chunk_count == 0
```

---

## 7. Updated Dependencies

### `requirements.txt` (unchanged runtime)

```text
fastapi==0.166.0
uvicorn==0.56.0
python-multipart==0.0.34
pypdf==7.3.1
```

### `requirements-dev.txt` (new)

```text
-r requirements.txt
pytest==9.2.0
httpx==0.29.0
```

---

## 8. SQLite `chunks` Table Schema

```sql
CREATE TABLE IF NOT EXISTS chunks (
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    PRIMARY KEY (doc_id, chunk_index),
    FOREIGN KEY (doc_id) REFERENCES documents (id)
)
```

With foreign keys enabled per connection via:

```sql
PRAGMA foreign_keys = ON;
```

---

## 9. SQL Queries and Transaction Behavior

- **Connection setup (`_get_connection`)**: Opens a fresh `sqlite3.connect(resolved_path, timeout=5.0)`, sets `row_factory = sqlite3.Row`, executes `PRAGMA foreign_keys = ON;`, wraps operations in `with conn:` for atomic commit/rollback, and closes `conn.close()` inside `finally:`.
- **Schema & Backfill (`init_db`)**:
  - Creates `documents` and `chunks` tables idempotently.
  - Queries unchunked pre-existing documents (`WHERE d.text != '' AND NOT EXISTS (SELECT 1 FROM chunks AS c WHERE c.doc_id = d.id)`) and batch-inserts their chunks using `conn.executemany(...)`.
- **Atomic Document + Chunk Save (`save_document`)**:
  - Inserts into `documents` and batch-inserts chunks (`conn.executemany("INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char) VALUES (?, ?, ?, ?, ?)", ...)`) inside the same `with conn:` transaction. Any failure during chunk insertion rolls back the `documents` row completely.
- **Chunk Retrieval (`get_document_chunks`)**:
  - `SELECT chunk_index, text, start_char, end_char FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC`.

---

## 10. Terminal Commands Executed

```powershell
git branch --show-current
git rev-parse HEAD
git ls-remote origin
git status
Invoke-RestMethod -Uri 'https://api.github.com/repos/SivaChandraGanesh/DocumentAssistant/pulls/1'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/services/embeddings/chunking.py'
.\.venv\Scripts\python.exe -m pip install pytest httpx
.\.venv\Scripts\python.exe -m pip show pytest httpx
.\.venv\Scripts\python.exe -m pytest -v               # initial TDD collection failure
.\.venv\Scripts\python.exe -m pytest tests/test_chunking.py -v
.\.venv\Scripts\python.exe -m pytest -v               # 19 passed
.\.venv\Scripts\python.exe <scratch>\test_cp4_live.py # live Uvicorn + restart + regressions
.\.venv\Scripts\pytest.exe -v                         # 19 passed via pytest CLI
```

---

## 11. Initial Test Failure Evidence (TDD)

Running `.\.venv\Scripts\python.exe -m pytest -v` after writing `tests/test_chunking.py` and before creating `chunking.py`:

```text
collecting ... collected 0 items / 1 error
tests\test_chunking.py:5: in <module>
    from chunking import chunk_text
E   ModuleNotFoundError: No module named 'chunking'
!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
============================== 1 error in 0.46s ===============================
```

---

## 12. Final Pytest Output and Test Counts

- **Unit tests (`tests/test_chunking.py`)**: `12 passed`
- **Integration tests (`tests/test_integration.py`)**: `7 passed`
- **Total**: **`19 passed in 1.92s`** (via `.\.venv\Scripts\pytest.exe -v`) and **`19 passed in 2.08s`** (via `.\.venv\Scripts\python.exe -m pytest -v`)

---

## 13. Actual Live API Test Results

Executed against live Uvicorn (`http://127.0.0.1:8000`) using an isolated temporary SQLite DB (`DOCUMENT_ASSISTANT_DB_PATH`):

- Uploaded 2,500-char `doc_2500.txt` -> `201 Created` (`{"doc_id":"fbccf9d518b046ff8dffcfebd5e0c98f","character_count":2500}`).
- `GET /documents/fbccf9d518b046ff8dffcfebd5e0c98f/chunks` -> `200 OK`, returned 4 chunks matching exact slices and 200-char / 100-char overlaps.
- Created isolated second JSON doc (`"Short JSON text."`) -> `201 Created`; `GET /documents/{doc_id}/chunks` -> `200 OK` returning only its 1 chunk (`start_char=0, end_char=16`).
- Verified `/docs` (`200`) and `/openapi.json` (`200`) include `/documents/{doc_id}/chunks`.

---

## 14. Exact Chunk Indices, Start Positions, and End Positions (2,500-Char Example)

Verified in both Pytest (`test_2500_character_document_explicit_positions_and_overlaps`) and live Uvicorn (`doc_2500.txt`):

| `chunk_index` | `start_char` | `end_char` | Length (`len(text)`) | Overlap with Preceding Chunk |
|---|---|---|---|---|
| `0` | `0` | `1000` | `1000` | — |
| `1` | `800` | `1800` | `1000` | `200` chars (`800..1000`) |
| `2` | `1600` | `2500` | `900` | `200` chars (`1600..1800`) |
| `3` | `2400` | `2500` | `100` | `100` chars (`2400..2500`, full chunk) |

---

## 15. Existing Document Backfill and Duplicate Prevention Results

- Simulated a pre-Checkpoint-4 database containing `legacy-doc-001` (`2,500` chars, `created_at="2026-12-08T10:00:00+00:00"`) with no `chunks` table.
- Calling `db.init_db()` created `chunks` and backfilled `4` chunks (`[0, 800, 1600, 2400]`) while preserving `legacy-doc-001`'s exact `doc_id`, `title`, `text`, and `created_at`.
- Calling `db.init_db()` a second time preserved `len(chunks) == 4` with zero duplicates.

---

## 16. Restart Persistence Evidence

1. Stopped live Uvicorn server #1 (`proc1.terminate(); proc1.wait()`) after storing 5 documents (including `doc_2500.txt` and `Second Isolated Doc`).
2. Restarted Uvicorn server #2 against the same temporary SQLite DB (`live_cp4.db`).
3. `GET /documents/fbccf9d518b046ff8dffcfebd5e0c98f/chunks` returned `200 OK` with all `4` identical chunks, and `GET /documents/{json_doc_id}` returned `200 OK` with `"Short JSON text."`.

---

## 17. Regression Test Results

All live regression checks passed alongside Checkpoint 4 tests:

- `GET /health` -> `200 OK`
- `POST /documents/upload` (`.md`, `.pdf`, exact `5 MB`) -> `201 Created`
- `empty.txt` -> `400`, `bad.jpg` -> `415`, `over_5mb.txt` -> `413`, `bad_utf8.txt` -> `400`, `blank.pdf` -> `400`, `bad.pdf` -> `400`
- `GET /documents/nonexistent` -> `404`, `GET /documents/nonexistent/chunks` -> `404`
- `GET /documents` -> `200 OK` (`5` records)
- In Pytest (`test_rejected_uploads_create_neither_documents_nor_chunks`), all 7 rejected upload cases resulted in `0` rows in both `documents` and `chunks`.

---

## 18. Errors Encountered and Fixes

- **`pytest` CLI import path issue**: Invoking `.\.venv\Scripts\pytest.exe -v` initially failed collection with `ModuleNotFoundError: No module named 'chunking'` (unlike `python -m pytest`). Added `pytest.ini` (`pythonpath = .`) so both `pytest` and `python -m pytest` pass (`19 passed`).
- **Starlette deprecation warning**: `TestClient` emitted `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` (non-blocking; `httpx==0.29.0` works cleanly).

---

## 19. Known Limitations and Acceptance Checklist

### Known Limitations

- Embeddings, vector similarity search, semantic retrieval, and LLM question answering are not implemented yet (scheduled for Checkpoint 5).
- Fixed-size character chunking can split mid-sentence; scanned/encrypted PDFs remain unsupported.

### Acceptance Checklist

- [x] `pytest==9.2.0` and `httpx==0.29.0` installed and recorded in `requirements-dev.txt`
- [x] `tests/test_chunking.py` written first and initial failure recorded before implementing `chunking.py`
- [x] `chunking.py` implemented independently of FastAPI/SQLite with exact offsets and validation
- [x] `db.py` updated with `PRAGMA foreign_keys = ON`, `chunks` table, atomic `save_document()`, `get_document_chunks()`, and idempotent backfill in `init_db()`
- [x] `main.py` updated to chunk JSON/uploaded docs automatically and serve `GET /documents/{doc_id}/chunks`
- [x] `tests/test_integration.py` created covering all DB, backfill, atomic rollback, FK, endpoint, and rejection requirements
- [x] All `19` Pytest tests and live Uvicorn + restart + regression checks passed
- [x] `README.md`, `notes/checkpoint-04.md`, and `reports/checkpoint-04-dec-09.md` written
