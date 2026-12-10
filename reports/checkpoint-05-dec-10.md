# Checkpoint 5 Completion Report (December 10)

## 1. Implementation Summary

Checkpoint 5 completes the December 6–10 **DocumentAssistant** scope by adding local CPU text embeddings, SQLite embedding persistence and safe schema migration, vectorized NumPy cosine similarity, semantic chunk search, and comprehensive unit/integration/real-model tests:

- Installed CPU PyTorch (`torch==2.15.0+cpu`), `sentence-transformers==6.3.0`, and `numpy==2.4.6` in `.venv`, and updated `requirements.txt` without altering existing runtime versions.
- Downloaded and verified the actual `sentence-transformers/all-MiniLM-L6-v2` model on CPU (384-dimensional normalized embeddings, max sequence length `256`).
- Created `embeddings.py` with thread-safe lazy model caching, batch inference (`batch_size=32`), dimension/finiteness validation, and `EmbeddingError`.
- Extended `db.py` with idempotent `ALTER TABLE chunks ADD COLUMN` migration for `embedding` (JSON-serialized float list) and `embedding_model`, model/dimension validation, missing-embedding backfill outside open write locks, atomic document + chunk + embedding inserts, and indexed chunk retrieval.
- Created `search.py` implementing NumPy `cosine_similarity(a, b)` and vectorized `search(question, k=3)` with deterministic tie-breaking (`(-score, doc_id, chunk_index)`).
- Updated `main.py` to generate embeddings in batches during `POST /documents` and `POST /documents/upload` (without blocking async upload handling and rolling back/aborting on `EmbeddingError`), and added `POST /search` with Pydantic `SearchRequest` (`question` non-blank, `1 <= k <= 100`, default `3`).
- Created `tests/test_embeddings.py` and `tests/test_search.py`, extended `tests/test_integration.py` (all 32 Pytest tests passing using controlled mocks for speed), and executed separate live Uvicorn real-model semantic search, backfill, and restart persistence verification.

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
│   ├── checkpoint-04.md
│   └── checkpoint-05.md
├── reports/
│   ├── checkpoint-01-dec-06.md
│   ├── checkpoint-02-dec-07.md
│   ├── checkpoint-03-dec-08.md
│   ├── checkpoint-04-dec-09.md
│   └── checkpoint-05-dec-10.md
├── tests/
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_integration.py
│   └── test_search.py
├── .gitignore
├── chunking.py
├── db.py
├── embeddings.py
├── extract.py
├── main.py
├── pytest.ini
├── README.md
├── requirements-dev.txt
├── requirements.txt
└── search.py
```

---

## 3. New and Modified Files

| File | Action | Purpose |
|---|---|---|
| `embeddings.py` | Created | Lazy CPU `all-MiniLM-L6-v2` loader, batch inference (`embed_texts`), normalization & finiteness checks, `EmbeddingError` |
| `search.py` | Created | NumPy `cosine_similarity(a, b)` and vectorized `search(question, k=3)` with deterministic tie-breaking |
| `db.py` | Modified | Added `embedding`/`embedding_model` columns, safe migration, batched backfill outside transactions, atomic saves, and `get_indexed_chunks()` |
| `main.py` | Modified | Integrated batch embedding generation into `POST /documents` and `POST /documents/upload`, added `SearchRequest` and `POST /search` |
| `requirements.txt` | Modified | Added `sentence-transformers==6.3.0` and `numpy==2.4.6` |
| `tests/test_embeddings.py` | Created | Unit tests for `embed_texts()`, model reuse, ordering, validation, and error handling (mocked model) |
| `tests/test_search.py` | Created | Unit tests for NumPy `cosine_similarity()` (real math) and `search()` ranking, `top-k`, tie-breaking, and incompatible model check |
| `tests/test_integration.py` | Modified | Extended with Checkpoint 4->5 schema migration, embedding backfill, atomic failure prevention, `POST /search`, and `422` validation tests |
| `README.md` | Modified | Documented full architecture, embedding setup, `POST /search`, brute-force search & truncation limitations |
| `notes/checkpoint-05.md` | Created | Study notes for embeddings, vector math, cosine similarity, batching, caching, JSON serialization, and limitations |
| `reports/checkpoint-05-dec-10.md` | Created | This Checkpoint 5 completion report and cumulative summary |

---

## 4. Complete `embeddings.py`

```python
"""Local CPU text embedding module using Sentence Transformers (Checkpoint 5).

Lazily loads and reuses `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional
normalized vectors).

Model truncation note:
`all-MiniLM-L6-v2` accepts up to 256 wordpiece tokens per chunk; tokens beyond
that limit are truncated by the model's tokenizer. Our fixed character chunker
(default 1,000 characters, 200 overlap) stays close to this window without
altering character-offset chunking.
"""

import threading

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 32

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


class EmbeddingError(Exception):
    """Raised when loading the embedding model or generating embeddings fails."""


def get_model() -> SentenceTransformer:
    """Lazily load and cache the SentenceTransformer model for CPU inference."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    _model = SentenceTransformer(MODEL_NAME, device="cpu")
                except Exception as exc:
                    raise EmbeddingError(
                        f"Failed to load embedding model '{MODEL_NAME}'."
                    ) from exc
    return _model


def embed_texts(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Generate normalized embeddings for a list of texts in batches.

    Args:
        texts: Non-empty or empty list of strings to embed.
        batch_size: Number of texts encoded per batch.

    Returns:
        List of float lists, one 384-dimensional embedding per input string,
        preserving input order. Returns [] when texts is empty.

    Raises:
        ValueError: If batch_size <= 0 or inputs are not strings.
        EmbeddingError: If model loading, encoding, or vector validation fails.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if not isinstance(texts, list) or not all(isinstance(item, str) for item in texts):
        raise ValueError("texts must be a list of strings.")
    if not texts:
        return []

    model = get_model()

    try:
        raw_embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError("Failed to generate text embeddings.") from exc

    arr = np.asarray(raw_embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] != EMBEDDING_DIMENSION:
        raise EmbeddingError(
            f"Unexpected embedding shape {arr.shape}; expected ({len(texts)}, {EMBEDDING_DIMENSION})."
        )
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("Generated embeddings contain non-finite numerical values.")

    return [[float(value) for value in row] for row in arr.tolist()]
```

---

## 5. Complete `search.py`

```python
"""Semantic vector similarity and brute-force chunk search (Checkpoint 5).

Computes exact cosine similarity with NumPy against stored chunk embeddings
persisted in SQLite. Intended for lightweight local retrieval without an
external vector database.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

import db
import embeddings

DEFAULT_TOP_K = 3
MAX_SEARCH_K = 100


def cosine_similarity(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity: dot(a, b) / (norm(a) * norm(b)).

    Args:
        a: First 1-D non-empty numerical vector.
        b: Second 1-D non-empty numerical vector of matching length.

    Returns:
        Cosine similarity scalar clamped to [-1.0, 1.0].

    Raises:
        ValueError: For empty vectors, dimension mismatches, zero-norm vectors,
            or non-finite (NaN/Inf) entries.
    """
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)

    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError("Cosine similarity expects 1-D vectors.")
    if vec_a.size == 0 or vec_b.size == 0:
        raise ValueError("Cosine similarity cannot be computed for empty vectors.")
    if vec_a.shape != vec_b.shape:
        raise ValueError(
            f"Vector dimension mismatch: {vec_a.shape[0]} vs {vec_b.shape[0]}."
        )
    if not (np.all(np.isfinite(vec_a)) and np.all(np.isfinite(vec_b))):
        raise ValueError("Vectors must contain only finite numerical values.")

    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero-norm vectors.")

    similarity = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, similarity))


def search(
    question: str,
    k: int = DEFAULT_TOP_K,
    db_path: Path | str | None = None,
) -> list[dict[str, str | int | float]]:
    """Search stored document chunks semantically by cosine similarity.

    Args:
        question: Non-empty natural language search query.
        k: Maximum number of top-ranked chunks to return (1 <= k <= 100).
        db_path: Optional SQLite path override for isolated testing.

    Returns:
        Top-k chunk dictionaries ranked by descending score (with deterministic
        tie-breaking by doc_id and chunk_index).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Search question must not be empty or whitespace.")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k > MAX_SEARCH_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_SEARCH_K}.")

    indexed_chunks = db.get_indexed_chunks(
        expected_model=embeddings.MODEL_NAME,
        expected_dim=embeddings.EMBEDDING_DIMENSION,
        db_path=db_path,
    )
    if not indexed_chunks:
        return []

    query_vectors = embeddings.embed_texts([question])
    query_vec = np.asarray(query_vectors[0], dtype=np.float64)
    if query_vec.ndim != 1 or query_vec.size == 0 or not np.all(np.isfinite(query_vec)):
        raise ValueError("Query embedding is invalid or contains non-finite values.")

    query_norm = float(np.linalg.norm(query_vec))
    if query_norm == 0.0:
        raise ValueError("Query embedding has zero norm.")

    matrix = np.asarray([item["embedding"] for item in indexed_chunks], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != query_vec.shape[0]:
        raise ValueError("Stored embedding dimensions do not match query embedding.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Stored embeddings contain non-finite numerical values.")

    stored_norms = np.linalg.norm(matrix, axis=1)
    if np.any(stored_norms == 0.0):
        raise ValueError("Stored embeddings contain a zero-norm vector.")

    raw_scores = (matrix @ query_vec) / (stored_norms * query_norm)
    scores = np.clip(raw_scores, -1.0, 1.0)

    ranked_results: list[dict[str, str | int | float]] = []
    for item, score in zip(indexed_chunks, scores.tolist()):
        ranked_results.append(
            {
                "doc_id": str(item["doc_id"]),
                "title": str(item["title"]),
                "chunk_index": int(item["chunk_index"]),
                "text": str(item["text"]),
                "start_char": int(item["start_char"]),
                "end_char": int(item["end_char"]),
                "score": float(score),
            }
        )

    ranked_results.sort(
        key=lambda result: (
            -float(result["score"]),
            str(result["doc_id"]),
            int(result["chunk_index"]),
        )
    )
    return ranked_results[:k]
```

---

## 6. Complete Updated `main.py` and `db.py`

### `main.py`

```python
"""DocumentAssistant FastAPI application (Checkpoint 5).

Provides a SQLite-backed API for checking service health, creating documents
from JSON payloads, uploading validated .txt, .md, and .pdf files, chunking
and embedding document text automatically, listing metadata, retrieving
documents or chunks, and running semantic vector search.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from chunking import chunk_text
import db
import embeddings
from extract import PDFExtractionError, UnsupportedFileType, extract_text
import search

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite storage and backfill missing chunks/embeddings."""
    db.init_db()
    yield


app = FastAPI(title="DocumentAssistant", lifespan=lifespan)


class DocumentIn(BaseModel):
    """Request payload schema for creating a new document via JSON."""

    title: str
    text: str


class SearchRequest(BaseModel):
    """Request payload schema for semantic search over indexed chunks."""

    question: str
    k: int = Field(default=search.DEFAULT_TOP_K, ge=1, le=search.MAX_SEARCH_K)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        if not value.strip():
            raise ValueError("Question must not be empty or whitespace.")
        return value


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def create_document(document: DocumentIn) -> dict[str, str]:
    """Persist a JSON document, its chunks, and embeddings atomically."""
    doc_id = uuid4().hex
    chunks = chunk_text(document.text)
    try:
        chunk_vectors = (
            embeddings.embed_texts([str(chunk["text"]) for chunk in chunks])
            if chunks
            else []
        )
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    db.save_document(
        doc_id=doc_id,
        title=document.title,
        text=document.text,
        filename=None,
        chunks=chunks,
        chunk_embeddings=chunk_vectors,
        embedding_model=embeddings.MODEL_NAME,
    )
    return {"doc_id": doc_id}


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Validate, extract text, chunk, embed, and store an uploaded document."""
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
    try:
        chunk_vectors = (
            await run_in_threadpool(
                embeddings.embed_texts,
                [str(chunk["text"]) for chunk in chunks],
            )
            if chunks
            else []
        )
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    await run_in_threadpool(
        db.save_document,
        doc_id=doc_id,
        title=safe_filename,
        text=text,
        filename=safe_filename,
        chunks=chunks,
        chunk_embeddings=chunk_vectors,
        embedding_model=embeddings.MODEL_NAME,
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


@app.post("/search")
def search_documents(
    payload: SearchRequest,
) -> dict[str, list[dict[str, str | int | float]]]:
    """Search stored document chunks semantically by cosine similarity."""
    try:
        results = search.search(question=payload.question, k=payload.k)
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Semantic search failed due to an internal indexing error.",
        ) from exc
    return {"results": results}
```

### `db.py`

```python
"""SQLite persistence layer for DocumentAssistant (Checkpoint 5).

Uses Python's built-in sqlite3 module with explicit parameterized SQL queries,
foreign key enforcement, JSON-serialized embedding vectors, atomic transactions,
and per-call connections so handles are never shared across threads.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3

from chunking import chunk_text
import embeddings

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


def _validate_and_serialize_embedding(
    vector: Sequence[float],
    expected_dim: int = embeddings.EMBEDDING_DIMENSION,
) -> str:
    """Validate embedding dimension and finiteness, then serialize to JSON."""
    values = [float(item) for item in vector]
    if len(values) != expected_dim:
        raise ValueError(
            f"Invalid embedding dimension {len(values)}; expected {expected_dim}."
        )
    if not all(math.isfinite(val) for val in values):
        raise ValueError("Embedding contains non-finite values.")
    return json.dumps(values)


def _deserialize_and_validate_embedding(
    raw_json: str,
    model_name: str | None,
    expected_model: str = embeddings.MODEL_NAME,
    expected_dim: int = embeddings.EMBEDDING_DIMENSION,
) -> list[float]:
    """Parse a JSON embedding vector and verify model and dimension consistency."""
    if model_name != expected_model:
        raise ValueError(
            f"Incompatible embedding model '{model_name}'; expected '{expected_model}'."
        )
    parsed = json.loads(raw_json)
    if not isinstance(parsed, list):
        raise ValueError("Stored embedding must be a JSON list.")
    values = [float(item) for item in parsed]
    if len(values) != expected_dim:
        raise ValueError(
            f"Stored embedding dimension {len(values)} does not match expected {expected_dim}."
        )
    if not all(math.isfinite(val) for val in values):
        raise ValueError("Stored embedding contains non-finite numerical values.")
    return values


def get_chunks_missing_embeddings(
    db_path: Path | str | None = None,
) -> list[dict[str, str | int]]:
    """Return existing chunks whose embedding or embedding_model is missing."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT doc_id, chunk_index, text
            FROM chunks
            WHERE embedding IS NULL
               OR TRIM(embedding) = ''
               OR embedding_model IS NULL
               OR TRIM(embedding_model) = ''
            ORDER BY doc_id ASC, chunk_index ASC
            """
        ).fetchall()

    return [
        {
            "doc_id": row["doc_id"],
            "chunk_index": row["chunk_index"],
            "text": row["text"],
        }
        for row in rows
    ]


def save_chunk_embeddings(
    records: Sequence[tuple[str, int, Sequence[float]]],
    embedding_model: str = embeddings.MODEL_NAME,
    db_path: Path | str | None = None,
) -> None:
    """Persist serialized embeddings for existing chunks in a short transaction."""
    if not records:
        return

    rows_to_update = [
        (
            _validate_and_serialize_embedding(vector),
            embedding_model,
            doc_id,
            chunk_index,
        )
        for doc_id, chunk_index, vector in records
    ]

    with _get_connection(db_path) as conn:
        conn.executemany(
            """
            UPDATE chunks
            SET embedding = ?, embedding_model = ?
            WHERE doc_id = ? AND chunk_index = ?
            """,
            rows_to_update,
        )


def init_db(db_path: Path | str | None = None) -> None:
    """Create/migrate schema safely, backfill missing chunks, and backfill embeddings."""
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
                embedding TEXT,
                embedding_model TEXT,
                PRIMARY KEY (doc_id, chunk_index),
                FOREIGN KEY (doc_id) REFERENCES documents (id)
            )
            """
        )

        # Safe non-destructive schema migration for Checkpoint 4 databases.
        existing_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
        if "embedding" not in existing_columns:
            conn.execute("ALTER TABLE chunks ADD COLUMN embedding TEXT")
        if "embedding_model" not in existing_columns:
            conn.execute("ALTER TABLE chunks ADD COLUMN embedding_model TEXT")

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

    # Read missing embeddings outside any open write transaction, run model inference
    # in batches without holding DB locks, then commit each batch briefly.
    missing_chunks = get_chunks_missing_embeddings(db_path=resolved_path)
    if not missing_chunks:
        return

    batch_size = embeddings.DEFAULT_BATCH_SIZE
    for start in range(0, len(missing_chunks), batch_size):
        batch = missing_chunks[start : start + batch_size]
        vectors = embeddings.embed_texts([str(item["text"]) for item in batch])
        if len(vectors) != len(batch):
            raise RuntimeError("Mismatch between missing chunk count and generated embeddings.")
        updates = [
            (str(item["doc_id"]), int(item["chunk_index"]), vector)
            for item, vector in zip(batch, vectors)
        ]
        save_chunk_embeddings(
            records=updates,
            embedding_model=embeddings.MODEL_NAME,
            db_path=resolved_path,
        )


def save_document(
    doc_id: str,
    title: str,
    text: str,
    filename: str | None = None,
    created_at: str | None = None,
    db_path: Path | str | None = None,
    chunks: Sequence[Mapping[str, object]] | None = None,
    chunk_embeddings: Sequence[Sequence[float]] | None = None,
    embedding_model: str = embeddings.MODEL_NAME,
) -> dict[str, str | None]:
    """Insert a document, its chunks, and optional embeddings atomically."""
    timestamp = created_at or _utc_now_iso()
    chunks_to_save = chunk_text(text) if chunks is None else chunks

    if chunk_embeddings is not None:
        if len(chunk_embeddings) != len(chunks_to_save):
            raise ValueError(
                "Number of chunk embeddings must match the number of chunks."
            )
        serialized_vectors = [
            _validate_and_serialize_embedding(vector) for vector in chunk_embeddings
        ]
        model_for_rows: str | None = embedding_model
    else:
        serialized_vectors = [None] * len(chunks_to_save)
        model_for_rows = None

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
                INSERT INTO chunks (
                    doc_id, chunk_index, text, start_char, end_char, embedding, embedding_model
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        chunk["chunk_index"],
                        chunk["text"],
                        chunk["start_char"],
                        chunk["end_char"],
                        vec_json,
                        model_for_rows if vec_json is not None else None,
                    )
                    for chunk, vec_json in zip(chunks_to_save, serialized_vectors)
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


def get_indexed_chunks(
    expected_model: str = embeddings.MODEL_NAME,
    expected_dim: int = embeddings.EMBEDDING_DIMENSION,
    db_path: Path | str | None = None,
) -> list[dict[str, object]]:
    """Return stored chunks with validated embedding vectors and document titles."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.doc_id,
                d.title,
                c.chunk_index,
                c.text,
                c.start_char,
                c.end_char,
                c.embedding,
                c.embedding_model
            FROM chunks AS c
            INNER JOIN documents AS d ON d.id = c.doc_id
            WHERE c.embedding IS NOT NULL
            ORDER BY c.doc_id ASC, c.chunk_index ASC
            """
        ).fetchall()

    indexed: list[dict[str, object]] = []
    for row in rows:
        vector = _deserialize_and_validate_embedding(
            raw_json=str(row["embedding"]),
            model_name=row["embedding_model"],
            expected_model=expected_model,
            expected_dim=expected_dim,
        )
        indexed.append(
            {
                "doc_id": row["doc_id"],
                "title": row["title"],
                "chunk_index": row["chunk_index"],
                "text": row["text"],
                "start_char": row["start_char"],
                "end_char": row["end_char"],
                "embedding": vector,
            }
        )

    return indexed
```

---

## 7. Automated Test Files

All automated test files are committed in `tests/`:

- `tests/test_chunking.py` (12 unit tests — unchanged from Checkpoint 4)
- `tests/test_embeddings.py` (3 unit tests — controlled mock `SentenceTransformer`)
- `tests/test_search.py` (10 unit tests — real NumPy `cosine_similarity` math + mocked `search()` ranking/tie-breaking/validation)
- `tests/test_integration.py` (7 integration tests — isolated SQLite DB + `TestClient` + controlled mock embeddings)

Full file contents can be displayed on request from the repository paths above.

---

## 8. Updated Runtime and Development Dependencies

### `requirements.txt`

```text
fastapi==0.166.0
uvicorn==0.56.0
python-multipart==0.0.34
pypdf==7.3.1
sentence-transformers==6.3.0
numpy==2.4.6
```

(Installed with `torch==2.15.0+cpu` in `.venv` for CPU inference.)

### `requirements-dev.txt`

```text
-r requirements.txt
pytest==9.2.0
httpx==0.29.0
```

---

## 9. SQLite Schema Migration Details

- On startup (`init_db()`), existing `chunks` tables are inspected via `PRAGMA table_info(chunks)`.
- If absent, `ALTER TABLE chunks ADD COLUMN embedding TEXT` and `ALTER TABLE chunks ADD COLUMN embedding_model TEXT` are applied non-destructively, preserving all existing `documents` and `chunks` rows.
- `embedding` stores a JSON-serialized float array (`json.dumps`), never Python `pickle`.
- `embedding_model` stores `"sentence-transformers/all-MiniLM-L6-v2"`.

---

## 10. Actual Embedding Model Name and Dimension

- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (CPU device)
- **Embedding Dimension**: `384`
- **Normalized Output**: L2 norm verified at `1.0` (`round(float(np.linalg.norm(vecs[0])), 6) == 1.0`)
- **Tokenizer Max Sequence Length**: `256` tokens

---

## 11. Model Download and Loading Results

Running `embeddings.embed_texts(['Machine learning learns patterns from data.', 'Saturn has rings.'])`:

```text
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 1097.47it/s]
model: sentence-transformers/all-MiniLM-L6-v2
count: 2 dim: 384 norm0: 1.0
max_seq_length: 256
```

Model weights were cached outside the Git repository under `C:\Users\manna\.cache\huggingface\hub`.

---

## 12. Terminal Commands Executed

```powershell
git branch --show-current
git rev-parse HEAD
git ls-remote origin
git status
Invoke-RestMethod -Uri 'https://api.github.com/repos/SivaChandraGanesh/DocumentAssistant/pulls/1'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/services/embeddings/embeddings.py'
.\.venv\Scripts\python.exe -m pytest -v                  # baseline: 19 passed
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install sentence-transformers numpy
.\.venv\Scripts\python.exe -m pytest -v                  # 32 passed (83.83s cold .pyc compile)
.\.venv\Scripts\python.exe -c "import numpy as np, embeddings; ..."
.\.venv\Scripts\python.exe <scratch>\test_cp5_real_model.py
.\.venv\Scripts\pytest.exe -v                            # final: 32 passed in 20.61s
```

---

## 13. Actual Cosine Similarity Test Results

Verified with real NumPy math in `tests/test_search.py`:

- Identical vectors `[1, 2, 3]` and `[1, 2, 3]` -> `1.0` (`pytest.approx(1.0)`)
- Orthogonal vectors `[1, 0, 0]` and `[0, 1, 0]` -> `0.0` (`pytest.approx(0.0)`)
- Opposite vectors `[1, 0]` and `[-1, 0]` -> `-1.0` (`pytest.approx(-1.0)`)
- Dimension mismatch (`[1, 2]` vs `[1, 2, 3]`), empty vectors (`[]`), zero-norm (`[0, 0, 0]`), `NaN`, `Inf`, and 2D array inputs -> all raised `ValueError`.

---

## 14. Actual Real-Model Semantic Search Results (Both Topics)

Executed against live Uvicorn (`http://127.0.0.1:8000`) with `sentence-transformers/all-MiniLM-L6-v2` on an isolated temporary SQLite database:

- Uploaded `machine_learning.txt` (`1,204` chars -> 2 chunks, `doc_id = 02260d9a842e4e9488117a74369b55f7`, HTTP `201`)
- Uploaded `solar_system.txt` (`1,082` chars -> 2 chunks, `doc_id = d7a2da1d501046139b8eecfa5c732021`, HTTP `201`)
- Empty index search prior to uploads -> HTTP `200`, `{"results":[]}`
- OpenAPI paths verified -> `['/documents', '/documents/upload', '/documents/{doc_id}', '/documents/{doc_id}/chunks', '/health', '/search']`
- Search validation -> `{"question": "   ", "k": 3}` -> HTTP `422`; `{"question": "valid", "k": 0}` -> HTTP `422`

### Query 1 (Default `k=3`): `"How do computers learn patterns from training data?"` -> HTTP `200`

| Rank | `doc_id` | `title` | `chunk_index` | Score | Snippet |
|---|---|---|---|---|---|
| 1 | `02260d9a842e4e9488117a74369b55f7` | `machine_learning.txt` | `0` | `0.523886` | `'Machine learning is a core branch of artificial intelligence where com'` |
| 2 | `02260d9a842e4e9488117a74369b55f7` | `machine_learning.txt` | `1` | `0.467692` | `'ing trains software agents through trial, feedback, and cumulative rew'` |
| 3 | `d7a2da1d501046139b8eecfa5c732021` | `solar_system.txt` | `0` | `0.046623` | `'The solar system consists of the Sun and all celestial objects gravita'` |

### Query 2 (Custom `k=2`): `"Which planet is famous for its rings?"` -> HTTP `200`

| Rank | `doc_id` | `title` | `chunk_index` | Score | Snippet |
|---|---|---|---|---|---|
| 1 | `d7a2da1d501046139b8eecfa5c732021` | `solar_system.txt` | `0` | `0.622286` | `'The solar system consists of the Sun and all celestial objects gravita'` |
| 2 | `d7a2da1d501046139b8eecfa5c732021` | `solar_system.txt` | `1` | `0.456954` | `'particles and rocky dust orbiting its equator.\n\nSpacecraft missions su'` |

---

## 15. Actual Similarity Scores Summary

- Query 1 (`machine_learning.txt` vs `solar_system.txt`): `0.523886` > `0.467692` > `0.046623`
- Query 2 (`solar_system.txt` chunks): `0.622286` > `0.456954`
- Legacy Backfill Query 3 (`"Where do coral reefs live in the ocean?"`): `0.666729` (`Legacy Ocean Guide`)

---

## 16. Embedding Backfill Results

- **Mocked Pytest migration/backfill (`test_legacy_checkpoint4_migration_and_backfill_without_duplicates_or_regen`)**: Migrated a Checkpoint 4 schema without `embedding`/`embedding_model` columns, chunked an unchunked document, backfilled both rows (`embed_calls == 2`), verified `0` extra `embed_calls` on repeated `init_db()`, and searched the backfilled doc successfully.
- **Live real-model backfill**: Inserted `legacy-ocean-doc` (`"Legacy Ocean Guide"`, `embedding=NULL, embedding_model=NULL`) between server restarts. On server #2 startup, `db.init_db()` generated its real `all-MiniLM-L6-v2` vector, and `POST /search` for `"Where do coral reefs live in the ocean?"` (`k=1`) ranked `legacy-ocean-doc` first with score `0.666729`.

---

## 17. Restart Persistence Results

1. Stopped Uvicorn server #1 cleanly after uploading `machine_learning.txt` and `solar_system.txt`.
2. Inserted `legacy-ocean-doc` without embeddings into `live_cp5.db`, then started Uvicorn server #2 against `live_cp5.db`.
3. Verified `GET /documents/{doc_id}` returned `200` for both uploaded docs, and repeated searches returned identical top results and scores (`0.523886` for Q1 and `0.622286` for Q2).

---

## 18. Complete Pytest Output and Test Count

Executed `.\.venv\Scripts\pytest.exe -v` (32 tests using isolated SQLite DBs and controlled mock embeddings):

```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\manna\OneDrive\Desktop\DocumentAssistant\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\manna\OneDrive\Desktop\DocumentAssistant
configfile: pytest.ini
plugins: anyio-4.16.0
collecting ... collected 32 items

tests/test_chunking.py::test_empty_text_produces_no_chunks PASSED        [  3%]
tests/test_chunking.py::test_text_shorter_than_size_produces_single_chunk PASSED [  6%]
tests/test_chunking.py::test_text_equal_to_size_produces_single_chunk PASSED [  9%]
tests/test_chunking.py::test_2500_character_document_explicit_positions_and_overlaps PASSED [ 12%]
tests/test_chunking.py::test_zero_overlap_produces_contiguous_non_overlapping_chunks PASSED [ 15%]
tests/test_chunking.py::test_unicode_text_preservation_and_character_offsets PASSED [ 18%]
tests/test_chunking.py::test_invalid_chunking_configuration_raises_value_error[0-0] PASSED [ 21%]
tests/test_chunking.py::test_invalid_chunking_configuration_raises_value_error[-10-0] PASSED [ 25%]
tests/test_chunking.py::test_invalid_chunking_configuration_raises_value_error[100--1] PASSED [ 28%]
tests/test_chunking.py::test_invalid_chunking_configuration_raises_value_error[100--50] PASSED [ 31%]
tests/test_chunking.py::test_invalid_chunking_configuration_raises_value_error[100-100] PASSED [ 34%]
tests/test_chunking.py::test_invalid_chunking_configuration_raises_value_error[100-150] PASSED [ 37%]
tests/test_embeddings.py::test_empty_embedding_input_returns_empty_without_loading_model PASSED [ 40%]
tests/test_embeddings.py::test_embed_texts_dimensions_ordering_types_and_model_reuse PASSED [ 43%]
tests/test_embeddings.py::test_embed_texts_validation_and_error_handling PASSED [ 46%]
tests/test_integration.py::test_init_db_creates_documents_and_chunks_tables_with_embedding_columns PASSED [ 50%]
tests/test_integration.py::test_legacy_checkpoint4_migration_and_backfill_without_duplicates_or_regen PASSED [ 53%]
tests/test_integration.py::test_failed_chunk_insertion_rolls_back_new_document PASSED [ 56%]
tests/test_integration.py::test_foreign_key_enforcement_prevents_orphaned_chunks PASSED [ 59%]
tests/test_integration.py::test_json_txt_md_and_pdf_documents_are_chunked_embedded_and_searchable PASSED [ 62%]
tests/test_integration.py::test_failed_embedding_generation_does_not_partially_save_document PASSED [ 65%]
tests/test_integration.py::test_empty_json_document_search_validation_and_rejected_uploads PASSED [ 68%]
tests/test_search.py::test_cosine_similarity_identical_orthogonal_and_opposite PASSED [ 71%]
tests/test_search.py::test_cosine_similarity_rejects_invalid_inputs[a0-b0] PASSED [ 75%]
tests/test_search.py::test_cosine_similarity_rejects_invalid_inputs[a1-b1] PASSED [ 78%]
tests/test_search.py::test_cosine_similarity_rejects_invalid_inputs[a2-b2] PASSED [ 81%]
tests/test_search.py::test_cosine_similarity_rejects_invalid_inputs[a3-b3] PASSED [ 84%]
tests/test_search.py::test_cosine_similarity_rejects_invalid_inputs[a4-b4] PASSED [ 87%]
tests/test_search.py::test_cosine_similarity_rejects_invalid_inputs[a5-b5] PASSED [ 90%]
tests/test_search.py::test_search_empty_index_returns_empty_list PASSED  [ 93%]
tests/test_search.py::test_search_ranking_top_k_and_deterministic_tie_breaking PASSED [ 96%]
tests/test_search.py::test_search_validation_and_incompatible_model_rejection PASSED [100%]

======================== 32 passed in 20.61s =============================
```

---

## 19. Errors Encountered and Fixes

- **First live real-model test document length (< 1,000 chars)**: Initial live test strings (`929` and `800` chars) produced only 1 chunk each (2 chunks total), causing the `len(results) == 3` assertion for default `k=3` to fail. Expanded the live test fixtures to `1,204` and `1,082` characters (4 chunks total) and re-ran cleanly (`exit code 0`).
- **Windows HuggingFace symlink notice**: `huggingface_hub` warned that Developer Mode symlinks are disabled on Windows and fell back to standard file copies in `%USERPROFILE%\.cache\huggingface\hub` (caching and inference work normally).

---

## 20. Known Limitations

- Brute-force cosine similarity scans all indexed chunk embeddings in SQLite (`matrix @ query_vec`), intended as a lightweight initial implementation rather than a large-scale vector database.
- `all-MiniLM-L6-v2` truncates inputs exceeding `256` wordpiece tokens during embedding.
- Scanned (image-only) and encrypted PDFs remain unsupported (no OCR).
- LLM answer generation (`POST /ask`) is intentionally outside Checkpoint 5 scope.

---

## 21. Final Acceptance Checklist

- [x] Verified branch, remote commit, PR #1, reference architecture, and Checkpoint 4 baseline (19 tests)
- [x] Installed CPU PyTorch, `sentence-transformers==6.3.0`, and `numpy==2.4.6`; updated `requirements.txt`
- [x] Downloaded and verified `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalized)
- [x] Implemented `embeddings.py`, `search.py`, updated `db.py` and `main.py`
- [x] Created `tests/test_embeddings.py`, `tests/test_search.py`, and extended `tests/test_integration.py` (32/32 passing)
- [x] Verified live real-model semantic search, empty index, custom `k`, legacy backfill, and restart persistence
- [x] Updated `README.md`, wrote `notes/checkpoint-05.md` and `reports/checkpoint-05-dec-10.md`

---

## Cumulative Technical Completion Summary (Checkpoints 1–5)

| Checkpoint | Date | Key Capabilities Delivered |
|---|---|---|
| **Checkpoint 1** | Dec 6 | Initialized repo, `.venv`, FastAPI app (`GET /health`, `POST /documents`, `GET /documents/{doc_id}`), Swagger UI, and learning notes |
| **Checkpoint 2** | Dec 7 | Added `extract.py` and `POST /documents/upload` with bounded 5 MB async reads, `.txt`/`.md` UTF-8 extraction, safe filenames, and HTTP `400`/`413`/`415`/`422` validation |
| **Checkpoint 3** | Dec 8 | Added `db.py` (`sqlite3`, parameterized SQL, UTC timestamps, CWD-independent `data/documents.db`), FastAPI `lifespan`, `GET /documents`, and `pypdf` multi-page PDF extraction |
| **Checkpoint 4** | Dec 9 | Added TDD `chunking.py` (`size=1000`, `overlap=200`), SQLite `chunks` table with FK & atomic `executemany()`, legacy chunk backfill, `GET /documents/{doc_id}/chunks`, and Pytest unit/integration tests |
| **Checkpoint 5** | Dec 10 | Added `embeddings.py` (`all-MiniLM-L6-v2`, 384-D CPU batching), JSON embedding storage & migration/backfill in `db.py`, NumPy cosine similarity in `search.py`, `POST /search`, 32 Pytest tests, and live real-model verification |
