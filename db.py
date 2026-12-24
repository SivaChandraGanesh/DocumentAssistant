"""SQLite persistence and vector-sync layer for DocumentAssistant (Checkpoint 6).

SQLite remains the authoritative persistent source for documents, chunks,
embeddings, and a durable ``chroma_indexed`` flag so vector index failures
never lose documents and restarts recover missing ChromaDB entries.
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
import vector_store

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


def mark_chunks_indexed(
    records: Sequence[tuple[str, int]],
    db_path: Path | str | None = None,
) -> None:
    """Mark specific chunks as successfully synchronized into ChromaDB."""
    if not records:
        return

    with _get_connection(db_path) as conn:
        conn.executemany(
            """
            UPDATE chunks
            SET chroma_indexed = 1
            WHERE doc_id = ? AND chunk_index = ?
            """,
            list(records),
        )


def count_pending_vector_index(db_path: Path | str | None = None) -> int:
    """Count SQLite chunks that have embeddings but are pending ChromaDB indexing."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS pending_count
            FROM chunks
            WHERE embedding IS NOT NULL
              AND chroma_indexed = 0
            """
        ).fetchone()
    return int(row["pending_count"]) if row is not None else 0


def count_embedded_chunks(db_path: Path | str | None = None) -> int:
    """Count all SQLite chunks that hold a stored embedding vector."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS total_count
            FROM chunks
            WHERE embedding IS NOT NULL
            """
        ).fetchone()
    return int(row["total_count"]) if row is not None else 0


def sync_vector_index(
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    batch_size: int = vector_store.DEFAULT_BATCH_SIZE,
) -> int:
    """Ensure every embedded SQLite chunk exists in ChromaDB and mark indexed.

    Detects both pending chunks (``chroma_indexed = 0``) and chunks missing from
    ChromaDB (e.g., if the ChromaDB storage directory was lost) and upserts them
    in batches using existing SQLite embeddings without regenerating vectors.
    """
    all_embedded = get_indexed_chunks(db_path=db_path)
    if not all_embedded:
        # Ensure collection exists even when database has no chunks yet.
        vector_store.get_collection(persist_directory)
        return 0

    existing_ids = vector_store.get_indexed_ids(persist_directory=persist_directory)
    chunks_to_upsert = [
        item
        for item in all_embedded
        if f"{item['doc_id']}_{item['chunk_index']}" not in existing_ids
        or int(item["chroma_indexed"]) == 0  # type: ignore[arg-type]
    ]
    if not chunks_to_upsert:
        return 0

    upserted = vector_store.upsert_chunks(
        chunks_to_upsert,
        batch_size=batch_size,
        persist_directory=persist_directory,
    )
    to_mark = [
        (str(item["doc_id"]), int(item["chunk_index"]))  # type: ignore[arg-type]
        for item in chunks_to_upsert
        if int(item["chroma_indexed"]) == 0  # type: ignore[arg-type]
    ]
    mark_chunks_indexed(to_mark, db_path=db_path)
    return upserted


def init_db(
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    sync_vectors: bool = True,
) -> None:
    """Initialize SQLite tables (if missing) and synchronize ChromaDB vectors."""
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
                chroma_indexed INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (doc_id, chunk_index),
                FOREIGN KEY (doc_id) REFERENCES documents (id)
            )
            """
        )

    if sync_vectors:
        sync_vector_index(db_path=resolved_path, persist_directory=persist_directory)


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
                    doc_id, chunk_index, text, start_char, end_char,
                    embedding, embedding_model, chroma_indexed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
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
                c.embedding_model,
                c.chroma_indexed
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
                "chroma_indexed": int(row["chroma_indexed"]),
            }
        )

    return indexed
