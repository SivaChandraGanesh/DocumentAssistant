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
