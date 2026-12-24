"""SQLite persistence and cross-store consistency layer for DocumentAssistant.

SQLite is the canonical persistent source for documents, document text,
canonical chunk text/offsets, and durable cross-store state flags:
- ``documents.pending_delete``: marks a deletion intent before ChromaDB delete.
- ``chunks.chroma_indexed``: tracks whether a chunk is synced to ChromaDB.

No embeddings are stored in SQLite; ChromaDB is the sole vector store. If the
ChromaDB index is lost or out of sync, vectors are regenerated locally from
canonical SQLite chunk text via ``embeddings.embed_texts``.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import threading
import time

from chunking import chunk_text
import embeddings
import vector_store

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "documents.db"
DB_PATH_ENV_VAR = "DOCUMENT_ASSISTANT_DB_PATH"
SQLITE_BUSY_TIMEOUT_MS = 15000
FILE_LOCK_TIMEOUT_SECONDS = 15.0

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class _InterProcessRLock:
    """Re-entrant thread lock backed by a crash-releasing OS file lock.

    Uses ``msvcrt.locking`` on Windows or ``fcntl.flock`` on POSIX so an abrupt
    process exit releases the lock automatically. Targets local single-host
    multi-process access (API + worker), not distributed filesystems.
    """

    def __init__(self) -> None:
        self._thread_lock = threading.RLock()
        self._local = threading.local()
        self._lock_file: object | None = None

    def _acquire_os_lock(self, lock_path: Path) -> object:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+b")
        try:
            fh.seek(0)
            if os.name == "nt":
                deadline = time.monotonic() + FILE_LOCK_TIMEOUT_SECONDS
                while True:
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for storage lock: {lock_path}"
                            )
                        time.sleep(0.02)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            return fh
        except Exception:
            fh.close()
            raise

    def _release_os_lock(self, fh: object) -> None:
        try:
            fh.seek(0)  # type: ignore[attr-defined]
            if os.name == "nt":
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
        finally:
            fh.close()  # type: ignore[attr-defined]

    def __enter__(self) -> "_InterProcessRLock":
        self._thread_lock.acquire()
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            lock_path = resolve_db_path().resolve().with_suffix(".db.lock")
            try:
                self._lock_file = self._acquire_os_lock(lock_path)
            except Exception:
                self._thread_lock.release()
                raise
        self._local.depth = depth + 1
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        depth = getattr(self._local, "depth", 1) - 1
        self._local.depth = depth
        try:
            if depth == 0 and self._lock_file is not None:
                fh = self._lock_file
                self._lock_file = None
                self._release_os_lock(fh)
        finally:
            self._thread_lock.release()


# Coordinates SQLite and ChromaDB mutations across threads AND local processes
# (API + worker) without holding locks across await boundaries or slow LLM calls.
storage_lock = _InterProcessRLock()


EXPECTED_DOCUMENT_COLUMNS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "filename",
        "text",
        "raw_bytes",
        "created_at",
        "pending_delete",
        "status",
        "attempts",
        "summary",
        "summary_is_partial",
        "processing_error",
    }
)
EXPECTED_CHUNK_COLUMNS: frozenset[str] = frozenset(
    {"doc_id", "chunk_index", "text", "start_char", "end_char", "chroma_indexed"}
)
VALID_PROCESSING_STATUSES: frozenset[str] = frozenset(
    {"pending", "processing", "done", "failed"}
)
DEFAULT_MAX_ATTEMPTS = 3
INTERRUPTED_PROCESSING_ERROR = (
    "Processing was interrupted before completion. "
    "Retry via POST /documents/{doc_id}/process."
)
MAX_ATTEMPTS_EXHAUSTED_ERROR = (
    "Processing failed after exhausting the configured retry limit. "
    "Retry via POST /documents/{doc_id}/process."
)


class DeletionError(Exception):
    """Raised when SQLite deletion finalization fails after ChromaDB removal."""


class SchemaCompatibilityError(Exception):
    """Raised when an existing SQLite database uses an incompatible legacy schema."""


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
    """Open a fresh SQLite connection with WAL mode, busy timeout, and foreign keys."""
    resolved_path = resolve_db_path(db_path)
    conn = sqlite3.connect(resolved_path, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def mark_chunks_indexed(
    records: Sequence[tuple[str, int]],
    db_path: Path | str | None = None,
) -> None:
    """Mark specific chunks as successfully synchronized into ChromaDB."""
    if not records:
        return

    with storage_lock:
        with _get_connection(db_path) as conn:
            conn.executemany(
                """
                UPDATE chunks
                SET chroma_indexed = 1
                WHERE doc_id = ? AND chunk_index = ?
                """,
                list(records),
            )


def get_pending_deletion_ids(db_path: Path | str | None = None) -> list[str]:
    """Return document IDs marked with durable pending deletion intent."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id
            FROM documents
            WHERE pending_delete = 1
            ORDER BY id ASC
            """
        ).fetchall()
    return [str(row["id"]) for row in rows]


def _remove_document_from_sqlite(
    doc_id: str,
    db_path: Path | str | None = None,
) -> None:
    """Delete a document's chunks and parent record in a single SQLite transaction."""
    try:
        with _get_connection(db_path) as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    except sqlite3.Error as exc:
        raise DeletionError(
            "ChromaDB chunks were deleted, but SQLite finalization failed; "
            "deletion remains pending for retry."
        ) from exc


def finalize_pending_deletions(
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
) -> int:
    """Finish all durable pending deletions in ChromaDB and then SQLite."""
    with storage_lock:
        pending_ids = get_pending_deletion_ids(db_path=db_path)
        for doc_id in pending_ids:
            vector_store.delete_document_chunks(
                doc_id=doc_id,
                persist_directory=persist_directory,
            )
            _remove_document_from_sqlite(doc_id=doc_id, db_path=db_path)
        return len(pending_ids)


def delete_document(
    doc_id: str,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
) -> bool:
    """Safely delete a document from ChromaDB and SQLite using pending-delete intent.

    Sequence:
    1. Check SQLite for the document; return ``False`` if it does not exist.
    2. Durably set ``pending_delete = 1`` in SQLite so retrieval excludes it.
    3. Delete matching ChromaDB chunks and verify none remain.
    4. Remove SQLite chunk rows and parent document row in one transaction.

    Returns:
        ``True`` after confirmed removal from both stores, or ``False`` if not found.

    Raises:
        vector_store.VectorStoreError: If ChromaDB deletion fails or is incomplete.
        DeletionError: If SQLite finalization fails after ChromaDB deletion.
    """
    with storage_lock:
        with _get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT id, pending_delete
                FROM documents
                WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            if row is None:
                return False
            if int(row["pending_delete"]) == 0:
                conn.execute(
                    """
                    UPDATE documents
                    SET pending_delete = 1
                    WHERE id = ?
                    """,
                    (doc_id,),
                )

        # If ChromaDB deletion fails or is incomplete, pending_delete stays 1 so
        # retrieval excludes the document and retries complete cleanly.
        vector_store.delete_document_chunks(
            doc_id=doc_id,
            persist_directory=persist_directory,
        )

        # If SQLite finalization fails here, pending_delete stays 1 so recovery
        # never resurrects the document and retries complete cleanly.
        _remove_document_from_sqlite(doc_id=doc_id, db_path=db_path)
        return True


def count_pending_vector_index(
    db_path: Path | str | None = None,
    include_pending: bool = True,
) -> int:
    """Count active SQLite chunks that still need indexing into ChromaDB."""
    with _get_connection(db_path) as conn:
        if include_pending:
            row = conn.execute(
                """
                SELECT COUNT(*) AS pending_count
                FROM chunks AS c
                INNER JOIN documents AS d ON d.id = c.doc_id
                WHERE d.pending_delete = 0
                  AND d.raw_bytes IS NULL
                  AND c.chroma_indexed = 0
                """
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COUNT(*) AS pending_count
                FROM chunks AS c
                INNER JOIN documents AS d ON d.id = c.doc_id
                WHERE d.pending_delete = 0
                  AND d.raw_bytes IS NULL
                  AND d.status != 'pending'
                  AND c.chroma_indexed = 0
                """
            ).fetchone()
    return int(row["pending_count"]) if row is not None else 0


def count_active_indexed_chunks(
    doc_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Count active SQLite chunks already marked indexed in ChromaDB."""
    with _get_connection(db_path) as conn:
        if doc_id is None:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_count
                FROM chunks AS c
                INNER JOIN documents AS d ON d.id = c.doc_id
                WHERE d.pending_delete = 0
                  AND c.chroma_indexed = 1
                """
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_count
                FROM chunks AS c
                INNER JOIN documents AS d ON d.id = c.doc_id
                WHERE d.pending_delete = 0
                  AND c.chroma_indexed = 1
                  AND c.doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
    return int(row["total_count"]) if row is not None else 0


def count_active_chunks(
    doc_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Count canonical chunks belonging to non-deleted documents in SQLite."""
    with _get_connection(db_path) as conn:
        if doc_id is None:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_count
                FROM chunks AS c
                INNER JOIN documents AS d ON d.id = c.doc_id
                WHERE d.pending_delete = 0
                """
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_count
                FROM chunks AS c
                INNER JOIN documents AS d ON d.id = c.doc_id
                WHERE d.pending_delete = 0
                  AND c.doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
    return int(row["total_count"]) if row is not None else 0


def get_active_doc_ids(
    doc_ids: Sequence[str],
    db_path: Path | str | None = None,
) -> set[str]:
    """Return the subset of ``doc_ids`` that exist and are not pending deletion."""
    unique_ids = list(dict.fromkeys(doc_ids))
    if not unique_ids:
        return set()

    placeholders = ", ".join("?" for _ in unique_ids)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id
            FROM documents
            WHERE pending_delete = 0
              AND id IN ({placeholders})
            """,
            unique_ids,
        ).fetchall()
    return {str(row["id"]) for row in rows}


def get_canonical_chunks_map(
    keys: Sequence[tuple[str, int]],
    db_path: Path | str | None = None,
) -> dict[tuple[str, int], dict[str, str | int]]:
    """Fetch canonical active SQLite chunks for a bounded list of ``(doc_id, chunk_index)``."""
    unique_keys = list(dict.fromkeys(keys))
    if not unique_keys:
        return {}

    clauses = " OR ".join("(c.doc_id = ? AND c.chunk_index = ?)" for _ in unique_keys)
    params: list[str | int] = []
    for doc_id, chunk_index in unique_keys:
        params.extend((doc_id, chunk_index))

    with _get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                c.doc_id,
                c.chunk_index,
                d.title,
                c.text,
                c.start_char,
                c.end_char
            FROM chunks AS c
            INNER JOIN documents AS d ON d.id = c.doc_id
            WHERE d.pending_delete = 0
              AND ({clauses})
            """,
            params,
        ).fetchall()

    return {
        (str(row["doc_id"]), int(row["chunk_index"])): {
            "doc_id": str(row["doc_id"]),
            "chunk_index": int(row["chunk_index"]),
            "title": str(row["title"]),
            "text": str(row["text"]),
            "start_char": int(row["start_char"]),
            "end_char": int(row["end_char"]),
        }
        for row in rows
    }


def is_document_active(
    doc_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Return ``True`` if ``doc_id`` exists in SQLite and is not pending deletion."""
    return doc_id in get_active_doc_ids([doc_id], db_path=db_path)


def is_document_processing(
    doc_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Return ``True`` if ``doc_id`` is active (not pending delete) and ``processing``."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT 1
            FROM documents
            WHERE id = ?
              AND pending_delete = 0
              AND status = 'processing'
            """,
            (doc_id,),
        ).fetchone()
    return row is not None


def get_pending_document_ids(db_path: Path | str | None = None) -> list[str]:
    """Return active document IDs awaiting background processing, oldest first."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id
            FROM documents
            WHERE pending_delete = 0
              AND status = 'pending'
            ORDER BY created_at ASC, rowid ASC
            """
        ).fetchall()
    return [str(row["id"]) for row in rows]


def get_document_raw_bytes(
    doc_id: str,
    db_path: Path | str | None = None,
) -> bytes | None:
    """Return staged uploaded bytes for an active document, or ``None`` if cleared."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT raw_bytes
            FROM documents
            WHERE id = ?
              AND pending_delete = 0
            """,
            (doc_id,),
        ).fetchone()
    if row is None or row["raw_bytes"] is None:
        return None
    return bytes(row["raw_bytes"])


def get_active_chunks(db_path: Path | str | None = None) -> list[dict[str, str | int]]:
    """Return canonical chunk text and metadata for all non-deleted documents."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.doc_id,
                d.title,
                d.status,
                (d.raw_bytes IS NOT NULL) AS has_raw_bytes,
                c.chunk_index,
                c.text,
                c.start_char,
                c.end_char,
                c.chroma_indexed
            FROM chunks AS c
            INNER JOIN documents AS d ON d.id = c.doc_id
            WHERE d.pending_delete = 0
            ORDER BY c.doc_id ASC, c.chunk_index ASC
            """
        ).fetchall()

    return [
        {
            "doc_id": str(row["doc_id"]),
            "title": str(row["title"]),
            "status": str(row["status"]),
            "has_raw_bytes": int(row["has_raw_bytes"]),
            "chunk_index": int(row["chunk_index"]),
            "text": str(row["text"]),
            "start_char": int(row["start_char"]),
            "end_char": int(row["end_char"]),
            "chroma_indexed": int(row["chroma_indexed"]),
        }
        for row in rows
    ]


def get_document_chunks_with_index_status(
    doc_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, str | int]]:
    """Return canonical chunks plus ``chroma_indexed`` for one active document."""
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
                c.chroma_indexed
            FROM chunks AS c
            INNER JOIN documents AS d ON d.id = c.doc_id
            WHERE c.doc_id = ?
              AND d.pending_delete = 0
            ORDER BY c.chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()

    return [
        {
            "doc_id": str(row["doc_id"]),
            "title": str(row["title"]),
            "chunk_index": int(row["chunk_index"]),
            "text": str(row["text"]),
            "start_char": int(row["start_char"]),
            "end_char": int(row["end_char"]),
            "chroma_indexed": int(row["chroma_indexed"]),
        }
        for row in rows
    ]


def sync_vector_index(
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    batch_size: int = embeddings.DEFAULT_BATCH_SIZE,
    include_pending: bool = True,
) -> int:
    """Reconcile ChromaDB with canonical SQLite state using exact ID-set checks.

    1. Finishes any pending deletions so deleted docs are never resurrected.
    2. Removes stale/orphaned ChromaDB IDs absent from eligible SQLite chunks.
    3. Regenerates local embeddings only for eligible chunks missing from
       ChromaDB or marked ``chroma_indexed = 0``, upserts them, and marks them
       indexed. When ``include_pending=False``, unindexed ``pending`` uploads
       are left for the background worker while already-indexed retried docs
       keep their vectors intact.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    with storage_lock:
        finalize_pending_deletions(
            db_path=db_path,
            persist_directory=persist_directory,
        )

        active_chunks = get_active_chunks(db_path=db_path)
        eligible_chunks = [
            item
            for item in active_chunks
            if int(item["chroma_indexed"]) == 1
            or (
                int(item["has_raw_bytes"]) == 0
                and (include_pending or str(item["status"]) != "pending")
            )
        ]
        expected_ids = {
            vector_store.format_chunk_id(
                str(item["doc_id"]), int(item["chunk_index"])
            )
            for item in eligible_chunks
        }
        existing_ids = vector_store.get_indexed_ids(persist_directory=persist_directory)

        stale_ids = sorted(existing_ids - expected_ids)
        if stale_ids:
            vector_store.delete_chunk_ids(
                stale_ids,
                persist_directory=persist_directory,
            )

        chunks_to_index = [
            item
            for item in eligible_chunks
            if vector_store.format_chunk_id(
                str(item["doc_id"]), int(item["chunk_index"])
            )
            not in existing_ids
            or int(item["chroma_indexed"]) == 0
        ]
        if not chunks_to_index:
            return 0

        total_upserted = 0
        for start in range(0, len(chunks_to_index), batch_size):
            batch = chunks_to_index[start : start + batch_size]
            vectors = embeddings.embed_texts([str(item["text"]) for item in batch])
            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Mismatch between chunk count and generated embeddings."
                )

            records = [
                {
                    "doc_id": item["doc_id"],
                    "chunk_index": item["chunk_index"],
                    "title": item["title"],
                    "text": item["text"],
                    "start_char": item["start_char"],
                    "end_char": item["end_char"],
                    "embedding": vector,
                }
                for item, vector in zip(batch, vectors)
            ]
            total_upserted += vector_store.upsert_chunks(
                records,
                batch_size=vector_store.DEFAULT_BATCH_SIZE,
                persist_directory=persist_directory,
            )
            to_mark = [
                (str(item["doc_id"]), int(item["chunk_index"]))
                for item in batch
                if int(item["chroma_indexed"]) == 0
            ]
            mark_chunks_indexed(to_mark, db_path=db_path)

        return total_upserted


def init_db(
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    sync_vectors: bool = False,
) -> None:
    """Initialize SQLite tables (if missing) and validate schema compatibility.

    Deliberately does NOT mark ``processing`` documents as failed or process
    ``pending`` uploads: only the exclusively locked background worker may
    reclaim interrupted ``processing`` records.
    """
    resolved_path = resolve_db_path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    with storage_lock:
        with _get_connection(resolved_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT,
                    text TEXT NOT NULL,
                    raw_bytes BLOB,
                    created_at TEXT NOT NULL,
                    pending_delete INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'processing', 'done', 'failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    summary TEXT,
                    summary_is_partial INTEGER NOT NULL DEFAULT 0,
                    processing_error TEXT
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
                    chroma_indexed INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (doc_id, chunk_index),
                    FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
                )
                """
            )

            doc_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            chunk_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if doc_cols != EXPECTED_DOCUMENT_COLUMNS or chunk_cols != EXPECTED_CHUNK_COLUMNS:
                raise SchemaCompatibilityError(
                    "Incompatible SQLite schema detected. "
                    f"documents columns={sorted(doc_cols)} (expected {sorted(EXPECTED_DOCUMENT_COLUMNS)}); "
                    f"chunks columns={sorted(chunk_cols)} (expected {sorted(EXPECTED_CHUNK_COLUMNS)}). "
                    "Existing data was not modified; back up data/documents.db and data/chroma "
                    "before recreating or migrating the database."
                )

        if sync_vectors:
            sync_vector_index(
                db_path=resolved_path,
                persist_directory=persist_directory,
                include_pending=False,
            )


def reclaim_interrupted_processing(
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    db_path: Path | str | None = None,
) -> dict[str, int]:
    """Reclaim ``processing`` rows left behind by a crashed worker.

    MUST only be called by the exclusively locked singleton background worker
    before claiming jobs. Rows with remaining retry budget return to ``pending``
    (preserving durable ``attempts``); exhausted rows become ``failed``.
    """
    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than 0.")

    with storage_lock:
        with _get_connection(db_path) as conn:
            failed_cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    summary = NULL,
                    summary_is_partial = 0,
                    processing_error = ?
                WHERE pending_delete = 0
                  AND status = 'processing'
                  AND attempts >= ?
                """,
                (INTERRUPTED_PROCESSING_ERROR, max_attempts),
            )
            requeued_cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'pending',
                    processing_error = ?
                WHERE pending_delete = 0
                  AND status = 'processing'
                  AND attempts < ?
                """,
                (INTERRUPTED_PROCESSING_ERROR, max_attempts),
            )
            return {
                "requeued": int(requeued_cursor.rowcount),
                "failed": int(failed_cursor.rowcount),
            }


def _validate_processing_status(status: str) -> str:
    """Validate that a processing status matches the approved lifecycle set."""
    if status not in VALID_PROCESSING_STATUSES:
        raise ValueError(
            f"Invalid processing status '{status}'. Expected one of {sorted(VALID_PROCESSING_STATUSES)}."
        )
    return status


def claim_document_for_processing(
    doc_id: str,
    max_attempts: int | None = None,
    db_path: Path | str | None = None,
) -> tuple[str, dict[str, object] | None]:
    """Atomically claim a ``pending`` document and increment ``attempts``.

    Returns ``(outcome, document)`` where ``outcome`` is one of:
    ``'not_found'``, ``'pending_delete'``, ``'already_done'``,
    ``'already_failed'``, ``'exhausted'``, ``'in_progress'``, or ``'claimed'``.
    """
    if max_attempts is not None and max_attempts <= 0:
        raise ValueError("max_attempts must be greater than 0.")

    with storage_lock:
        with _get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    id, title, filename, text, created_at, pending_delete,
                    status, attempts, summary, summary_is_partial, processing_error
                FROM documents
                WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            if row is None:
                return "not_found", None
            if int(row["pending_delete"]) == 1:
                return "pending_delete", None

            current_status = _validate_processing_status(str(row["status"]))
            doc_dict = _row_to_document(row)
            if current_status == "done":
                return "already_done", doc_dict
            if current_status == "failed":
                return "already_failed", doc_dict
            if current_status == "processing":
                return "in_progress", doc_dict

            attempts = int(row["attempts"])
            if max_attempts is not None and attempts >= max_attempts:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = 'failed',
                        summary = NULL,
                        summary_is_partial = 0,
                        processing_error = ?
                    WHERE id = ?
                      AND pending_delete = 0
                      AND status = 'pending'
                    """,
                    (MAX_ATTEMPTS_EXHAUSTED_ERROR, doc_id),
                )
                doc_dict["status"] = "failed"
                doc_dict["summary"] = None
                doc_dict["summary_is_partial"] = False
                doc_dict["processing_error"] = MAX_ATTEMPTS_EXHAUSTED_ERROR
                return "exhausted", doc_dict

            conn.execute(
                """
                UPDATE documents
                SET status = 'processing',
                    attempts = attempts + 1,
                    processing_error = NULL
                WHERE id = ?
                  AND pending_delete = 0
                  AND status = 'pending'
                """,
                (doc_id,),
            )
            doc_dict["status"] = "processing"
            doc_dict["attempts"] = attempts + 1
            doc_dict["processing_error"] = None
            return "claimed", doc_dict


def reset_document_for_retry(
    doc_id: str,
    db_path: Path | str | None = None,
) -> tuple[str, dict[str, object] | None]:
    """Handle an explicit ``POST /documents/{doc_id}/process`` request.

    Resets ``attempts = 0`` ONLY when transitioning a ``failed`` document back
    to ``pending`` for a new user-initiated retry. Returns ``(outcome, doc)``:
    ``'not_found'``, ``'pending_delete'``, ``'already_done'``, ``'in_progress'``,
    ``'already_pending'``, or ``'reset'``.
    """
    with storage_lock:
        with _get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    id, title, filename, text, created_at, pending_delete,
                    status, attempts, summary, summary_is_partial, processing_error
                FROM documents
                WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            if row is None:
                return "not_found", None
            if int(row["pending_delete"]) == 1:
                return "pending_delete", None

            current_status = _validate_processing_status(str(row["status"]))
            doc_dict = _row_to_document(row)
            if current_status == "done":
                return "already_done", doc_dict
            if current_status == "processing":
                return "in_progress", doc_dict
            if current_status == "pending":
                return "already_pending", doc_dict

            conn.execute(
                """
                UPDATE documents
                SET status = 'pending',
                    attempts = 0,
                    processing_error = NULL
                WHERE id = ?
                  AND pending_delete = 0
                  AND status = 'failed'
                """,
                (doc_id,),
            )
            doc_dict["status"] = "pending"
            doc_dict["attempts"] = 0
            doc_dict["processing_error"] = None
            return "reset", doc_dict


def defer_document_retry(
    doc_id: str,
    error_message: str,
    db_path: Path | str | None = None,
) -> bool:
    """Return a transiently failed ``processing`` doc to ``pending`` without resetting attempts."""
    with storage_lock:
        with _get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'pending',
                    processing_error = ?
                WHERE id = ?
                  AND pending_delete = 0
                  AND status = 'processing'
                """,
                (error_message, doc_id),
            )
            return cursor.rowcount == 1


def save_extracted_text_and_chunks(
    doc_id: str,
    text: str,
    chunks: Sequence[Mapping[str, object]],
    db_path: Path | str | None = None,
) -> bool:
    """Persist canonical extracted ``text`` and chunks first, then clear ``raw_bytes``."""
    with storage_lock:
        # Transaction 1: commit canonical text and chunks before removing staged bytes.
        with _get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT pending_delete, status
                FROM documents
                WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            if row is None or int(row["pending_delete"]) == 1 or str(row["status"]) != "processing":
                return False

            conn.execute(
                """
                UPDATE documents
                SET text = ?
                WHERE id = ?
                  AND pending_delete = 0
                  AND status = 'processing'
                """,
                (text, doc_id),
            )
            if chunks:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO chunks (
                        doc_id, chunk_index, text, start_char, end_char, chroma_indexed
                    )
                    VALUES (?, ?, ?, ?, ?, 0)
                    """,
                    [
                        (
                            doc_id,
                            chunk["chunk_index"],
                            chunk["text"],
                            chunk["start_char"],
                            chunk["end_char"],
                        )
                        for chunk in chunks
                    ],
                )

        # Transaction 2: clear staged raw bytes only after canonical text committed.
        with _get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET raw_bytes = NULL
                WHERE id = ?
                  AND pending_delete = 0
                  AND status = 'processing'
                """,
                (doc_id,),
            )
            return cursor.rowcount == 1


def ensure_document_chunks(
    doc_id: str,
    chunks: Sequence[Mapping[str, object]],
    db_path: Path | str | None = None,
) -> bool:
    """Idempotently insert missing canonical chunk rows for an active processing doc."""
    with storage_lock:
        with _get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT pending_delete, status
                FROM documents
                WHERE id = ?
                """,
                (doc_id,),
            ).fetchone()
            if row is None or int(row["pending_delete"]) == 1 or str(row["status"]) != "processing":
                return False

            if chunks:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO chunks (
                        doc_id, chunk_index, text, start_char, end_char, chroma_indexed
                    )
                    VALUES (?, ?, ?, ?, ?, 0)
                    """,
                    [
                        (
                            doc_id,
                            chunk["chunk_index"],
                            chunk["text"],
                            chunk["start_char"],
                            chunk["end_char"],
                        )
                        for chunk in chunks
                    ],
                )
            return True


def complete_document_processing(
    doc_id: str,
    summary_text: str,
    summary_is_partial: bool,
    db_path: Path | str | None = None,
) -> bool:
    """Persist ``done`` status and summary only if document is still active and processing."""
    with storage_lock:
        with _get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'done',
                    summary = ?,
                    summary_is_partial = ?,
                    processing_error = NULL
                WHERE id = ?
                  AND pending_delete = 0
                  AND status = 'processing'
                """,
                (summary_text, int(summary_is_partial), doc_id),
            )
            return cursor.rowcount == 1


def fail_document_processing(
    doc_id: str,
    error_message: str,
    db_path: Path | str | None = None,
) -> bool:
    """Persist ``failed`` status and safe error only if document is still active and processing."""
    with storage_lock:
        with _get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    summary = NULL,
                    summary_is_partial = 0,
                    processing_error = ?
                WHERE id = ?
                  AND pending_delete = 0
                  AND status IN ('pending', 'processing')
                """,
                (error_message, doc_id),
            )
            return cursor.rowcount == 1


def _row_to_document(row: sqlite3.Row) -> dict[str, object]:
    """Convert a SQLite documents row into a clean dictionary (never includes raw_bytes)."""
    return {
        "doc_id": str(row["id"]),
        "title": str(row["title"]),
        "filename": row["filename"],
        "text": str(row["text"]),
        "created_at": str(row["created_at"]),
        "status": _validate_processing_status(str(row["status"])),
        "attempts": int(row["attempts"]),
        "summary": row["summary"],
        "summary_is_partial": bool(row["summary_is_partial"]),
        "processing_error": row["processing_error"],
    }


def save_document(
    doc_id: str,
    title: str,
    text: str,
    filename: str | None = None,
    raw_bytes: bytes | None = None,
    created_at: str | None = None,
    db_path: Path | str | None = None,
    chunks: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Insert a document (status='pending', attempts=0) and optional canonical chunks."""
    timestamp = created_at or _utc_now_iso()
    chunks_to_save = chunk_text(text) if chunks is None else chunks

    with storage_lock:
        with _get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, title, filename, text, raw_bytes, created_at, pending_delete,
                    status, attempts, summary, summary_is_partial, processing_error
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, 'pending', 0, NULL, 0, NULL)
                """,
                (doc_id, title, filename, text, raw_bytes, timestamp),
            )
            if chunks_to_save:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        doc_id, chunk_index, text, start_char, end_char, chroma_indexed
                    )
                    VALUES (?, ?, ?, ?, ?, 0)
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
        "status": "pending",
        "attempts": 0,
        "summary": None,
        "summary_is_partial": False,
        "processing_error": None,
    }


def get_document(
    doc_id: str,
    db_path: Path | str | None = None,
) -> dict[str, object] | None:
    """Retrieve an active document by ID, or return None if missing or pending delete."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                id, title, filename, text, created_at,
                status, attempts, summary, summary_is_partial, processing_error
            FROM documents
            WHERE id = ?
              AND pending_delete = 0
            """,
            (doc_id,),
        ).fetchone()

    if row is None:
        return None

    return _row_to_document(row)


def list_documents(db_path: Path | str | None = None) -> list[dict[str, object]]:
    """Return metadata, status, attempts, and summary for active documents newest-first."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id, title, created_at,
                status, attempts, summary, summary_is_partial, processing_error
            FROM documents
            WHERE pending_delete = 0
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()

    return [
        {
            "doc_id": str(row["id"]),
            "title": str(row["title"]),
            "created_at": str(row["created_at"]),
            "status": _validate_processing_status(str(row["status"])),
            "attempts": int(row["attempts"]),
            "summary": row["summary"],
            "summary_is_partial": bool(row["summary_is_partial"]),
            "processing_error": row["processing_error"],
        }
        for row in rows
    ]


def get_document_chunks(
    doc_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, str | int]]:
    """Return all chunks for an active document ordered by ascending chunk_index."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.chunk_index, c.text, c.start_char, c.end_char
            FROM chunks AS c
            INNER JOIN documents AS d ON d.id = c.doc_id
            WHERE c.doc_id = ?
              AND d.pending_delete = 0
            ORDER BY c.chunk_index ASC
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
