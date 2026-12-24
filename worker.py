"""Standalone single-process background worker for DocumentAssistant.

Processes queued ``doc_id`` jobs from Redis Streams:
1. Acquires a crash-releasing OS singleton lock so two workers never share
   the same stable consumer identity concurrently.
2. Reclaims interrupted ``processing`` SQLite rows (worker-only recovery).
3. Sweeps active ``pending`` SQLite rows left behind if enqueueing failed.
4. For each job: claims atomically (incrementing durable ``attempts``),
   extracts text from staged ``raw_bytes`` if present (saving canonical text
   before clearing staged bytes), chunks, embeds locally outside
   ``db.storage_lock``, upserts deterministic ChromaDB IDs after re-checking
   active state, generates a local summary outside ``db.storage_lock``,
   commits terminal status (``done`` or ``failed``), and ONLY THEN ACKs.

Run with:
    .\\.venv\\Scripts\\python.exe worker.py
"""

import argparse
import logging
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

from chunking import chunk_text
import db
import embeddings
from extract import PDFExtractionError, UnsupportedFileType, extract_text
import llm
import queue_store
import summary
import vector_store

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

MAX_ATTEMPTS_ENV_VAR = "WORKER_MAX_ATTEMPTS"
RETRY_DELAY_ENV_VAR = "WORKER_RETRY_DELAY_SECONDS"
POLL_BLOCK_MS_ENV_VAR = "WORKER_POLL_BLOCK_MS"
RECONCILE_INTERVAL_ENV_VAR = "WORKER_RECONCILE_INTERVAL_SECONDS"

DEFAULT_RETRY_DELAY_SECONDS = 1.0
MAX_RETRY_BACKOFF_SECONDS = 10.0
DEFAULT_POLL_BLOCK_MS = 1000
DEFAULT_RECONCILE_INTERVAL_SECONDS = 10.0


class WorkerAlreadyRunningError(Exception):
    """Raised when another worker process already holds the singleton lock."""


class _WorkerSingletonLock:
    """Non-blocking, crash-releasing OS file lock enforcing one active worker."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._lock_path = db.resolve_db_path(db_path).resolve().with_suffix(".worker.lock")
        self._fh: Any | None = None

    def acquire(self) -> None:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self._lock_path, "a+b")
        try:
            fh.seek(0)
            if os.name == "nt":
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise WorkerAlreadyRunningError(
                        f"Another DocumentAssistant worker is already running (lock: {self._lock_path})."
                    ) from exc
            else:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise WorkerAlreadyRunningError(
                        f"Another DocumentAssistant worker is already running (lock: {self._lock_path})."
                    ) from exc
            self._fh = fh
        except Exception:
            fh.close()
            raise

    def release(self) -> None:
        if self._fh is None:
            return
        fh = self._fh
        self._fh = None
        try:
            fh.seek(0)
            if os.name == "nt":
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def __enter__(self) -> "_WorkerSingletonLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


def get_max_attempts() -> int:
    """Return validated ``WORKER_MAX_ATTEMPTS`` (defaults to ``db.DEFAULT_MAX_ATTEMPTS``)."""
    raw = os.environ.get(MAX_ATTEMPTS_ENV_VAR, str(db.DEFAULT_MAX_ATTEMPTS)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{MAX_ATTEMPTS_ENV_VAR} must be an integer >= 1.") from exc
    if value < 1:
        raise ValueError(f"{MAX_ATTEMPTS_ENV_VAR} must be >= 1.")
    return value


def get_retry_delay_seconds() -> float:
    """Return validated base retry delay in seconds (0.0 to 60.0)."""
    raw = os.environ.get(RETRY_DELAY_ENV_VAR, str(DEFAULT_RETRY_DELAY_SECONDS)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{RETRY_DELAY_ENV_VAR} must be a number between 0 and 60.") from exc
    if value < 0.0 or value > 60.0:
        raise ValueError(f"{RETRY_DELAY_ENV_VAR} must be between 0 and 60.")
    return value


def get_poll_block_ms() -> int:
    """Return validated Redis ``XREADGROUP`` block duration in milliseconds."""
    raw = os.environ.get(POLL_BLOCK_MS_ENV_VAR, str(DEFAULT_POLL_BLOCK_MS)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{POLL_BLOCK_MS_ENV_VAR} must be an integer >= 100.") from exc
    if value < 100:
        raise ValueError(f"{POLL_BLOCK_MS_ENV_VAR} must be >= 100.")
    return value


def get_reconcile_interval_seconds() -> float:
    """Return validated interval for sweeping unqueued ``pending`` SQLite rows."""
    raw = os.environ.get(
        RECONCILE_INTERVAL_ENV_VAR, str(DEFAULT_RECONCILE_INTERVAL_SECONDS)
    ).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{RECONCILE_INTERVAL_ENV_VAR} must be a number >= 1.") from exc
    if value < 1.0:
        raise ValueError(f"{RECONCILE_INTERVAL_ENV_VAR} must be >= 1.")
    return value


def _compute_backoff_seconds(base_delay: float, attempts: int) -> float:
    """Return short bounded linear backoff delay for retry attempts."""
    if base_delay <= 0.0:
        return 0.0
    return min(MAX_RETRY_BACKOFF_SECONDS, base_delay * max(1, attempts))


def _safe_ack(
    message_id: str | None,
    doc_id: str,
    *,
    queue_client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> None:
    """Acknowledge a Redis message after durable SQLite state is committed."""
    if not message_id:
        return
    try:
        queue_store.ack_job(
            message_id,
            doc_id=doc_id,
            client=queue_client,
            stream=stream,
            group=group,
        )
    except queue_store.QueueError:
        logger.warning(
            "Failed to acknowledge Redis job for doc_id=%s after terminal state commit; "
            "it will be safely acknowledged on redelivery.",
            doc_id,
        )


def _record_failure(
    doc_id: str,
    error_message: str,
    *,
    attempts: int,
    max_attempts: int,
    permanent: bool,
    db_path: Path | str | None = None,
    message_id: str | None = None,
    queue_client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> str:
    """Commit terminal ``failed`` status (+ ACK) or retryable ``pending`` status (unacked)."""
    if not db.is_document_processing(doc_id, db_path=db_path):
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "deleted"

    if permanent or attempts >= max_attempts:
        persisted = db.fail_document_processing(doc_id, error_message, db_path=db_path)
        if not persisted:
            _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
            return "deleted"
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "failed"

    deferred = db.defer_document_retry(doc_id, error_message, db_path=db_path)
    if not deferred:
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "deleted"
    # Intentionally leave Redis job unacknowledged so the transient failure is retried.
    return "retry"


def _index_document_chunks(
    doc_id: str,
    *,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
) -> bool:
    """Embed and upsert only unindexed/missing chunks for one active processing doc.

    Runs CPU embedding outside ``db.storage_lock`` and re-checks active
    ``processing`` state under ``db.storage_lock`` before writing to ChromaDB.
    Returns ``False`` if the document was deleted before indexing committed.
    """
    chunks = db.get_document_chunks_with_index_status(doc_id, db_path=db_path)
    if not chunks:
        return db.is_document_processing(doc_id, db_path=db_path)

    existing_ids = vector_store.get_indexed_ids(
        persist_directory=persist_directory,
        doc_id=doc_id,
    )
    to_index = [
        item
        for item in chunks
        if int(item["chroma_indexed"]) == 0
        or vector_store.format_chunk_id(doc_id, int(item["chunk_index"])) not in existing_ids
    ]
    if not to_index:
        return db.is_document_processing(doc_id, db_path=db_path)

    # Run embedding outside storage_lock so deletes and reads are never blocked.
    vectors = embeddings.embed_texts([str(item["text"]) for item in to_index])
    if len(vectors) != len(to_index):
        raise embeddings.EmbeddingError(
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
        for item, vector in zip(to_index, vectors)
    ]

    with db.storage_lock:
        if not db.is_document_processing(doc_id, db_path=db_path):
            return False
        vector_store.upsert_chunks(records, persist_directory=persist_directory)
        to_mark = [
            (doc_id, int(item["chunk_index"]))
            for item in to_index
            if int(item["chroma_indexed"]) == 0
        ]
        db.mark_chunks_indexed(to_mark, db_path=db_path)
    return True


def process_document_job(
    doc_id: str,
    *,
    message_id: str | None = None,
    max_attempts: int | None = None,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    queue_client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> str:
    """Execute one full processing attempt for ``doc_id`` with safe ACK semantics.

    Returns one of: ``'done'``, ``'failed'``, ``'retry'``, ``'already_done'``,
    ``'already_failed'``, ``'deleted'``, or ``'in_progress'``.
    """
    limit = get_max_attempts() if max_attempts is None else max_attempts
    outcome, document = db.claim_document_for_processing(
        doc_id,
        max_attempts=limit,
        db_path=db_path,
    )

    if outcome == "not_found":
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "deleted"

    if outcome == "pending_delete":
        try:
            db.finalize_pending_deletions(
                db_path=db_path,
                persist_directory=persist_directory,
            )
        except (vector_store.VectorStoreError, db.DeletionError):
            logger.warning(
                "Pending deletion for doc_id=%s could not finalize yet; leaving job unacked.",
                doc_id,
            )
            return "retry"
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "deleted"

    if outcome == "already_done":
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "already_done"

    if outcome in {"already_failed", "exhausted"}:
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "already_failed" if outcome == "already_failed" else "failed"

    if outcome == "in_progress":
        return "in_progress"

    assert document is not None
    attempts = int(document["attempts"])

    # Step 1: Extract staged upload bytes (outside storage_lock) and persist text before clearing bytes.
    raw_bytes = db.get_document_raw_bytes(doc_id, db_path=db_path)
    if raw_bytes is not None:
        filename = str(document["filename"] or document["title"])
        try:
            extracted_text = extract_text(filename, raw_bytes)
        except UnsupportedFileType as exc:
            return _record_failure(
                doc_id,
                str(exc),
                attempts=attempts,
                max_attempts=limit,
                permanent=True,
                db_path=db_path,
                message_id=message_id,
                queue_client=queue_client,
                stream=stream,
                group=group,
            )
        except PDFExtractionError as exc:
            return _record_failure(
                doc_id,
                str(exc),
                attempts=attempts,
                max_attempts=limit,
                permanent=True,
                db_path=db_path,
                message_id=message_id,
                queue_client=queue_client,
                stream=stream,
                group=group,
            )
        except UnicodeDecodeError:
            return _record_failure(
                doc_id,
                "Uploaded file must be valid UTF-8 encoded text.",
                attempts=attempts,
                max_attempts=limit,
                permanent=True,
                db_path=db_path,
                message_id=message_id,
                queue_client=queue_client,
                stream=stream,
                group=group,
            )

        chunks = chunk_text(extracted_text)
        saved = db.save_extracted_text_and_chunks(
            doc_id,
            extracted_text,
            chunks,
            db_path=db_path,
        )
        if not saved:
            _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
            return "deleted"
    else:
        extracted_text = str(document["text"])
        chunks = chunk_text(extracted_text)
        if not db.ensure_document_chunks(doc_id, chunks, db_path=db_path):
            _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
            return "deleted"

    # Step 2: Embed & upsert deterministic ChromaDB IDs.
    try:
        still_active = _index_document_chunks(
            doc_id,
            db_path=db_path,
            persist_directory=persist_directory,
        )
    except (embeddings.EmbeddingError, vector_store.VectorStoreError) as exc:
        return _record_failure(
            doc_id,
            str(exc),
            attempts=attempts,
            max_attempts=limit,
            permanent=False,
            db_path=db_path,
            message_id=message_id,
            queue_client=queue_client,
            stream=stream,
            group=group,
        )
    except Exception:
        logger.exception("Unexpected error during vector indexing for doc_id=%s.", doc_id)
        return _record_failure(
            doc_id,
            "Vector indexing failed due to an unexpected internal error.",
            attempts=attempts,
            max_attempts=limit,
            permanent=False,
            db_path=db_path,
            message_id=message_id,
            queue_client=queue_client,
            stream=stream,
            group=group,
        )

    if not still_active:
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "deleted"

    # Step 3: Generate local AI summary outside storage_lock.
    try:
        summary_text, is_partial = summary.generate_summary(extracted_text)
    except summary.SummaryError as exc:
        return _record_failure(
            doc_id,
            str(exc),
            attempts=attempts,
            max_attempts=limit,
            permanent=True,
            db_path=db_path,
            message_id=message_id,
            queue_client=queue_client,
            stream=stream,
            group=group,
        )
    except (llm.LLMUnavailableError, llm.LLMError) as exc:
        return _record_failure(
            doc_id,
            str(exc),
            attempts=attempts,
            max_attempts=limit,
            permanent=False,
            db_path=db_path,
            message_id=message_id,
            queue_client=queue_client,
            stream=stream,
            group=group,
        )
    except Exception:
        logger.exception("Unexpected error during summarization for doc_id=%s.", doc_id)
        return _record_failure(
            doc_id,
            "Summary generation failed due to an unexpected internal error.",
            attempts=attempts,
            max_attempts=limit,
            permanent=False,
            db_path=db_path,
            message_id=message_id,
            queue_client=queue_client,
            stream=stream,
            group=group,
        )

    # Step 4: Commit durable 'done' status, and ONLY THEN acknowledge the Redis entry.
    persisted = db.complete_document_processing(
        doc_id=doc_id,
        summary_text=summary_text,
        summary_is_partial=is_partial,
        db_path=db_path,
    )
    if not persisted:
        _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
        return "deleted"

    _safe_ack(message_id, doc_id, queue_client=queue_client, stream=stream, group=group)
    return "done"


def reconcile_pending_documents(
    *,
    db_path: Path | str | None = None,
    queue_client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
) -> int:
    """Enqueue any active SQLite ``pending`` documents missing from Redis."""
    pending_ids = db.get_pending_document_ids(db_path=db_path)
    enqueued = 0
    for doc_id in pending_ids:
        try:
            msg_id = queue_store.enqueue_document(
                doc_id,
                client=queue_client,
                stream=stream,
                group=group,
            )
            if msg_id is not None:
                enqueued += 1
        except queue_store.QueueError:
            logger.warning(
                "Unable to reconcile pending doc_id=%s into Redis; will retry later.",
                doc_id,
            )
            break
    return enqueued


def _pick_ready_pending_job(
    pending_jobs: list[tuple[str, str]],
    next_retry_at: dict[str, float],
    now: float,
) -> tuple[str, str] | None:
    """Return the first pending job whose retry backoff has elapsed, if any."""
    for message_id, doc_id in pending_jobs:
        if now >= next_retry_at.get(message_id, 0.0):
            return message_id, doc_id
    return None


def _next_pending_wait_ms(
    pending_jobs: list[tuple[str, str]],
    next_retry_at: dict[str, float],
    now: float,
    default_block_ms: int,
) -> int:
    """Bound Redis poll sleep so due retry jobs resume promptly without busy-waiting."""
    if not pending_jobs:
        return default_block_ms
    soonest = min(next_retry_at.get(mid, 0.0) for mid, _ in pending_jobs)
    remaining_ms = int(max(50.0, (soonest - now) * 1000.0))
    return min(default_block_ms, remaining_ms)


def run_worker(
    *,
    allow_embedded: bool = False,
    stop_event: threading.Event | None = None,
    max_attempts: int | None = None,
    retry_delay_seconds: float | None = None,
    poll_block_ms: int | None = None,
    reconcile_interval_seconds: float | None = None,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
    queue_client: Any | None = None,
    stream: str | None = None,
    group: str | None = None,
    consumer: str | None = None,
) -> None:
    """Run the single-worker Redis Streams processing loop until stopped."""
    if persist_directory is None and not allow_embedded and not vector_store.is_http_mode():
        raise vector_store.VectorStoreError(
            "Worker multi-process mode requires CHROMA_SERVER_URL to point to a local "
            "Chroma HTTP server (pass --allow-embedded only for isolated single-process usage)."
        )

    limit = get_max_attempts() if max_attempts is None else max_attempts
    base_delay = get_retry_delay_seconds() if retry_delay_seconds is None else retry_delay_seconds
    block_ms = get_poll_block_ms() if poll_block_ms is None else poll_block_ms
    reconcile_every = (
        get_reconcile_interval_seconds()
        if reconcile_interval_seconds is None
        else reconcile_interval_seconds
    )
    stopper = stop_event or threading.Event()
    next_retry_at: dict[str, float] = {}

    with _WorkerSingletonLock(db_path=db_path):
        db.init_db(db_path=db_path, persist_directory=persist_directory, sync_vectors=False)
        try:
            db.finalize_pending_deletions(
                db_path=db_path,
                persist_directory=persist_directory,
            )
        except (vector_store.VectorStoreError, db.DeletionError):
            logger.warning("Pending deletion cleanup failed at startup; will retry on jobs.")

        reclaimed = db.reclaim_interrupted_processing(max_attempts=limit, db_path=db_path)
        if reclaimed["requeued"] or reclaimed["failed"]:
            logger.info(
                "Reclaimed interrupted documents: requeued=%d failed=%d",
                reclaimed["requeued"],
                reclaimed["failed"],
            )

        try:
            db.sync_vector_index(
                db_path=db_path,
                persist_directory=persist_directory,
                include_pending=False,
            )
        except (embeddings.EmbeddingError, vector_store.VectorStoreError, db.DeletionError):
            logger.warning(
                "Startup vector reconciliation failed; continuing worker loop."
            )

        last_reconcile = 0.0
        while not stopper.is_set():
            now = time.monotonic()
            if now - last_reconcile >= reconcile_every:
                reconcile_pending_documents(
                    db_path=db_path,
                    queue_client=queue_client,
                    stream=stream,
                    group=group,
                )
                last_reconcile = now

            try:
                pending_jobs = queue_store.recover_pending_jobs(
                    count=10,
                    client=queue_client,
                    stream=stream,
                    group=group,
                    consumer=consumer,
                )
            except queue_store.QueueError:
                logger.warning("Redis unavailable while checking pending jobs; retrying soon.")
                stopper.wait(max(0.5, min(base_delay or 0.5, 5.0)))
                continue

            # Drop retry timers for entries no longer pending in Redis.
            active_mids = {mid for mid, _ in pending_jobs}
            for stale_mid in list(next_retry_at):
                if stale_mid not in active_mids:
                    next_retry_at.pop(stale_mid, None)

            ready = _pick_ready_pending_job(pending_jobs, next_retry_at, time.monotonic())
            if ready is not None:
                job_mid, job_doc_id = ready
            else:
                wait_ms = _next_pending_wait_ms(
                    pending_jobs, next_retry_at, time.monotonic(), block_ms
                )
                try:
                    new_job = queue_store.read_job(
                        block_ms=wait_ms,
                        client=queue_client,
                        stream=stream,
                        group=group,
                        consumer=consumer,
                    )
                except queue_store.QueueError:
                    logger.warning("Redis unavailable while reading new jobs; retrying soon.")
                    stopper.wait(max(0.5, min(base_delay or 0.5, 5.0)))
                    continue
                if new_job is None:
                    continue
                job_mid, job_doc_id = new_job

            outcome = process_document_job(
                job_doc_id,
                message_id=job_mid,
                max_attempts=limit,
                db_path=db_path,
                persist_directory=persist_directory,
                queue_client=queue_client,
                stream=stream,
                group=group,
            )
            if outcome == "retry":
                doc = db.get_document(job_doc_id, db_path=db_path)
                attempts = int(doc["attempts"]) if doc is not None else 1
                delay = _compute_backoff_seconds(base_delay, attempts)
                next_retry_at[job_mid] = time.monotonic() + delay
                logger.info(
                    "Deferred retry for doc_id=%s (attempt %d/%d) by %.1fs.",
                    job_doc_id,
                    attempts,
                    limit,
                    delay,
                )
            else:
                next_retry_at.pop(job_mid, None)
                logger.info("Processed doc_id=%s outcome=%s", job_doc_id, outcome)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for launching the standalone background worker."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run the DocumentAssistant Redis Streams background worker."
    )
    parser.add_argument(
        "--allow-embedded",
        action="store_true",
        help="Allow embedded ChromaDB when CHROMA_SERVER_URL is unset (single-process dev only).",
    )
    args = parser.parse_args(argv)

    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    try:
        run_worker(allow_embedded=args.allow_embedded, stop_event=stop_event)
    except WorkerAlreadyRunningError as exc:
        logger.error("%s", exc)
        return 1
    except vector_store.VectorStoreError as exc:
        logger.error("%s", exc)
        return 1
    except ValueError as exc:
        logger.error("Invalid worker configuration: %s", exc)
        return 1
    finally:
        vector_store.reset_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
