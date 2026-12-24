"""Semantic vector similarity and ChromaDB retrieval.

Production search queries the persistent ChromaDB ``chunks`` collection
configured with cosine distance, coordinated with SQLite state so deleted or
pending-deletion documents are never returned. ``cosine_similarity`` is kept
for learning and mathematical unit tests.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

import db
import embeddings
import vector_store

DEFAULT_TOP_K = 3
MAX_SEARCH_K = 100


def cosine_similarity(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity: dot(a, b) / (norm(a) * norm(b)).

    Kept for mathematical unit tests and learning; production retrieval uses
    ChromaDB via ``vector_store.query_chunks``.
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


def _ensure_index_ready(
    doc_id: str | None = None,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
) -> bool:
    """Finish pending deletes, recover missing vectors, and report if chunks exist."""
    db.finalize_pending_deletions(
        db_path=db_path,
        persist_directory=persist_directory,
    )

    if doc_id is not None and not db.is_document_active(doc_id, db_path=db_path):
        return False

    pending_index = db.count_pending_vector_index(db_path=db_path)
    active_count = db.count_active_chunks(db_path=db_path)
    indexed_count = vector_store.get_indexed_count(persist_directory=persist_directory)
    needs_sync = pending_index > 0 or active_count != indexed_count

    if not needs_sync and doc_id is not None:
        active_doc_count = db.count_active_chunks(doc_id=doc_id, db_path=db_path)
        indexed_doc_count = vector_store.get_indexed_count(
            doc_id=doc_id,
            persist_directory=persist_directory,
        )
        needs_sync = active_doc_count != indexed_doc_count

    if needs_sync:
        db.sync_vector_index(
            db_path=db_path,
            persist_directory=persist_directory,
        )

    if doc_id is not None:
        return db.count_active_chunks(doc_id=doc_id, db_path=db_path) > 0
    return active_count > 0


def _results_have_stale_docs(
    results: Sequence[dict[str, str | int | float]],
    db_path: Path | str | None = None,
) -> bool:
    """Return True if any ChromaDB result belongs to a missing or pending-delete doc."""
    if not results:
        return False
    returned_doc_ids = [str(item["doc_id"]) for item in results]
    active_doc_ids = db.get_active_doc_ids(returned_doc_ids, db_path=db_path)
    return any(doc_id not in active_doc_ids for doc_id in returned_doc_ids)


def search(
    question: str,
    k: int = DEFAULT_TOP_K,
    doc_id: str | None = None,
    db_path: Path | str | None = None,
    persist_directory: Path | str | None = None,
) -> list[dict[str, str | int | float]]:
    """Search stored document chunks semantically via ChromaDB cosine retrieval.

    Args:
        question: Non-empty natural language search query.
        k: Maximum number of top-ranked chunks to return (1 <= k <= 100).
        doc_id: Optional document ID filter; when provided, only chunks belonging
            to that document are searched.
        db_path: Optional SQLite path override for isolated testing.
        persist_directory: Optional ChromaDB path override for isolated testing.

    Returns:
        Top-k chunk dictionaries ranked by descending similarity score.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Search question must not be empty or whitespace.")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k > MAX_SEARCH_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_SEARCH_K}.")
    if doc_id is not None and (not isinstance(doc_id, str) or not doc_id.strip()):
        raise ValueError("doc_id filter must not be empty or whitespace.")

    with db.storage_lock:
        if not _ensure_index_ready(
            doc_id=doc_id,
            db_path=db_path,
            persist_directory=persist_directory,
        ):
            return []

    # Run query embedding outside storage_lock so CPU inference does not block deletes.
    query_vectors = embeddings.embed_texts([question])

    with db.storage_lock:
        if not _ensure_index_ready(
            doc_id=doc_id,
            db_path=db_path,
            persist_directory=persist_directory,
        ):
            return []

        results = vector_store.query_chunks(
            query_embedding=query_vectors[0],
            k=k,
            doc_id=doc_id,
            persist_directory=persist_directory,
        )

        # Guards against equal-count drift where a stale deleted chunk cancels a missing one.
        if _results_have_stale_docs(results, db_path=db_path):
            db.sync_vector_index(
                db_path=db_path,
                persist_directory=persist_directory,
            )
            if doc_id is not None and not db.is_document_active(doc_id, db_path=db_path):
                return []
            results = vector_store.query_chunks(
                query_embedding=query_vectors[0],
                k=k,
                doc_id=doc_id,
                persist_directory=persist_directory,
            )
            if _results_have_stale_docs(results, db_path=db_path):
                raise vector_store.VectorStoreError(
                    "Stale vector index entries detected; deletion recovery is incomplete."
                )

        return results
