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
