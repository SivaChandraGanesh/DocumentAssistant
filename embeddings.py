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
