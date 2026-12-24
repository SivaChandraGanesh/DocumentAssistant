"""Persistent ChromaDB vector storage layer for DocumentAssistant.

Stores chunk embeddings generated locally by `embeddings.py` inside a single
persistent ChromaDB collection named ``chunks`` configured with cosine distance.
Chunk IDs use the deterministic format ``doc_id:chunk_index``.
"""

from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import threading

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.client import SharedSystemClient
from chromadb.api.models.Collection import Collection

import embeddings

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_DIR = BASE_DIR / "data" / "chroma"
CHROMA_DIR_ENV_VAR = "DOCUMENT_ASSISTANT_CHROMA_DIR"
COLLECTION_NAME = "chunks"
DEFAULT_BATCH_SIZE = 100

_store_lock = threading.Lock()
_client_cache: dict[Path, ClientAPI] = {}
_collection_cache: dict[Path, Collection] = {}


class VectorStoreError(Exception):
    """Raised when ChromaDB storage, configuration, deletion, or querying fails."""


def format_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Return the canonical deterministic ChromaDB ID ``doc_id:chunk_index``."""
    return f"{doc_id}:{chunk_index}"


def resolve_chroma_dir(persist_directory: Path | str | None = None) -> Path:
    """Return the configured ChromaDB directory independent of working directory."""
    if persist_directory is not None:
        return Path(persist_directory).resolve()

    env_path = os.environ.get(CHROMA_DIR_ENV_VAR)
    if env_path:
        return Path(env_path).resolve()

    return DEFAULT_CHROMA_DIR


def _validate_vector(
    vector: Sequence[float],
    expected_dim: int = embeddings.EMBEDDING_DIMENSION,
) -> list[float]:
    """Validate embedding dimension and finiteness, returning plain Python floats."""
    values = [float(item) for item in vector]
    if len(values) != expected_dim:
        raise ValueError(
            f"Invalid embedding dimension {len(values)}; expected {expected_dim}."
        )
    if not all(math.isfinite(val) for val in values):
        raise ValueError("Embedding contains non-finite numerical values.")
    return values


def _stop_client(client: ClientAPI) -> None:
    """Best-effort release of underlying ChromaDB SQLite handles on Windows."""
    system = getattr(client, "_system", None)
    if system is not None and hasattr(system, "stop"):
        try:
            system.stop()
        except Exception:
            pass


def reset_cache() -> None:
    """Clear cached ChromaDB clients and collections (used on shutdown or in tests)."""
    with _store_lock:
        for client in _client_cache.values():
            _stop_client(client)
        _client_cache.clear()
        _collection_cache.clear()
        try:
            SharedSystemClient.clear_system_cache()
        except Exception:
            pass


def get_client(persist_directory: Path | str | None = None) -> ClientAPI:
    """Return a cached PersistentClient for the resolved storage directory."""
    resolved_dir = resolve_chroma_dir(persist_directory)
    with _store_lock:
        cached = _client_cache.get(resolved_dir)
        # If the storage folder was deleted externally, discard stale handles.
        if cached is not None and not resolved_dir.exists():
            _stop_client(cached)
            _client_cache.pop(resolved_dir, None)
            _collection_cache.pop(resolved_dir, None)
            try:
                SharedSystemClient.clear_system_cache()
            except Exception:
                pass
            cached = None

        if cached is None:
            try:
                resolved_dir.mkdir(parents=True, exist_ok=True)
                cached = chromadb.PersistentClient(path=str(resolved_dir))
                _client_cache[resolved_dir] = cached
            except Exception as exc:
                raise VectorStoreError(
                    "Failed to initialize persistent ChromaDB client."
                ) from exc
        return cached


def _verify_chunk_id_format(collection: Collection) -> None:
    """Reject collections containing legacy non-colon chunk IDs (e.g. doc_id_0)."""
    try:
        existing = collection.get(include=[])
    except Exception as exc:
        raise VectorStoreError("Failed to inspect existing ChromaDB chunk IDs.") from exc

    legacy_ids = [
        chunk_id for chunk_id in (existing.get("ids") or []) if ":" not in chunk_id
    ]
    if legacy_ids:
        raise VectorStoreError(
            "Incompatible legacy ChromaDB chunk ID format detected "
            "(expected 'doc_id:chunk_index'). Back up and rebuild data/chroma."
        )


def get_collection(persist_directory: Path | str | None = None) -> Collection:
    """Return the persistent ``chunks`` collection configured for cosine distance."""
    resolved_dir = resolve_chroma_dir(persist_directory)
    with _store_lock:
        cached = _collection_cache.get(resolved_dir)
        if cached is not None and resolved_dir.exists():
            return cached

    client = get_client(resolved_dir)
    with _store_lock:
        cached = _collection_cache.get(resolved_dir)
        if cached is not None and resolved_dir.exists():
            return cached

        try:
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_model": embeddings.MODEL_NAME,
                    "embedding_dimension": embeddings.EMBEDDING_DIMENSION,
                },
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to access ChromaDB collection '{COLLECTION_NAME}'."
            ) from exc

        meta = collection.metadata or {}
        stored_space = meta.get("hnsw:space")
        if stored_space is not None and stored_space != "cosine":
            raise VectorStoreError(
                f"Incompatible collection distance metric '{stored_space}'; expected 'cosine'."
            )
        stored_model = meta.get("embedding_model")
        if stored_model is not None and stored_model != embeddings.MODEL_NAME:
            raise VectorStoreError(
                f"Incompatible collection embedding model '{stored_model}'; expected '{embeddings.MODEL_NAME}'."
            )
        stored_dim = meta.get("embedding_dimension")
        if stored_dim is not None and int(stored_dim) != embeddings.EMBEDDING_DIMENSION:
            raise VectorStoreError(
                f"Incompatible collection dimension {stored_dim}; expected {embeddings.EMBEDDING_DIMENSION}."
            )

        _verify_chunk_id_format(collection)
        _collection_cache[resolved_dir] = collection
        return collection


def upsert_chunks(
    chunks: Sequence[Mapping[str, object]],
    batch_size: int = DEFAULT_BATCH_SIZE,
    persist_directory: Path | str | None = None,
) -> int:
    """Upsert document chunks with explicit embeddings into ChromaDB in batches.

    Each entry in ``chunks`` must provide: ``doc_id``, ``chunk_index``, ``title``,
    ``text``, ``start_char``, ``end_char``, and ``embedding``.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")
    if not chunks:
        return 0

    collection = get_collection(persist_directory)
    total_upserted = 0

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        ids: list[str] = []
        vectors: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for item in batch:
            doc_id = str(item["doc_id"])
            chunk_index = int(item["chunk_index"])  # type: ignore[arg-type]
            title = str(item["title"])
            text = str(item["text"])
            start_char = int(item["start_char"])  # type: ignore[arg-type]
            end_char = int(item["end_char"])  # type: ignore[arg-type]
            raw_embedding = item["embedding"]
            if not isinstance(raw_embedding, Sequence) or isinstance(
                raw_embedding, (str, bytes)
            ):
                raise ValueError("Chunk embedding must be a sequence of floats.")

            validated_vec = _validate_vector(raw_embedding)
            ids.append(format_chunk_id(doc_id, chunk_index))
            vectors.append(validated_vec)
            documents.append(text)
            metadatas.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "title": title,
                    "start_char": start_char,
                    "end_char": end_char,
                }
            )

        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Failed to upsert chunk vectors into ChromaDB."
            ) from exc

        total_upserted += len(batch)

    return total_upserted


def delete_document_chunks(
    doc_id: str,
    persist_directory: Path | str | None = None,
) -> None:
    """Delete all ChromaDB chunks for ``doc_id`` and verify none remain."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must not be empty or whitespace.")

    collection = get_collection(persist_directory)
    try:
        collection.delete(where={"doc_id": doc_id})
    except Exception as exc:
        raise VectorStoreError(
            "Failed to delete document chunks from ChromaDB."
        ) from exc

    remaining = get_indexed_count(doc_id=doc_id, persist_directory=persist_directory)
    if remaining > 0:
        raise VectorStoreError(
            f"Incomplete ChromaDB deletion: {remaining} chunk(s) remain for document."
        )


def delete_chunk_ids(
    chunk_ids: Sequence[str],
    persist_directory: Path | str | None = None,
) -> None:
    """Delete specific chunk IDs from ChromaDB in batches."""
    if not chunk_ids:
        return

    collection = get_collection(persist_directory)
    for start in range(0, len(chunk_ids), DEFAULT_BATCH_SIZE):
        batch = list(chunk_ids[start : start + DEFAULT_BATCH_SIZE])
        try:
            collection.delete(ids=batch)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to delete stale chunk IDs from ChromaDB."
            ) from exc


def query_chunks(
    query_embedding: Sequence[float],
    k: int = 3,
    doc_id: str | None = None,
    persist_directory: Path | str | None = None,
) -> list[dict[str, str | int | float]]:
    """Query the nearest chunks in ChromaDB, optionally filtered by ``doc_id``."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")

    validated_query = _validate_vector(query_embedding)
    collection = get_collection(persist_directory)

    try:
        total_count = collection.count()
    except Exception as exc:
        raise VectorStoreError("Failed to inspect ChromaDB collection count.") from exc

    if total_count == 0:
        return []

    if doc_id is not None:
        doc_count = get_indexed_count(doc_id=doc_id, persist_directory=persist_directory)
        if doc_count == 0:
            return []
        n_results = min(k, doc_count)
        where_filter: dict[str, str] | None = {"doc_id": doc_id}
    else:
        n_results = min(k, total_count)
        where_filter = None

    try:
        raw = collection.query(
            query_embeddings=[validated_query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise VectorStoreError("Failed to query ChromaDB vector index.") from exc

    documents_list = (raw.get("documents") or [[]])[0]
    metadatas_list = (raw.get("metadatas") or [[]])[0]
    distances_list = (raw.get("distances") or [[]])[0]

    results: list[dict[str, str | int | float]] = []
    for text, meta, distance in zip(documents_list, metadatas_list, distances_list):
        if meta is None:
            continue
        # Chroma cosine distance = 1 - cosine_similarity.
        similarity = max(-1.0, min(1.0, 1.0 - float(distance)))
        results.append(
            {
                "doc_id": str(meta["doc_id"]),
                "title": str(meta["title"]),
                "chunk_index": int(meta["chunk_index"]),  # type: ignore[arg-type]
                "text": str(text),
                "start_char": int(meta["start_char"]),  # type: ignore[arg-type]
                "end_char": int(meta["end_char"]),  # type: ignore[arg-type]
                "score": similarity,
            }
        )

    results.sort(
        key=lambda item: (
            -float(item["score"]),
            str(item["doc_id"]),
            int(item["chunk_index"]),
        )
    )
    return results[:k]


def get_indexed_count(
    doc_id: str | None = None,
    persist_directory: Path | str | None = None,
) -> int:
    """Return total indexed chunk count, or count for a specific ``doc_id``."""
    collection = get_collection(persist_directory)
    try:
        if doc_id is None:
            return int(collection.count())
        result = collection.get(where={"doc_id": doc_id}, include=[])
        return len(result.get("ids") or [])
    except Exception as exc:
        raise VectorStoreError("Failed to count indexed chunks in ChromaDB.") from exc


def get_indexed_ids(persist_directory: Path | str | None = None) -> set[str]:
    """Return the set of chunk IDs currently stored in ChromaDB."""
    collection = get_collection(persist_directory)
    try:
        result = collection.get(include=[])
        return set(result.get("ids") or [])
    except Exception as exc:
        raise VectorStoreError("Failed to list indexed chunk IDs from ChromaDB.") from exc
