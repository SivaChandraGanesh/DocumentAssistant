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
import urllib.parse

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.client import SharedSystemClient
from chromadb.api.models.Collection import Collection

import embeddings

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_DIR = BASE_DIR / "data" / "chroma"
CHROMA_DIR_ENV_VAR = "DOCUMENT_ASSISTANT_CHROMA_DIR"
CHROMA_SERVER_URL_ENV_VAR = "CHROMA_SERVER_URL"
APPROVED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
COLLECTION_NAME = "chunks"
DEFAULT_BATCH_SIZE = 100

_store_lock = threading.Lock()
_client_cache: dict[tuple[str, str], ClientAPI] = {}
_collection_cache: dict[tuple[str, str], Collection] = {}


def _resolve_server_url() -> str | None:
    """Return validated local Chroma HTTP server URL if ``CHROMA_SERVER_URL`` is set."""
    raw = os.environ.get(CHROMA_SERVER_URL_ENV_VAR, "").strip()
    if not raw:
        return None
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise VectorStoreError("CHROMA_SERVER_URL must be a valid HTTP or HTTPS URL.")
    if parsed.username is not None or parsed.password is not None:
        raise VectorStoreError("CHROMA_SERVER_URL must not contain embedded credentials.")
    if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
        raise VectorStoreError(
            "CHROMA_SERVER_URL must not include paths, query strings, or fragments."
        )
    hostname = (parsed.hostname or "").lower()
    if hostname not in APPROVED_LOOPBACK_HOSTS:
        raise VectorStoreError(
            f"External Chroma host '{hostname or 'unknown'}' is blocked. "
            "Only local loopback hosts (127.0.0.1, localhost, ::1) are allowed."
        )
    return raw.rstrip("/")


def is_http_mode() -> bool:
    """Return True when ``CHROMA_SERVER_URL`` is configured for multi-process access."""
    return _resolve_server_url() is not None


def _client_key(
    persist_directory: Path | str | None = None,
) -> tuple[str, str, Path | None]:
    """Resolve whether to use HTTP client mode or embedded PersistentClient mode."""
    if persist_directory is None:
        server_url = _resolve_server_url()
        if server_url is not None:
            return "http", server_url, None
    resolved_dir = resolve_chroma_dir(persist_directory)
    return "embedded", str(resolved_dir), resolved_dir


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
    """Return a cached Chroma HttpClient (when CHROMA_SERVER_URL is set) or PersistentClient."""
    mode, target, resolved_dir = _client_key(persist_directory)
    cache_key = (mode, target)
    with _store_lock:
        cached = _client_cache.get(cache_key)
        # If an embedded storage folder was deleted externally, discard stale handles.
        if (
            mode == "embedded"
            and cached is not None
            and resolved_dir is not None
            and not resolved_dir.exists()
        ):
            _stop_client(cached)
            _client_cache.pop(cache_key, None)
            _collection_cache.pop(cache_key, None)
            try:
                SharedSystemClient.clear_system_cache()
            except Exception:
                pass
            cached = None

        if cached is None:
            try:
                if mode == "http":
                    parsed = urllib.parse.urlparse(target)
                    host = parsed.hostname or "127.0.0.1"
                    ssl = parsed.scheme == "https"
                    port = parsed.port or (443 if ssl else 80)
                    cached = chromadb.HttpClient(host=host, port=port, ssl=ssl)
                else:
                    assert resolved_dir is not None
                    resolved_dir.mkdir(parents=True, exist_ok=True)
                    cached = chromadb.PersistentClient(path=str(resolved_dir))
                _client_cache[cache_key] = cached
            except Exception as exc:
                raise VectorStoreError(
                    "Failed to initialize ChromaDB client."
                ) from exc
        return cached


def parse_chunk_id(chunk_id: str) -> tuple[str, int]:
    """Parse and validate a canonical ``doc_id:chunk_index`` ChromaDB chunk ID."""
    if not isinstance(chunk_id, str) or ":" not in chunk_id:
        raise VectorStoreError(
            "Incompatible legacy or malformed ChromaDB chunk ID detected "
            "(expected 'doc_id:chunk_index'). Back up and rebuild data/chroma."
        )
    doc_id, index_str = chunk_id.rsplit(":", 1)
    if (
        not doc_id.strip()
        or not index_str
        or not index_str.isascii()
        or not index_str.isdigit()
    ):
        raise VectorStoreError(
            "Malformed ChromaDB chunk ID detected "
            "(expected 'doc_id:chunk_index' with a non-negative integer index)."
        )
    return doc_id, int(index_str)


def _verify_chunk_id_format(collection: Collection) -> None:
    """Reject collections containing legacy or malformed chunk IDs."""
    try:
        existing = collection.get(include=[])
    except Exception as exc:
        raise VectorStoreError("Failed to inspect existing ChromaDB chunk IDs.") from exc

    for chunk_id in existing.get("ids") or []:
        parse_chunk_id(chunk_id)


def get_collection(persist_directory: Path | str | None = None) -> Collection:
    """Return the persistent ``chunks`` collection configured for cosine distance."""
    mode, target, resolved_dir = _client_key(persist_directory)
    cache_key = (mode, target)
    with _store_lock:
        cached = _collection_cache.get(cache_key)
        if cached is not None and (mode == "http" or (resolved_dir is not None and resolved_dir.exists())):
            return cached

    client = get_client(persist_directory)
    with _store_lock:
        cached = _collection_cache.get(cache_key)
        if cached is not None and (mode == "http" or (resolved_dir is not None and resolved_dir.exists())):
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
        _collection_cache[cache_key] = collection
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

    ids_list = (raw.get("ids") or [[]])[0]
    documents_list = (raw.get("documents") or [[]])[0]
    metadatas_list = (raw.get("metadatas") or [[]])[0]
    distances_list = (raw.get("distances") or [[]])[0]

    if not (
        len(ids_list) == len(documents_list) == len(metadatas_list) == len(distances_list)
    ):
        raise VectorStoreError(
            "Malformed ChromaDB query response: mismatched result array lengths."
        )

    results: list[dict[str, str | int | float]] = []
    required_keys = ("doc_id", "chunk_index", "title", "start_char", "end_char")
    for chunk_id, text, meta, distance in zip(
        ids_list, documents_list, metadatas_list, distances_list
    ):
        parsed_doc_id, parsed_chunk_index = parse_chunk_id(chunk_id)
        if not isinstance(meta, Mapping) or not all(key in meta for key in required_keys):
            raise VectorStoreError(
                "Malformed ChromaDB chunk metadata: missing required fields."
            )
        if not isinstance(text, str):
            raise VectorStoreError("Malformed ChromaDB chunk document text.")

        meta_doc_id = meta["doc_id"]
        meta_chunk_index = meta["chunk_index"]
        meta_title = meta["title"]
        meta_start_char = meta["start_char"]
        meta_end_char = meta["end_char"]

        if (
            not isinstance(meta_doc_id, str)
            or isinstance(meta_chunk_index, bool)
            or not isinstance(meta_chunk_index, int)
            or not isinstance(meta_title, str)
            or isinstance(meta_start_char, bool)
            or not isinstance(meta_start_char, int)
            or isinstance(meta_end_char, bool)
            or not isinstance(meta_end_char, int)
            or meta_start_char < 0
            or meta_end_char < meta_start_char
        ):
            raise VectorStoreError(
                "Malformed ChromaDB chunk metadata: invalid field types or offsets."
            )
        if meta_doc_id != parsed_doc_id or meta_chunk_index != parsed_chunk_index:
            raise VectorStoreError(
                "Mismatched ChromaDB chunk ID and metadata detected."
            )

        distance_value = float(distance)
        if not math.isfinite(distance_value):
            raise VectorStoreError(
                "Non-finite distance returned from ChromaDB query."
            )

        # Chroma cosine distance = 1 - cosine_similarity.
        similarity = max(-1.0, min(1.0, 1.0 - distance_value))
        results.append(
            {
                "chunk_id": chunk_id,
                "doc_id": meta_doc_id,
                "title": meta_title,
                "chunk_index": meta_chunk_index,
                "text": text,
                "start_char": meta_start_char,
                "end_char": meta_end_char,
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


def get_indexed_ids(
    persist_directory: Path | str | None = None,
    doc_id: str | None = None,
) -> set[str]:
    """Return indexed chunk IDs in ChromaDB, optionally filtered to one ``doc_id``."""
    collection = get_collection(persist_directory)
    try:
        if doc_id is None:
            result = collection.get(include=[])
        else:
            result = collection.get(where={"doc_id": doc_id}, include=[])
        return set(result.get("ids") or [])
    except Exception as exc:
        raise VectorStoreError("Failed to list indexed chunk IDs from ChromaDB.") from exc
