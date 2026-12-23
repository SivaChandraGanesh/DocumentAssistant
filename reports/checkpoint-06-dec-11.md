# Checkpoint 6 Completion Report (December 11)

## 1. Implementation Summary

Checkpoint 6 integrates persistent local **ChromaDB** vector storage (`chromadb==1.5.9`) as the derived vector index while retaining **SQLite** as the authoritative persistent store for documents, chunks, embeddings, and synchronization state:

- Verified baseline repository state (`feature/document-assistant`, PR #1 open) and confirmed all `32` existing Pytest tests passed before changes.
- Installed `chromadb==1.5.9` in `.venv` without unnecessary dependency upgrades, verified compatibility with `fastapi==0.166.0`, `numpy==2.4.6`, and `sentence-transformers==6.3.0`, and updated `requirements.txt` and `.gitignore`.
- Created `vector_store.py` managing a persistent local ChromaDB collection named `chunks` (`data/chroma`, overridable via `DOCUMENT_ASSISTANT_CHROMA_DIR`), configured with cosine distance (`"hnsw:space": "cosine"`), explicit 384-D `all-MiniLM-L6-v2` vectors (`embedding_function=None`), batched idempotent upserts (`{doc_id}_{chunk_index}`), metadata filtering, and clean cache/handle lifecycle.
- Extended `db.py` with a non-destructive `chroma_indexed` column migration (`INTEGER NOT NULL DEFAULT 0`), `mark_chunks_indexed()`, `count_pending_vector_index()`, `count_embedded_chunks()`, and `sync_vector_index()` to backfill SQLite embeddings into ChromaDB without regenerating vectors and automatically rebuild `data/chroma` if deleted.
- Updated `main.py` to index newly created JSON documents and uploaded `.txt`/`.md`/`.pdf` files into ChromaDB immediately after saving to SQLite (returning `HTTP 503` without deleting SQLite records if ChromaDB is unavailable), and extended `POST /search` (`SearchRequest`) with optional `doc_id` filtering.
- Migrated `search.py` to query ChromaDB directly (converting cosine distance to cosine similarity via `1.0 - distance`), keeping `cosine_similarity(a, b)` for mathematical unit tests and ensuring pending/missing entries are synced or raise `VectorStoreError` rather than silently returning incomplete results.
- Created `tests/test_vector_store.py`, updated `tests/test_search.py` and `tests/test_integration.py` (`39 passed` in Pytest), and executed live 3-restart Uvicorn verification with the real `all-MiniLM-L6-v2` model.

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
│   ├── checkpoint-05.md
│   └── checkpoint-06.md
├── reports/
│   ├── checkpoint-01-dec-06.md
│   ├── checkpoint-02-dec-07.md
│   ├── checkpoint-03-dec-08.md
│   ├── checkpoint-04-dec-09.md
│   ├── checkpoint-05-dec-10.md
│   └── checkpoint-06-dec-11.md
├── tests/
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_integration.py
│   ├── test_search.py
│   └── test_vector_store.py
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
├── search.py
└── vector_store.py
```

---

## 3. New and Modified Files

| File | Action | Purpose |
|---|---|---|
| `vector_store.py` | Created | Persistent ChromaDB client/collection (`chunks`, cosine distance), batched upserts, `doc_id` filtering, and clean cache reset |
| `search.py` | Modified | Migrated `search()` to query ChromaDB with optional `doc_id` filter and SQLite consistency check; retained `cosine_similarity()` for math tests |
| `db.py` | Modified | Added `chroma_indexed` column migration, `mark_chunks_indexed()`, `count_pending_vector_index()`, `count_embedded_chunks()`, and `sync_vector_index()` |
| `main.py` | Modified | Indexed chunks in ChromaDB during `POST /documents` and `POST /documents/upload` (preserving SQLite on failure), added `doc_id` to `SearchRequest`, reset Chroma cache on lifespan exit |
| `requirements.txt` | Modified | Added `chromadb==1.5.9` |
| `.gitignore` | Modified | Excluded `chroma/`, `chroma_db/`, and `chroma_data/` directories |
| `tests/test_vector_store.py` | Created | 5 tests for collection metadata, upserts, idempotency, `doc_id` filtering, validation, reopen persistence, and directory recovery |
| `tests/test_search.py` | Modified | Adapted to isolated ChromaDB + SQLite retrieval, added `doc_id` filtering and validation tests |
| `tests/test_integration.py` | Modified | Added Checkpoint 4->6 migration/backfill, Chroma directory loss rebuild, Chroma failure + retry recovery, and HTTP `doc_id` filtering tests |
| `README.md` | Modified | Documented ChromaDB integration, dual-store responsibilities, `doc_id` filtering, recovery behavior, and updated setup/tests |
| `notes/checkpoint-06.md` | Created | Learning notes on vector DBs, HNSW, Chroma collections, metadata filtering, cosine distance vs similarity, upserts, and SQLite/Chroma sync |
| `reports/checkpoint-06-dec-11.md` | Created | This Checkpoint 6 completion report |

---

## 4. Complete `vector_store.py`

```python
"""Persistent ChromaDB vector storage layer for DocumentAssistant (Checkpoint 6).

Stores chunk embeddings generated by `embeddings.py` inside a persistent local
ChromaDB collection named ``chunks`` configured with cosine distance.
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
    """Raised when ChromaDB storage, configuration, or querying fails."""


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
        if cached is not None:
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
            ids.append(f"{doc_id}_{chunk_index}")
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
```

---

## 5. Complete Updated `search.py`

```python
"""Semantic vector similarity and ChromaDB retrieval (Checkpoint 6).

Production search queries the persistent ChromaDB ``chunks`` collection
configured with cosine distance, while keeping ``cosine_similarity`` for
learning and mathematical unit tests.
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

    # Ensure ChromaDB is synchronized with SQLite so failed/lost index entries are
    # recovered or surface VectorStoreError instead of returning incomplete results.
    pending_count = db.count_pending_vector_index(db_path=db_path)
    embedded_count = db.count_embedded_chunks(db_path=db_path)
    if pending_count > 0 or (
        embedded_count > 0
        and vector_store.get_indexed_count(persist_directory=persist_directory)
        < embedded_count
    ):
        db.sync_vector_index(db_path=db_path, persist_directory=persist_directory)

    if (
        vector_store.get_indexed_count(
            doc_id=doc_id, persist_directory=persist_directory
        )
        == 0
    ):
        return []

    query_vectors = embeddings.embed_texts([question])
    return vector_store.query_chunks(
        query_embedding=query_vectors[0],
        k=k,
        doc_id=doc_id,
        persist_directory=persist_directory,
    )
```

---

## 6. Relevant `main.py` and `db.py` Changes

### `db.py` Changes

- Added `chroma_indexed INTEGER NOT NULL DEFAULT 0` to `chunks` schema and idempotent migration (`ALTER TABLE chunks ADD COLUMN chroma_indexed INTEGER NOT NULL DEFAULT 0`).
- Added `mark_chunks_indexed()`, `count_pending_vector_index()`, `count_embedded_chunks()`, and `sync_vector_index()`.
- Updated `save_chunk_embeddings()` and `save_document()` to initialize/reset `chroma_indexed = 0` so new or backfilled embeddings are tracked durably until ChromaDB acknowledges the upsert.
- Updated `init_db()` to run `sync_vector_index()` after schema migration and embedding backfill, synchronizing any pending or missing ChromaDB entries using existing SQLite vectors without re-running model inference.

### `main.py` Changes

- Updated `lifespan` to call `vector_store.reset_cache()` on shutdown so ChromaDB releases Windows handles cleanly.
- Added helper `_index_document_chunks()` calling `vector_store.upsert_chunks()` and `db.mark_chunks_indexed()`.
- Updated `POST /documents` and `POST /documents/upload` to save in SQLite first, then index in ChromaDB (via `run_in_threadpool` for async uploads); if `VectorStoreError` occurs, returns `HTTP 503` while keeping SQLite records intact (`chroma_indexed = 0`).
- Extended `SearchRequest` with optional `doc_id: str | None = None` (plus non-blank validator) and mapped `VectorStoreError` -> `HTTP 503` in `POST /search`.

---

## 7. Updated Dependencies

`requirements.txt`:

```text
fastapi==0.166.0
uvicorn==0.56.0
python-multipart==0.0.34
pypdf==7.3.1
sentence-transformers==6.3.0
numpy==2.4.6
chromadb==1.5.9
```

`requirements-dev.txt` remained unchanged (`pytest==9.2.0`, `httpx==0.29.0`).

---

## 8. ChromaDB Collection Configuration

- **Client**: `chromadb.PersistentClient(path=str(resolved_dir))`
- **Default Storage Directory**: `DocumentAssistant/data/chroma` (CWD-independent, overridable via `DOCUMENT_ASSISTANT_CHROMA_DIR`)
- **Collection Name**: `"chunks"`
- **Collection Metadata**:
  - `"hnsw:space": "cosine"`
  - `"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"`
  - `"embedding_dimension": 384`
- **Embedding Function**: `None` (explicit 384-D `all-MiniLM-L6-v2` vectors supplied on `upsert` and `query`)
- **Chunk ID Format**: `"{doc_id}_{chunk_index}"`
- **Stored Chunk Metadata**: `doc_id`, `chunk_index`, `title`, `start_char`, `end_char`

---

## 9. Migration and Synchronization Behavior

1. **Authoritative Source vs Derived Index**: SQLite (`data/documents.db`) holds the authoritative copy of all documents, chunks, 384-D embeddings, and `chroma_indexed` status. ChromaDB (`data/chroma`) holds the derived vector index.
2. **Non-Destructive Startup Sync**: `init_db()` migrates legacy tables, backfills missing text chunks and missing embeddings in batches, then runs `sync_vector_index()`. Only chunks missing from ChromaDB (`id not in existing_ids`) or with `chroma_indexed = 0` are upserted—already-synced chunks do zero work and zero embedding regeneration.
3. **Failure & Outage Safety**:
   - If ChromaDB fails during `POST /documents` or `POST /documents/upload`, SQLite retains the document (`chroma_indexed = 0`) and returns `HTTP 503`.
   - If `POST /search` is called while `pending_count > 0` or `chroma_count < sqlite_embedded_count`, `search()` calls `db.sync_vector_index()` first; if ChromaDB is still unavailable, `POST /search` returns `HTTP 503` instead of returning incomplete search results.
   - If `data/chroma` is deleted, the next startup or search automatically rebuilds ChromaDB from SQLite's stored embeddings.

---

## 10. Actual Automated Test Results

Baseline before Checkpoint 6 changes (`.\.venv\Scripts\pytest.exe -v`):
- `32 passed in 190.20s`

Final Checkpoint 6 Pytest suite (`.\.venv\Scripts\pytest.exe -v`, using isolated SQLite + ChromaDB directories and controlled mock embeddings; real NumPy math for `cosine_similarity`):
- `tests/test_chunking.py`: `12 passed`
- `tests/test_embeddings.py`: `3 passed`
- `tests/test_integration.py`: `9 passed`
- `tests/test_search.py`: `10 passed`
- `tests/test_vector_store.py`: `5 passed`
- **Total**: **`39 passed in 80.21s`**

---

## 11. Actual Real-Model Search Results and Scores

Executed against live Uvicorn (`http://127.0.0.1:8000`) with `sentence-transformers/all-MiniLM-L6-v2` and isolated SQLite + ChromaDB directories:

- Empty index search -> `HTTP 200`, `{"results":[]}`
- Uploaded `machine_learning.txt` (`1,204` chars -> 2 chunks, `doc_id = ae14a64df5454f4b80d0d20c1257b241`, `HTTP 201`)
- Uploaded `solar_system.txt` (`1,082` chars -> 2 chunks, `doc_id = ee4ab327dea94983bc84b982c073674b`, `HTTP 201`)

### Question 1 (Default `k=3`): `"How do computers learn patterns from training data?"` -> `HTTP 200`

| Rank | `doc_id` | `title` | `chunk_index` | Chroma Cosine Score | Checkpoint 5 Brute-Force Score |
|---|---|---|---|---|---|
| 1 | `ae14a64df5454f4b80d0d20c1257b241` | `machine_learning.txt` | `0` | `0.523886` | `0.523886` |
| 2 | `ae14a64df5454f4b80d0d20c1257b241` | `machine_learning.txt` | `1` | `0.467692` | `0.467692` |
| 3 | `ee4ab327dea94983bc84b982c073674b` | `solar_system.txt` | `0` | `0.046623` | `0.046623` |

### Question 2 (Custom `k=2`): `"Which planet is famous for its rings?"` -> `HTTP 200`

| Rank | `doc_id` | `title` | `chunk_index` | Chroma Cosine Score | Checkpoint 5 Brute-Force Score |
|---|---|---|---|---|---|
| 1 | `ee4ab327dea94983bc84b982c073674b` | `solar_system.txt` | `0` | `0.622286` | `0.622286` |
| 2 | `ee4ab327dea94983bc84b982c073674b` | `solar_system.txt` | `1` | `0.456954` | `0.456954` |

---

## 12. Document Filtering Evidence

- Live `POST /search` with `{"question": "How do computers learn patterns from training data?", "k": 3, "doc_id": "ee4ab327dea94983bc84b982c073674b"}` returned `HTTP 200` with `2` chunks strictly belonging to `solar_system.txt` (`chunk_index=0` score `0.046623`, `chunk_index=1` score `0.032392`) and zero `machine_learning.txt` chunks.
- Filtered search against an empty JSON document (`Empty Doc`) returned `HTTP 200`, `{"results": []}`.
- OpenAPI schema (`GET /openapi.json`) confirmed `SearchRequest` properties `['doc_id', 'k', 'question']`.

---

## 13. Restart Persistence Evidence

1. Stopped Uvicorn server #1 after uploading `machine_learning.txt`, `solar_system.txt`, `Empty Doc`, `note.md`, and `sample.pdf`.
2. Inserted unchunked legacy document `legacy-ocean-doc` (`"Legacy Ocean Guide"`) into SQLite while offline, then started Uvicorn server #2 against the same SQLite DB and ChromaDB directory.
3. Repeated Q1 (`0.523886`, `machine_learning.txt`) and Q2 (`0.622286`, `solar_system.txt`) with identical results, and verified legacy backfilled `legacy-ocean-doc` ranked #1 for `"Where do coral reefs live in the ocean?"` (`score: 0.666730`).
4. Confirmed zero duplicate ChromaDB entries: final `sqlite_indexed=7, chroma_count=7`.

---

## 14. Index Failure and Recovery Test Results

- **Pytest failure & retry (`test_failed_chroma_indexing_preserves_sqlite_and_recovers_on_retry`)**: Simulated `VectorStoreError` during `POST /documents` -> returned `HTTP 503`, preserved SQLite doc with `count_pending_vector_index() == 1` and `chroma_count == 0`, rejected search with `HTTP 503` while outage persisted, then automatically flushed pending chunks and returned complete results (`HTTP 200`) once ChromaDB recovered.
- **Pytest directory loss rebuild (`test_chroma_directory_loss_rebuilds_from_sqlite_without_model_inference`)**: Deleted ChromaDB directory while `embed_texts` was rigged to fail if called; `db.sync_vector_index()` rebuilt `1` chunk cleanly from SQLite with zero model calls.
- **Live Server #3 directory loss rebuild**: Deleted `live_cp6_chroma` completely before Server #3 startup; Server #3 rebuilt all `7` chunks on boot and returned `0.523886` on Q1.

---

## 15. Errors Encountered and Fixes

- **No errors encountered** during implementation, Pytest (`39/39` on first run), or live 3-restart real-model verification (`exit code 0` on first run).

---

## 16. Known Limitations

- Embedding model `all-MiniLM-L6-v2` truncates inputs exceeding `256` wordpiece tokens.
- Only text-based PDFs are supported; scanned and encrypted PDFs return `HTTP 400` (OCR is out of scope).
- LLM answer generation (`POST /ask` / OpenAI completion) is intentionally not implemented in Checkpoint 6.

---

## 17. Acceptance Checklist

- [x] Verified baseline repo, branch, PR #1, reference `vector_store.py`, and 32 passing tests
- [x] Installed `chromadb==1.5.9` cleanly, updated `requirements.txt` and `.gitignore`
- [x] Created `vector_store.py` with persistent `chunks` collection, cosine distance, explicit 384-D embeddings, and `doc_id` filtering
- [x] Integrated durable SQLite `chroma_indexed` tracking, startup backfill, and directory-loss rebuild in `db.py` and `main.py`
- [x] Migrated `search.py` to ChromaDB retrieval (`1 - distance`) and added optional `doc_id` filtering on `POST /search`
- [x] Created `tests/test_vector_store.py` and updated `tests/test_search.py` & `tests/test_integration.py` (`39 passed`)
- [x] Verified real `all-MiniLM-L6-v2` search, `doc_id` filtering, legacy backfill, 3-server restart persistence, and ChromaDB directory rebuild live
- [x] Updated `README.md` and wrote `notes/checkpoint-06.md` and `reports/checkpoint-06-dec-11.md`
