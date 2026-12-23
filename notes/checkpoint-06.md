# Checkpoint 6 Learning Notes (December 11)

These notes explain the vector database, HNSW indexing, metadata filtering, and dual-store synchronization concepts introduced in Checkpoint 6 for your future study.

---

## 1. Vector Databases

- In Checkpoint 5, `search.py` loaded **all** chunk embeddings from SQLite into RAM and multiplied them against the query vector on every search (**brute-force scan**).
- A **vector database** (such as ChromaDB) stores embeddings specifically for similarity search, keeps an index structure on disk/memory, supports metadata filtering, and retrieves nearest neighbors efficiently without scanning every row in Python on each request.

---

## 2. ChromaDB Clients and Collections

- **`chromadb.PersistentClient(path=...)`**: Connects to a local directory (such as `data/chroma`) and persists vectors, documents, and metadata to disk across server restarts—without needing a separate database server or cloud API key.
- **Collection (`client.get_or_create_collection(name="chunks", ...)`)**: Similar to a table in SQLite, a collection groups vector records sharing the same embedding model, dimension (`384`), and distance metric (`"hnsw:space": "cosine"`).
- **Explicit embeddings (`embedding_function=None`)**: By passing our own `all-MiniLM-L6-v2` vectors directly into `upsert()` and `query()`, we keep full control over the model and ensure SQLite and ChromaDB share the exact same vector space.

---

## 3. Vector Indexes

- Storing vectors in an index lets the database organize vectors geometrically so queries examine only nearby regions of vector space instead of comparing against every single vector linearly.

---

## 4. Approximate Nearest-Neighbor (ANN) Search and HNSW Concepts

- **Exact (brute-force) search** compares the query against 100% of stored vectors: guaranteed exact, $O(N)$ per query.
- **Approximate Nearest Neighbor (ANN)** trades a tiny fraction of theoretical exactness for massive speedups on large datasets.
- **HNSW (Hierarchical Navigable Small World)**: The graph-based ANN index used inside ChromaDB. Think of it like highway express lanes on top of local neighborhood roads:
  - Top layers have sparse long-range connections to jump quickly near the query region.
  - Bottom layers have dense short-range connections to refine the nearest neighbors accurately.

---

## 5. Cosine Distance vs Cosine Similarity

- **Cosine similarity** (from Checkpoint 5) ranges from `-1.0` (opposite) to `+1.0` (identical), where **higher = more similar**.
- ChromaDB's `"hnsw:space": "cosine"` returns **cosine distance**, where **lower = closer**:
  $$\text{cosine\_distance}(a, b) = 1 - \text{cosine\_similarity}(a, b)$$
- Therefore, `search.py` / `vector_store.py` converts ChromaDB's returned distance back to our familiar similarity score:
  $$\text{score} = 1.0 - \text{distance}$$
  (clamped to `[-1.0, 1.0]`). Identical vectors have `distance = 0.0` -> `score = 1.0`.

---

## 6. Metadata Filtering (`where={"doc_id": ...}`)

- Each vector entry in ChromaDB stores structured **metadata** alongside the embedding: `doc_id`, `chunk_index`, `title`, `start_char`, `end_char`.
- Passing `where={"doc_id": doc_id}` to `collection.query(...)` restricts vector search strictly to chunks belonging to that single document, returning zero chunks from unrelated documents.

---

## 7. Upserts (`collection.upsert(...)`)

- **Upsert** = **Update + Insert**.
- By giving each chunk a deterministic unique ID `f"{doc_id}_{chunk_index}"`, calling `upsert()` twice with the same chunk updates the existing record in place instead of crashing or creating duplicate vectors.

---

## 8. Persistent Storage & Dual-Store Synchronization (SQLite + ChromaDB)

- SQLite (`documents.db`) and ChromaDB (`data/chroma`) are two separate storage engines on disk—they **cannot** participate in a single atomic SQLite transaction.
- **How `DocumentAssistant` keeps them consistent**:
  1. **SQLite is the source of truth**: Every document, chunk, and 384-D embedding is committed to SQLite first with `chroma_indexed = 0`.
  2. **Derived vector index**: ChromaDB is updated next; on success, SQLite sets `chroma_indexed = 1`.
  3. **Failure handling**: If ChromaDB fails during upload, the document stays safely in SQLite (`chroma_indexed = 0`), and the API returns `503`.
  4. **Safe search & auto-recovery**: Before searching, if any chunks have `chroma_indexed = 0` or if ChromaDB has fewer entries than SQLite (for example, if `data/chroma` was deleted), `db.sync_vector_index()` replays missing entries from SQLite's already-stored embeddings—without re-running the neural network—and raises `503` instead of returning silently incomplete results if ChromaDB is still unavailable.
