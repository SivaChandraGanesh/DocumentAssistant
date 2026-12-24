# Checkpoint 5 Learning Notes (December 10)

These notes explain the machine learning, vector math, and semantic search concepts introduced in Checkpoint 5 for your future study.

---

## 1. Embeddings

- Computers cannot directly compare the *meaning* of two sentences using exact string equality or simple keyword matching (`"car"` vs `"automobile"`).
- An **embedding** is a fixed-length list of floating-point numbers (a vector) produced by a neural network that captures the semantic meaning of text.
- Texts with similar meanings produce vectors pointing in similar directions in vector space, even if they share few exact words.

---

## 2. Vector Dimensions

- `sentence-transformers/all-MiniLM-L6-v2` maps every text input—whether 5 words or 150 words—into a vector of exactly **384 numbers** (`EMBEDDING_DIMENSION = 384`).
- You can only compute similarity between vectors that have the **same dimension** and were created by the **same embedding model**; mixing vectors from different models produces meaningless scores.

---

## 3. Sentence Transformers

- **Sentence Transformers** (`sentence-transformers`) is a Python library built on PyTorch and Hugging Face Transformers optimized for encoding sentences and paragraphs into dense embeddings.
- `all-MiniLM-L6-v2` is compact (~90 MB), fast on CPU, free to run locally without external API keys, and outputs L2-normalized vectors when `normalize_embeddings=True` is passed.

---

## 4. Batching

- Encoding chunks one by one inside a loop wastes Python/PyTorch overhead.
- Passing a list of texts with `batch_size=32` lets PyTorch process 32 chunks together using vectorized CPU operations, dramatically speeding up document ingestion and legacy backfill while keeping memory bounded.

---

## 5. NumPy Arrays

- Plain Python `list[float]` objects are easy to serialize to JSON and store in SQLite, but slow for element-wise numerical math.
- **NumPy** (`numpy.ndarray`) stores numbers in contiguous memory blocks and runs fast C-compiled linear algebra operations—such as comparing a 384-D query vector against thousands of stored 384-D chunk vectors in a single matrix operation (`matrix @ query_vec`).

---

## 6. Dot Products

- For two vectors $a = [a_1, \dots, a_n]$ and $b = [b_1, \dots, b_n]$, their **dot product** is:
  $$a \cdot b = \sum_{i=1}^{n} a_i b_i$$
- Implemented in NumPy as `np.dot(a, b)` (or `matrix @ query_vec` for a 2D matrix against a 1D query vector).

---

## 7. Vector Norms

- The **L2 norm** (Euclidean length) of a vector $a$ is:
  $$\|a\| = \sqrt{\sum_{i=1}^{n} a_i^2}$$
- Implemented in NumPy as `np.linalg.norm(a)` (or `np.linalg.norm(matrix, axis=1)` for each row in a matrix).
- A **normalized (unit) vector** has $\|a\| = 1.0$. A **zero-norm vector** ($[0, 0, \dots, 0]$) has $\|a\| = 0$, which cannot be divided by safely.

---

## 8. Cosine Similarity

- Cosine similarity measures the cosine of the angle between two vectors, independent of magnitude:
  $$\text{cosine\_similarity}(a, b) = \frac{a \cdot b}{\|a\| \|b\|}$$
- Range of values:
  - `1.0`: Identical direction (maximum semantic similarity)
  - `0.0`: Orthogonal (unrelated)
  - `-1.0`: Opposite direction
- Notice `search.py` validates non-zero norms, matching dimensions, and finite values (`np.isfinite`) so `NaN` or `Inf` never corrupt rankings.

---

## 9. Semantic Search

- Unlike keyword search (which requires exact words to match), **semantic search** embeds both document chunks (at upload/ingest time) and the user's question (at query time) into the same vector space, then ranks chunks by cosine similarity.
- For example, asking `"Which planet is famous for its rings?"` matches text describing Saturn's planetary ring system with a much higher similarity score (`0.622286`) than machine learning text (`0.046623` or lower).

---

## 10. Top-`k` Retrieval & Deterministic Tie-Breaking

- Rather than returning every chunk in the database, `search(question, k=3)` sorts chunks by descending `score` and slices `[:k]`.
- If two chunks happen to have identical similarity scores, sorting by `(-score, doc_id, chunk_index)` guarantees consistent, repeatable ordering.

---

## 11. JSON Serialization vs Pickle

- We store each 384-D vector in SQLite's `TEXT` column using `json.dumps(vector)` and read it back using `json.loads(raw_json)`.
- Why JSON instead of Python `pickle`?
  - JSON is human-readable, language-independent, and safe to parse (deserializing untrusted `pickle` data can execute arbitrary code).

---

## 12. Model Loading and Caching

- Loading a neural network from disk takes hundreds of milliseconds to seconds.
- `embeddings.py` uses **lazy singleton caching** with a `threading.Lock`: the model is loaded only on the first inference call and then reused across all future requests without re-loading.
- Hugging Face Hub caches downloaded model files under your user profile (`~/.cache/huggingface/hub`), never inside the Git repository.

---

## 13. Embedding Model Limitations

- **Token truncation**: `all-MiniLM-L6-v2` has a maximum sequence length of `256` tokens. Extra tokens in unusually dense chunks are silently truncated by the tokenizer.
- **Brute-force scaling**: Scanning every SQLite chunk row works well for hundreds or a few thousand chunks, whereas millions of chunks would eventually require an Approximate Nearest Neighbor (ANN) vector index.
- **Retrieval != Answer Generation**: Semantic search locates the most relevant chunks, which is the retrieval half of RAG; generating natural language answers from those chunks using an LLM is a separate step beyond Checkpoint 5.
