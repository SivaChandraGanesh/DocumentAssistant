# Checkpoint 4 Learning Notes (December 9)

These notes explain the text chunking, relational schema, transaction, and automated testing concepts introduced in Checkpoint 4 for your future study.

---

## 1. Why RAG Requires Document Chunking

- Large documents (like multi-page PDFs or long Markdown notes) often exceed the context limits of embedding models or waste LLM context tokens when searched as a single giant block.
- Even when an entire document fits, embedding a 20-page document into one vector averages many unrelated topics together, making search imprecise.
- **Chunking** splits a long document into focused, overlapping pieces so later checkpoints can embed and retrieve only the most relevant sections for a user's question.

---

## 2. Fixed-Size vs Paragraph-Based Chunking

- **Fixed-size character chunking** (`chunking.py`) splits text strictly every `size - overlap` characters using predictable slice boundaries `[start_char:end_char]`.
  - Pros: Simple, fast, guaranteed maximum chunk length, exact character offsets, never fails on text without blank lines.
  - Cons: Can cut in the middle of a sentence or word.
- **Paragraph-based chunking** (seen in the reference repository) groups text by `\n\n` separators first.
  - Pros: Respects natural paragraph breaks when paragraphs are short.
  - Cons: Can exceed `size` if one paragraph is very long, and character offset tracking becomes trickier when rejoining separators.

---

## 3. Chunk Size and Overlap Trade-Offs

- **Chunk size (`1000` chars)**:
  - Too small (e.g., `100` chars): Loses surrounding context and creates too many chunks.
  - Too large (e.g., `5000` chars): Mixes multiple topics in one chunk, diluting search relevance.
- **Chunk overlap (`200` chars)**:
  - Without overlap (`overlap=0`), an important sentence split right across character `1000` gets cut in half across two separate chunks.
  - Overlap repeats the trailing `200` characters of chunk `N` at the start of chunk `N+1` so boundary context survives.
  - Too much overlap increases storage and embedding work without adding much new information.

---

## 4. Python Slicing

- Python string slicing `text[start:end]` extracts characters starting at `start` (inclusive) up to, but **not including**, `end` (exclusive).
- Slicing never crashes if `end` exceeds `len(text)`, though using `end_char = min(start_char + size, len(text))` keeps the stored `end_char` value accurate and equal to `start_char + len(chunk_text)`.
- Slicing a Python `str` operates on **Unicode characters (code points)**, not raw UTF-8 bytes—so multi-byte characters like `🚀` or `世界` are never torn in half!

---

## 5. Character Offsets (`start_char` and `end_char`)

- Storing `start_char` (inclusive) and `end_char` (exclusive) lets the application trace any retrieved chunk back to its exact position in the original `documents.text`.
- Because `chunk_text()` never strips spaces or rewrites newlines, `original_text[chunk["start_char"]:chunk["end_char"]] == chunk["text"]` is always `True`.

---

## 6. Why the 2,500-Character Example Includes a Short, Fully Overlapping Final Chunk

- With `size = 1000` and `overlap = 200`, the step size is `step = size - overlap = 800`.
- Starting at `0` and stepping by `800` across `2,500` characters produces starting positions:
  - Chunk `0`: `0` -> `[0:1000]` (`1000` chars)
  - Chunk `1`: `800` -> `[800:1800]` (`1000` chars; overlaps `800:1000` with chunk 0)
  - Chunk `2`: `1600` -> `[1600:2500]` (`900` chars; overlaps `1600:1800` with chunk 1)
  - Chunk `3`: `2400` -> `[2400:2500]` (`100` chars; all `100` chars overlap `2400:2500` with the end of chunk 2)
- Because `range(0, 2500, 800)` includes `2400` (since `2400 < 2500`), a short final slice of `100` characters is produced at `start_char = 2400`, matching the explicit project specification.
- Notice also why `if text_length <= size:` is checked first: when a document is `1,000` characters (equal to `size`), `len(text) <= size` returns a single chunk `[0:1000]` instead of unnecessarily stepping to `800`.

---

## 7. Composite Primary Keys and Foreign Keys

- **Composite primary key**: `PRIMARY KEY (doc_id, chunk_index)` in the `chunks` table means the *pair* `(doc_id, chunk_index)` uniquely identifies each chunk row:
  - Multiple documents can each have `chunk_index = 0`, `1`, `2`...
  - The same document cannot have two chunks with the same `chunk_index`.
- **Foreign key**: `FOREIGN KEY (doc_id) REFERENCES documents (id)` enforces **referential integrity**—you cannot insert an orphan chunk whose `doc_id` does not exist in `documents`.
- **Important SQLite detail**: SQLite disables foreign key checks by default on new connections! `db.py` executes `PRAGMA foreign_keys = ON;` inside `_get_connection()` on every connection so foreign keys are always enforced.

---

## 8. `executemany()`

- Inserting `6,554` chunks from a 5 MB document using 6,554 separate `conn.execute(...)` calls works, but `conn.executemany(sql, list_of_tuples)` compiles the SQL statement once and executes it across all parameter tuples cleanly and efficiently in a single batch.

---

## 9. Database Transactions (Atomicity)

- In `save_document()`, inserting the row into `documents` and calling `executemany()` for `chunks` happen inside the **same** `with conn:` transaction block.
- **Atomicity ("all or nothing")**: If chunk insertion fails (for example, an `IntegrityError`), SQLite rolls back the entire transaction so no half-created document without chunks is left behind in `documents`.

---

## 10. Pytest and Test-Driven Development (TDD)

- **TDD ("red -> green -> refactor")**:
  1. Write unit tests (`tests/test_chunking.py`) describing expected behavior and edge cases *before* writing `chunking.py`.
  2. Run `pytest` and observe the expected failure (`ModuleNotFoundError: No module named 'chunking'`).
  3. Implement `chunking.py` until all tests pass.
- **Fixtures and isolation (`tmp_path`, `monkeypatch`)**:
  - `pytest`'s built-in `tmp_path` gives every test a clean temporary folder, and `monkeypatch.setenv("DOCUMENT_ASSISTANT_DB_PATH", ...)` points the app at a temporary database so tests never touch your real `data/documents.db`.
- **`FastAPI TestClient`**: Uses `httpx` to call FastAPI endpoints in-process (including running `lifespan` when wrapped in `with TestClient(app) as client:`) without needing to manually manage network ports for unit/integration tests.
