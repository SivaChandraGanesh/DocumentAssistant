# Checkpoint 3 Learning Notes (December 8)

These notes explain the database, persistence, and PDF extraction concepts introduced in Checkpoint 3 for you to study later.

---

## 1. SQLite and Relational Databases

- A **relational database** stores structured data in tables made of rows and columns, surviving server restarts on disk.
- **SQLite** (`sqlite3` in Python's standard library) is an embedded, serverless database that stores an entire database in a single file (such as `data/documents.db`).
- Unlike PostgreSQL or MySQL, SQLite does not require running a separate database server process, making it ideal for local development and single-node prototypes.

---

## 2. Tables, Rows, and Columns

In `db.py`, the `documents` table defines five columns:

| Column | Type | Meaning |
|---|---|---|
| `id` | `TEXT PRIMARY KEY` | Unique UUID string (`uuid4().hex`) identifying each document |
| `title` | `TEXT NOT NULL` | Display title (provided via JSON or taken from the sanitized filename) |
| `filename` | `TEXT` | Original sanitized filename for uploaded files, or `NULL` (`None`) for JSON-created documents |
| `text` | `TEXT NOT NULL` | Full document content or extracted text |
| `created_at` | `TEXT NOT NULL` | UTC creation timestamp formatted as an ISO-8601 string |

Each saved document is one **row** in the `documents` table.

---

## 3. `PRIMARY KEY` and `NULL` Constraints

- **`PRIMARY KEY`**: Guarantees that every row's `id` is unique and not null, and lets SQLite look up rows by `id` very quickly.
- **`NOT NULL`**: Prevents SQLite from inserting a row if that required field is missing or `NULL` (`None`).
- **Nullable columns**: Omitting `NOT NULL` (as on `filename TEXT`) explicitly allows `NULL` when a document was created from JSON rather than an uploaded file.

---

## 4. Core SQL Operations (`CREATE TABLE`, `INSERT`, `SELECT`, `UPDATE`, `DELETE`, and Indexes)

- **`CREATE TABLE IF NOT EXISTS ...`**: Creates the table on first run and safely does nothing on subsequent runs so existing records are preserved.
- **`INSERT INTO table (cols...) VALUES (?, ...)`**: Adds a new row.
- **`SELECT cols... FROM table WHERE ... ORDER BY ...`**: Reads rows. Notice `list_documents()` selects only `id, title, created_at` instead of `SELECT *` so large `text` bodies are not loaded needlessly when listing documents.
- **`UPDATE table SET col = ? WHERE id = ?`** (not yet needed in Checkpoint 3): Modifies existing rows matching the `WHERE` condition.
- **`DELETE FROM table WHERE id = ?`** (not yet needed in Checkpoint 3): Removes specific rows.
- **Indexes** (`CREATE INDEX IF NOT EXISTS ...`): Separate lookup structures (like a book's index) that speed up filtering/sorting on non-primary-key columns (`created_at`, `status`, etc.) when tables grow large.

---

## 5. Parameterized Queries and SQL Injection Prevention

- **Never** build SQL strings using f-strings or string concatenation (`f"... WHERE id = '{doc_id}'"`). If a user passes `"'; DROP TABLE documents; --"`, string concatenation could execute unintended SQL commands (**SQL injection**).
- Always use `?` placeholders in `sqlite3`:
  ```python
  conn.execute("SELECT id, title, text FROM documents WHERE id = ?", (doc_id,))
  ```
- SQLite treats the placeholder value strictly as literal data, never as executable SQL syntax. (Remember to write `(doc_id,)` with a trailing comma because a 1-element tuple in Python needs that comma!)

---

## 6. Transactions and `commit()`

- A **transaction** groups one or more SQL writes so they either all succeed together or all roll back cleanly if an error occurs.
- In Python's `sqlite3`, calling `with conn:` starts a transaction block:
  - If the block completes without errors, `conn.commit()` is called automatically.
  - If an exception occurs inside the block, `conn.rollback()` undoes partial changes.

---

## 7. Connection Management

- **Important Python `sqlite3` rule**: Using `with sqlite3.connect(path) as conn:` manages transactions (`commit`/`rollback`), **not** closing the connection!
- To avoid leaking file handles and to avoid sharing a single SQLite connection across FastAPI worker threads, `db.py` uses a context manager `_get_connection()` that opens a fresh connection per operation, enters `with conn:`, and always runs `conn.close()` inside `finally:`.
- Also notice `DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "documents.db"` anchors the database path to `db.py`'s location rather than `os.getcwd()`, so the same database file is found regardless of which folder Uvicorn is started from.

---

## 8. UTC Timestamps

- Storing local time causes confusion across timezones and daylight saving shifts.
- `datetime.now(timezone.utc).isoformat()` generates an unambiguous **UTC ISO-8601 timestamp** (e.g., `2026-12-10T15:58:16.068183+00:00`) that sorts cleanly as text in `ORDER BY created_at DESC`.

---

## 9. FastAPI `lifespan`

- `@asynccontextmanager async def lifespan(app: FastAPI):` lets you run startup code before the `yield` (such as `db.init_db()`) and optional shutdown cleanup after the `yield`.
- Passing `lifespan=lifespan` to `FastAPI(...)` ensures the `data/` directory and `documents` table exist before the first HTTP request arrives.
- Also in `main.py`, `run_in_threadpool(...)` runs synchronous CPU/disk work (`extract_text` and `db.save_document`) inside FastAPI's worker threadpool so the `async def upload_document` event loop stays responsive.

---

## 10. `BytesIO` and PDF Text Extraction

- `UploadFile.read(...)` gives us raw PDF **`bytes`** in memory without saving files to disk.
- `pypdf.PdfReader(...)` expects a file-like object with `.read()` and `.seek()`. Wrapping the bytes in `BytesIO(data)` turns an in-memory `bytes` buffer into a file-like stream.
- PDFs do not store plain paragraphs like `.txt` files—they store page drawing instructions. `reader.pages` lets us iterate through each page in order and call `page.extract_text()`.
- Some PDFs are **scanned images** (no text instructions) or **encrypted** or **corrupted**. `extract.py` handles empty/blank pages, catches `pypdf` errors cleanly, and raises `PDFExtractionError` so the API returns a safe `400 Bad Request` without leaking internal Python tracebacks.
