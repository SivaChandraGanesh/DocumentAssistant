# Checkpoint 2 Learning Notes (December 7)

These notes explain the new concepts introduced in Checkpoint 2 (**File Uploads and Validation**) for you to study and review at your own pace.

---

## 1. File Uploads and `multipart/form-data`

- In Checkpoint 1, `POST /documents` sent plain **JSON** (`application/json`). JSON works well for small strings, but it is awkward for uploading files directly from a browser or client.
- When you upload a file over HTTP, clients use **`multipart/form-data`**.
- `multipart/form-data` splits the HTTP request body into separated sections using a boundary string. Each section has its own headers (like the field name `file` and original `filename`) followed by the raw file bytes.
- FastAPI uses the **`python-multipart`** package under the hood to parse `multipart/form-data` requests. Without `python-multipart`, FastAPI cannot accept `UploadFile` or `Form` parameters.

---

## 2. `UploadFile` in FastAPI

- `UploadFile` is FastAPI's representation of an uploaded file.
- Key properties and methods used in `main.py`:
  - `file.filename`: The original filename sent by the client (for example, `"notes.md"`). Because clients can send paths like `"../../secret.txt"`, `Path(file.filename or "").name` strips directory parts and keeps only the base filename safely.
  - `await file.read(n)`: Asynchronously reads up to `n` bytes from the uploaded file.
  - `await file.close()`: Closes the underlying file handle/buffer so system resources are released promptly (placed inside a `finally:` block so it always runs, even when validation raises an error).
- **Why bounded reads (`MAX_FILE_SIZE_BYTES + 1`) matter**: Calling `await file.read()` with no argument reads the entire file into RAM at once—if someone uploads a 2 GB file, your server could run out of memory before rejecting it. Reading at most `MAX_FILE_SIZE_BYTES + 1` bytes lets us detect oversized files immediately while capping memory usage at ~5 MB.

---

## 3. `async` and `await`

- `async def upload_document(...)` defines an **asynchronous coroutine function**.
- File I/O (reading uploaded bytes from disk/network buffers) involves waiting. Using `await file.read(...)` and `await file.close()` allows the ASGI event loop (Uvicorn) to handle other incoming requests while waiting on I/O, rather than blocking the entire worker thread.
- Rule of thumb: You can only use `await` inside a function declared with `async def`.

---

## 4. Bytes (`bytes`) vs Strings (`str`)

- Files on disk and over the network are sequences of raw numbers (`0` to `255`), represented in Python as **`bytes`** (for example, `b"hello"`).
- Human-readable text in Python is a sequence of Unicode characters, represented as **`str`** (for example, `"hello 世界 🚀"`).
- Note the difference in length: `"🚀"` is **1 character** in `str` (`len("🚀") == 1`), but takes **4 bytes** in UTF-8 (`len("🚀".encode("utf-8")) == 4`).
- In `POST /documents/upload`, `file.read(...)` returns `bytes`, and `extract_text()` converts those `bytes` into `str` so `character_count` counts characters (`len(text)`), not raw byte count.

---

## 5. UTF-8 Encoding

- **UTF-8** is the universal standard encoding that maps Unicode characters (English letters, accents like `é`, emojis like `🚀`, scripts like `世界`) to bytes.
- Calling `data.decode("utf-8")` translates raw `bytes` into a Python `str`.
- If a file contains arbitrary binary data (like a `.jpg` image or corrupted bytes like `\xff\xfe`) that is not valid UTF-8, Python raises `UnicodeDecodeError`.
- In our design, `extract.py` lets `UnicodeDecodeError` propagate so the API endpoint in `main.py` can catch it explicitly and return a clear `400 Bad Request` error message.

---

## 6. Custom Python Exceptions

- In `extract.py`, we defined:
  ```python
  class UnsupportedFileType(Exception):
      """Raised when an uploaded file has an unsupported file extension."""
  ```
- Inheriting from `Exception` creates a domain-specific error type.
- Why create a custom exception instead of returning `None` or raising generic `ValueError`?
  - It separates **business/extraction logic** (`extract.py` doesn't need to know about HTTP or FastAPI) from **HTTP error mapping** (`main.py` catches `UnsupportedFileType` and translates it to HTTP `415`).
  - It prevents accidentally catching unrelated `ValueError`s from other parts of the code.

---

## 7. HTTP Status Codes `400`, `413`, and `415`

| Status Code | Name | Meaning in DocumentAssistant |
|---|---|---|
| `400` | Bad Request | The uploaded file is empty (`0` bytes), has no valid filename, or contains invalid UTF-8 bytes. |
| `413` | Content Too Large | The uploaded file exceeds the `5 MB` (`5,242,880` bytes) maximum size limit. |
| `415` | Unsupported Media Type | The uploaded file extension is not supported (anything other than `.txt` or `.md`). |
| `422` | Unprocessable Content | FastAPI's automatic validation error when the required `file` form field is missing. |

---

## 8. Suggested Follow-Up Study Questions

1. Why does `len(data)` (bytes) sometimes differ from `len(text)` (characters) for Unicode files?
2. What happens if a server uses `await file.read()` without a byte limit on a 1 GB upload?
3. Why does `extract.py` avoid importing `HTTPException` from FastAPI?
4. Why is `Path(filename).name` safer than trusting `file.filename` directly if files were ever written to disk?
