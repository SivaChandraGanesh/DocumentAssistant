# Checkpoint 2 Completion Report (December 7)

## 1. Implementation Summary

Checkpoint 2 extends **DocumentAssistant** with validated multipart file uploads and separated text extraction while preserving all Checkpoint 1 endpoints and in-memory dictionary behavior:

- Installed `python-multipart==0.0.34` in `.venv` and recorded it in `requirements.txt`.
- Created `extract.py` with the custom `UnsupportedFileType` exception and `extract_text(filename: str, data: bytes) -> str` supporting `.txt` and `.md` case-insensitively with UTF-8 decoding.
- Extended `main.py` with asynchronous `POST /documents/upload` using FastAPI `UploadFile`, bounded reading (`MAX_FILE_SIZE_BYTES + 1` where `MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024`), safe filename extraction (`Path(file.filename or "").name`), guaranteed `await file.close()`, and explicit HTTP error mapping (`400`, `413`, `415`, `422`).
- Verified all upload success cases, boundary/error cases, failed-upload non-storage, filename sanitization, and Checkpoint 1 regressions against a live Uvicorn server.
- Updated `README.md` and created `notes/checkpoint-02.md` and this completion report.

---

## 2. Final Project Directory Structure

```text
DocumentAssistant/
├── .git/
├── .venv/                         (ignored by Git)
├── __pycache__/                   (ignored by Git)
├── notes/
│   ├── checkpoint-01.md
│   └── checkpoint-02.md
├── reports/
│   ├── checkpoint-01-dec-06.md
│   └── checkpoint-02-dec-07.md
├── .gitignore
├── extract.py
├── main.py
├── README.md
└── requirements.txt
```

---

## 3. New and Modified Files

| File | Action | Purpose |
|---|---|---|
| `extract.py` | Created | Defines `UnsupportedFileType` and `extract_text()` for `.txt`/`.md` UTF-8 decoding |
| `main.py` | Modified | Adds `POST /documents/upload` with bounded async read, validation, and `doc_id` + `character_count` response |
| `requirements.txt` | Modified | Adds tested dependency `python-multipart==0.0.34` |
| `README.md` | Modified | Documents supported formats, 5 MB limit, upload endpoint, error codes, Swagger UI testing, and RAM limitation |
| `notes/checkpoint-02.md` | Created | Beginner learning notes for multipart uploads, `UploadFile`, `async`/`await`, bytes vs strings, UTF-8, custom exceptions, and status codes |
| `reports/checkpoint-02-dec-07.md` | Created | Checkpoint 2 technical completion report |

---

## 4. Complete Updated `main.py`

```python
"""DocumentAssistant FastAPI application (Checkpoint 2).

Provides an in-memory API for checking service health, creating documents from
JSON payloads, uploading validated .txt and .md files, and retrieving stored
documents by their generated IDs.
"""

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from extract import UnsupportedFileType, extract_text

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit

app = FastAPI(title="DocumentAssistant")


class DocumentIn(BaseModel):
    """Request payload schema for creating a new document via JSON."""

    title: str
    text: str


# In-memory dictionary mapping each generated doc_id to its title and text.
documents: dict[str, dict[str, str]] = {}


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def create_document(document: DocumentIn) -> dict[str, str]:
    """Store a document from JSON in memory and return its generated unique ID."""
    doc_id = uuid4().hex
    documents[doc_id] = {
        "title": document.title,
        "text": document.text,
    }
    return {"doc_id": doc_id}


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Validate and store an uploaded .txt or .md document in memory."""
    safe_filename = Path(file.filename or "").name
    if not safe_filename:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    try:
        # Read at most MAX_FILE_SIZE_BYTES + 1 so oversized files are rejected
        # without loading arbitrarily large payloads into memory.
        data = await file.read(MAX_FILE_SIZE_BYTES + 1)
    finally:
        await file.close()

    if len(data) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the maximum allowed size of {MAX_FILE_SIZE_BYTES} bytes (5 MB).",
        )

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        text = extract_text(safe_filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be valid UTF-8 encoded text.",
        ) from exc

    doc_id = uuid4().hex
    documents[doc_id] = {
        "title": safe_filename,
        "text": text,
    }
    return {
        "doc_id": doc_id,
        "character_count": len(text),
    }


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, str]:
    """Retrieve a stored document by ID or raise 404 if it does not exist."""
    document = documents.get(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return {
        "doc_id": doc_id,
        "title": document["title"],
        "text": document["text"],
    }
```

---

## 5. Complete `extract.py`

```python
"""Text extraction utilities for uploaded documents (Checkpoint 2).

Supports plain text (.txt) and Markdown (.md) files decoded as UTF-8.
"""

from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md"})


class UnsupportedFileType(Exception):
    """Raised when an uploaded file has an unsupported file extension."""


def extract_text(filename: str, data: bytes) -> str:
    """Validate file extension and decode uploaded bytes as UTF-8 text.

    Args:
        filename: Original name of the uploaded file.
        data: Raw file contents in bytes.

    Returns:
        Decoded UTF-8 text string.

    Raises:
        UnsupportedFileType: If the file extension is not .txt or .md.
        UnicodeDecodeError: If the file bytes are not valid UTF-8.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type '{extension or 'none'}'. Only .txt and .md files are supported."
        )

    return data.decode("utf-8")
```

---

## 6. Updated `requirements.txt`

```text
fastapi==0.166.0
uvicorn==0.56.0
python-multipart==0.0.34
```

---

## 7. Terminal Commands Executed

```powershell
# Pre-implementation Git & PR verification
git branch --show-current
git remote -v
git status
Invoke-RestMethod -Uri 'https://api.github.com/repos/SivaChandraGanesh/DocumentAssistant/pulls/1'

# Reference architecture inspection (read-only)
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/api.py'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/services/document/extractors.py'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/utils.py'
Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/M4h1m4/DocumentAssistant/main/src/app/schemas.py'

# Baseline Checkpoint 1 server check
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# Dependency installation
.\.venv\Scripts\python.exe -m pip install python-multipart
.\.venv\Scripts\python.exe -m pip show python-multipart
.\.venv\Scripts\python.exe -c "from fastapi import status; print([x for x in dir(status) if '413' in x or '415' in x or '400' in x or '201' in x])"

# Checkpoint 2 live server & test execution
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe <scratch>\test_cp2.py
.\.venv\Scripts\python.exe -c "..."   # failed upload non-storage & filename sanitization check
```

---

## 8. API Request and Response Formats

### `POST /documents/upload`

- **Request**: `multipart/form-data` with field `file` (`.txt` or `.md`, UTF-8 encoded, `1` byte to `5,242,880` bytes).
- **Success Response (`201 Created`)**:
  ```json
  {
    "doc_id": "d873e8c15b024694b8c0c975c07991c9",
    "character_count": 56
  }
  ```
- **Error Responses**:
  - `400 Bad Request`: `{"detail": "Uploaded file is empty."}` / `{"detail": "File must be valid UTF-8 encoded text."}` / `{"detail": "Uploaded file must have a valid filename."}`
  - `413 Content Too Large`: `{"detail": "File exceeds the maximum allowed size of 5242880 bytes (5 MB)."}`
  - `415 Unsupported Media Type`: `{"detail": "Unsupported file type '.jpg'. Only .txt and .md files are supported."}`
  - `422 Unprocessable Content`: Standard FastAPI validation error when `file` field is missing.

### Existing Endpoints (Unchanged)

- `GET /health` -> `200 OK`: `{"status": "ok"}`
- `POST /documents` -> `201 Created`: `{"doc_id": "<uuid4_hex>"}`
- `GET /documents/{doc_id}` -> `200 OK`: `{"doc_id": "...", "title": "...", "text": "..."}` or `404 Not Found`

---

## 9. Actual Test Results (Expected vs Observed)

Executed against live Uvicorn (`http://127.0.0.1:8000`) using temporary files created in a `tempfile.TemporaryDirectory()` (cleaned up automatically upon completion):

| Test Case | Expected Status | Observed Status | Observed Response / Summary |
|---|---|---|---|
| Upload `sample.txt` (UTF-8 with `世界 café 🚀 résumé`) | `201` | `201` | `{"doc_id":"d873e8c15b024694b8c0c975c07991c9","character_count":56}` (`len(text) == 56`) |
| Retrieve `sample.txt` via `GET /documents/{doc_id}` | `200` | `200` | Exact `title: "sample.txt"` and full Unicode `text` preserved |
| Upload `notes.md` | `201` | `201` | `{"doc_id":"a00b0b9aee2c4ebab1b20c50d5ba93ac","character_count":52}` |
| Retrieve `notes.md` via `GET /documents/{doc_id}` | `200` | `200` | Exact `title: "notes.md"` and Markdown `text` preserved |
| Upload `UPPER.TXT` (uppercase extension) | `201` | `201` | `{"doc_id":"0b2dea32eb924ab68834aadc9ea57060","character_count":33}` |
| Retrieve `UPPER.TXT` via `GET /documents/{doc_id}` | `200` | `200` | Exact `title: "UPPER.TXT"` and `text` preserved |
| Upload `exact_5mb.txt` (`5,242,880` bytes) | `201` | `201` | `{"doc_id":"be240041dbfc48e6af25211419872d30","character_count":5242880}`; `GET` returned `title: "exact_5mb.txt"`, `text_len: 5242880` |
| Upload `empty.txt` (`0` bytes) | `400` | `400` | `{"detail":"Uploaded file is empty."}` |
| Upload nonempty `image.jpg` | `415` | `415` | `{"detail":"Unsupported file type '.jpg'. Only .txt and .md files are supported."}` |
| Upload `over_5mb.txt` (`5,242,881` bytes) | `413` | `413` | `{"detail":"File exceeds the maximum allowed size of 5242880 bytes (5 MB)."}` |
| Upload `invalid_utf8.txt` (`b"Invalid bytes: \xff\xfe\x80\x81"`) | `400` | `400` | `{"detail":"File must be valid UTF-8 encoded text."}` |
| Request missing `file` field | `422` | `422` | `{"detail":[{"type":"missing","loc":["body","file"],"msg":"Field required","input":null}]}` |
| Failed uploads storage & filename sanitization check | No stored entry; `../../safe_check.txt` -> `safe_check.txt` | Passed | `len(documents)` stayed `1` across empty, `.jpg`, >5 MB, and invalid UTF-8 failures; `title` stored as `"safe_check.txt"` |

---

## 10. Regression Test Results

| Regression Check | Expected Status | Observed Status | Observed Response / Summary |
|---|---|---|---|
| `GET /health` | `200` | `200` | `{"status":"ok"}` |
| JSON `POST /documents` | `201` | `201` | `{"doc_id":"f1c498b7d700459e9db422fbc0c1122b"}` |
| `GET /documents/{doc_id}` (JSON doc) | `200` | `200` | `{"doc_id":"f1c498b7d700459e9db422fbc0c1122b","title":"JSON Regression","text":"Checkpoint 1 JSON flow still works."}` |
| `GET /documents/nonexistent-id-999` | `404` | `404` | `{"detail":"Document with ID 'nonexistent-id-999' was not found."}` |
| `GET /docs` (Swagger UI) | `200` | `200` | Swagger UI HTML served (`has_swagger: True`) |
| `GET /openapi.json` | `200` | `200` | OpenAPI schema contains `/documents/upload` (`has_upload_path: True`) |

---

## 11. Errors Encountered and Fixes Applied

- **PowerShell inline script quoting**: Running a multi-line Python test script inline with `python -c "..."` triggered PowerShell's `ScriptBlock should only be specified as a value of the Command parameter` error due to curly braces/quotes inside double quotes. Fixed by placing the temporary test runner in an external scratch file outside the repository (`scratch/test_cp2.py`) while keeping temporary upload test files in `tempfile.TemporaryDirectory()`.
- **No application defects found**: `extract.py` and `main.py` passed all upload, boundary, error, and regression checks without requiring code fixes.

---

## 12. Known Limitations

- Documents remain stored only in the in-memory `documents` Python dictionary and disappear when the server stops or restarts.
- Only UTF-8 encoded `.txt` and `.md` files up to `5 MB` are supported (no PDF extraction, databases, chunking, embeddings, or LLM integration yet).

---

## 13. Acceptance Checklist

- [x] Verified branch `feature/document-assistant`, origin remote, clean tree, and baseline endpoints
- [x] Installed `python-multipart==0.0.34` in `.venv` and updated `requirements.txt`
- [x] Created `extract.py` with `UnsupportedFileType` and `extract_text(filename: str, data: bytes) -> str`
- [x] Added `POST /documents/upload` using `UploadFile`, bounded async read (`5 MB + 1`), `await file.close()`, safe filename handling, and `400`/`413`/`415`/`422` handling
- [x] Preserved Checkpoint 1 `GET /health`, `POST /documents`, and `GET /documents/{doc_id}`
- [x] Verified all success, error, boundary, Swagger UI, and regression cases against live Uvicorn
- [x] Verified failed uploads do not store documents and removed temporary test files
- [x] Updated `README.md` and created `notes/checkpoint-02.md` and `reports/checkpoint-02-dec-07.md`

---

## 14. Concepts to Study Later

- `multipart/form-data` HTTP encoding and `python-multipart`
- FastAPI `UploadFile` and resource cleanup (`try ... finally: await file.close()`)
- Asynchronous handlers (`async def` and `await`) in ASGI / Uvicorn
- `bytes` vs `str` and UTF-8 character vs byte length
- Bounded reads (`file.read(MAX_FILE_SIZE_BYTES + 1)`) for memory protection
- Custom Python exceptions (`UnsupportedFileType`) for separating extraction logic from HTTP status mapping
- HTTP status codes `400`, `413`, `415`, and `422`
