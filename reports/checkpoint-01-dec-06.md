# Checkpoint 1 Completion Report (December 6)

## 1. Checkpoint Name and Completion Status

- **Checkpoint**: Checkpoint 1 — December 6 (In-Memory FastAPI Document Service)
- **Implementation, Testing, Notes & Code Review Status**: **Completed**
- **Scope**: Minimal FastAPI backend with health check, in-memory dictionary storage, document creation, document retrieval, live HTTP testing, restart persistence verification, learning notes, and code review.

---

## 2. Project Directory Structure

```text
DocumentAssistant/
├── .git/                     (Git metadata, not tracked)
├── .venv/                    (Python 3.11.9 virtual environment, ignored by Git)
├── __pycache__/              (Python bytecode cache, ignored by Git)
├── notes/
│   └── checkpoint-01.md      (Beginner learning notes and study guide)
├── reports/
│   └── checkpoint-01-dec-06.md (This completion report)
├── .gitignore                (Excludes .venv, caches, secrets, logs, OS/IDE files)
├── main.py                   (FastAPI application)
├── README.md                 (Project overview, setup, and run instructions)
└── requirements.txt          (Direct project dependencies and tested versions)
```

---

## 3. Python Version

- **Python**: `3.11.9`

---

## 4. Installed Dependencies and Versions

Direct dependencies in `requirements.txt`:

- `fastapi==0.166.0`
- `uvicorn==0.56.0`

Complete package list installed in `.venv` (`python -m pip list`):

| Package | Version |
|---|---|
| `annotated-doc` | `0.0.7` |
| `annotated-types` | `0.8.0` |
| `anyio` | `4.16.0` |
| `click` | `8.5.1` |
| `fastapi` | `0.166.0` |
| `h11` | `0.16.0` |
| `idna` | `3.21` |
| `opentelemetry-api` | `1.46.1` |
| `pip` | `26.3.1` |
| `pydantic` | `2.14.4` |
| `pydantic_core` | `2.50.5` |
| `setuptools` | `65.5.0` |
| `starlette` | `1.10.0` |
| `typing_extensions` | `4.16.0` |
| `typing-inspection` | `0.4.5` |
| `uvicorn` | `0.56.0` |

---

## 5. Files Created and Their Purposes

| File | Purpose |
|---|---|
| `.gitignore` | Prevents committing `.venv/`, `__pycache__/`, `.env` secrets, logs, build outputs, and OS/IDE metadata. |
| `README.md` | Documents project purpose, Windows PowerShell setup steps, dependency installation, and Uvicorn run commands. |
| `requirements.txt` | Records tested versions of `fastapi` and `uvicorn`. |
| `main.py` | Implements the `DocumentAssistant` FastAPI app, `DocumentIn` Pydantic schema, `documents` dictionary, and API endpoints. |
| `notes/checkpoint-01.md` | Explains the workflow, Python/FastAPI/Pydantic concepts, why RAM resets on restart, reference repo files, and study topics. |
| `reports/checkpoint-01-dec-06.md` | Captures full Checkpoint 1 implementation, test evidence, review findings, and next study topics. |

---

## 6. Complete `main.py` Source Code

```python
"""DocumentAssistant FastAPI application (Checkpoint 1).

Provides a minimal in-memory API for checking service health, storing
document text temporarily in a Python dictionary, and retrieving stored
documents by their generated IDs.
"""

from uuid import uuid4

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

app = FastAPI(title="DocumentAssistant")


class DocumentIn(BaseModel):
    """Request payload schema for creating a new document."""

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
    """Store a document in memory and return its generated unique ID."""
    doc_id = uuid4().hex
    documents[doc_id] = {
        "title": document.title,
        "text": document.text,
    }
    return {"doc_id": doc_id}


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

## 7. Complete `requirements.txt`

```text
fastapi==0.166.0
uvicorn==0.56.0
```

---

## 8. Terminal Commands Executed

```powershell
# 1. Verify tools and clone user's repository into the empty workspace
python --version
git --version
git clone https://github.com/SivaChandraGanesh/DocumentAssistant.git .

# 2. Create and switch to the development branch from main
git checkout -b feature/document-assistant

# 3. Create virtual environment and install FastAPI + Uvicorn
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
.\.venv\Scripts\python.exe -m pip list

# 4. Start Uvicorn server (first instance)
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# 5. Execute live HTTP tests against http://localhost:8000 (urllib.request script)
.\.venv\Scripts\python.exe -c "..."

# 6. Stop first Uvicorn instance, verify port 8000 has no listener, and restart Uvicorn
Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Format-Table -AutoSize
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# 7. Execute post-restart HTTP checks and inspect git status
.\.venv\Scripts\python.exe -c "..."
git status
```

---

## 9. API Endpoint Details

| Method | Path | Request Body | Success Response | Error Responses |
|---|---|---|---|---|
| `GET` | `/health` | None | `200 OK`: `{"status": "ok"}` | — |
| `POST` | `/documents` | JSON (`DocumentIn`: `title: str`, `text: str`) | `201 Created`: `{"doc_id": "<uuid4_hex>"}` | `422 Unprocessable Content` when required fields are missing or invalid |
| `GET` | `/documents/{doc_id}` | None (path param `doc_id: str`) | `200 OK`: `{"doc_id": "...", "title": "...", "text": "..."}` | `404 Not Found`: `{"detail": "Document with ID '<doc_id>' was not found."}` |
| `GET` | `/docs` | None | `200 OK`: Swagger UI HTML page titled `DocumentAssistant - Swagger UI` | — |

---

## 10. Actual Test Requests, Responses, and HTTP Status Codes

All tests were executed against the live Uvicorn server running at `http://localhost:8000`:

1. **Health Check**
   - Request: `GET /health`
   - Status: `HTTP 200`
   - Response Body:
     ```json
     {"status":"ok"}
     ```

2. **Create First Document**
   - Request: `POST /documents` with `{"title": "First Note", "text": "FastAPI stores this in memory."}`
   - Status: `HTTP 201`
   - Response Body:
     ```json
     {"doc_id":"528199ab991e4940b43d7dee53e5c265"}
     ```

3. **Create Second Document (ID Uniqueness Check)**
   - Request: `POST /documents` with `{"title": "Second Note", "text": "Each document gets a unique UUID."}`
   - Status: `HTTP 201`
   - Response Body:
     ```json
     {"doc_id":"f5b402826919454ab834bc8a8c34fca7"}
     ```
   - Verified: `528199ab991e4940b43d7dee53e5c265 != f5b402826919454ab834bc8a8c34fca7`.

4. **Retrieve First Document**
   - Request: `GET /documents/528199ab991e4940b43d7dee53e5c265`
   - Status: `HTTP 200`
   - Response Body:
     ```json
     {"doc_id":"528199ab991e4940b43d7dee53e5c265","title":"First Note","text":"FastAPI stores this in memory."}
     ```

5. **Retrieve Second Document (Independent Storage Check)**
   - Request: `GET /documents/f5b402826919454ab834bc8a8c34fca7`
   - Status: `HTTP 200`
   - Response Body:
     ```json
     {"doc_id":"f5b402826919454ab834bc8a8c34fca7","title":"Second Note","text":"Each document gets a unique UUID."}
     ```

6. **Nonexistent Document Lookup**
   - Request: `GET /documents/nonexistent123`
   - Status: `HTTP 404`
   - Response Body:
     ```json
     {"detail":"Document with ID 'nonexistent123' was not found."}
     ```

7. **Missing Required Field Validation**
   - Request: `POST /documents` with `{"title": "Missing Text Field"}`
   - Status: `HTTP 422`
   - Response Body:
     ```json
     {"detail":[{"type":"missing","loc":["body","text"],"msg":"Field required","input":{"title":"Missing Text Field"}}]}
     ```

8. **Swagger UI Accessibility**
   - Request: `GET /docs`
   - Status: `HTTP 200`
   - Response Body (verified HTML containing Swagger UI and `DocumentAssistant`):
     ```html
     <!DOCTYPE html>
     <html>
     <head>
     <meta name="viewport" content="width=device-width, initial-scale=1.0">
     <link type="text/css" rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
     ...
     ```

---

## 11. Server Restart Test Evidence

1. Stopped the first Uvicorn server process (`task-31`) and verified no process was listening on `127.0.0.1:8000` (`Get-NetTCPConnection -LocalPort 8000` showed only closed `TimeWait` sockets with `OwningProcess 0`, and `http://localhost:8000/health` failed with `URLError <urlopen error timed out>`).
2. Started a fresh Uvicorn server instance (`PID 25572`) on `http://127.0.0.1:8000`.
3. Executed HTTP requests against the restarted server:
   - `GET /health` -> `HTTP 200`, Body: `{"status":"ok"}`
   - `GET /documents/528199ab991e4940b43d7dee53e5c265` -> `HTTP 404`, Body: `{"detail":"Document with ID '528199ab991e4940b43d7dee53e5c265' was not found."}`
   - `GET /documents/f5b402826919454ab834bc8a8c34fca7` -> `HTTP 404`, Body: `{"detail":"Document with ID 'f5b402826919454ab834bc8a8c34fca7' was not found."}`
4. Confirmed that in-memory documents stored before the restart were no longer available after restarting Uvicorn.

---

## 12. Errors Encountered and Fixes Applied

- **Parent directory `.git` detection before cloning**: Before cloning into the empty `DocumentAssistant` folder, `git status` walked up to a pre-existing repository at `C:\.git`. Cloning `https://github.com/SivaChandraGanesh/DocumentAssistant.git` directly into the `DocumentAssistant` folder created a clean, isolated `.git` inside the project workspace without altering anything outside it.
- **GitHub CLI (`gh`) unavailable**: `gh` is not installed in the current environment (`CommandNotFoundException`). Push and PR creation are handled via standard `git` / GitHub API or manual PR creation if authentication is required.
- **No application code errors**: `main.py` passed all endpoint and restart tests on the first run.

---

## 13. Acceptance Checklist

- [x] Python 3.11+ (`3.11.9`) and Git (`2.50.1.windows.1`) verified
- [x] User repository cloned into `DocumentAssistant` and switched to `feature/document-assistant` from `main`
- [x] Virtual environment `.venv` created and `fastapi` + `uvicorn` installed
- [x] `requirements.txt`, `.gitignore`, and `README.md` created/updated
- [x] `main.py` implements `FastAPI(title="DocumentAssistant")`, `DocumentIn`, `documents` dict, `GET /health`, `POST /documents` (`uuid4().hex`), and `GET /documents/{doc_id}` (`404` via `HTTPException`)
- [x] Live HTTP tests verified (`200` health, `201` create x2, unique IDs, `200` retrieve x2, `404` missing ID, `422` validation error, `200` `/docs`, `404` after restart)
- [x] `notes/checkpoint-01.md` created
- [x] Code review completed with no secrets, caches, or unnecessary dependencies tracked
- [x] `reports/checkpoint-01-dec-06.md` created

---

## 14. Remaining Issues

- **GitHub CLI (`gh`) not installed**: If Git credentials or API tokens are not available to create a Pull Request programmatically after `git push`, creating the Pull Request on GitHub from `feature/document-assistant` into `main` may require a quick manual step in the browser.
- **Intentional Checkpoint 1 limitations** (deferred to later checkpoints): Documents are stored only in RAM (`documents` dict) and are lost on restart; no file upload, persistent database, chunking, embeddings, or LLM integration is included yet.

---

## 15. Topics I Need to Learn Later

- Python virtual environments (`.venv`), `pip`, and `requirements.txt`
- Python type hints, dictionaries (`.get()`), and `uuid4().hex`
- HTTP methods, JSON payloads, path parameters, and status codes (`200`, `201`, `404`, `422`)
- FastAPI route decorators, `HTTPException`, and Swagger UI (`/docs`)
- Pydantic `BaseModel` schema validation
- Volatile RAM vs persistent databases (SQLite/MongoDB) and RAG fundamentals (chunking, embeddings, vector search)
