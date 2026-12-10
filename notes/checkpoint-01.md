# Checkpoint 1 Learning Notes (December 6)

These notes summarize the core concepts, code building blocks, and study topics for Checkpoint 1 of **DocumentAssistant**. They are written as a study guide for you to review at your own pace.

---

## 1. Beginner-Friendly Explanation of the Application Workflow

Think of the FastAPI app in `main.py` like a receptionist with a temporary sticky-note pad (`documents` dictionary) on a desk:

1. **Server Startup (`uvicorn main:app`)**:
   - Uvicorn starts a Python process and loads `app = FastAPI(title="DocumentAssistant")` from `main.py`.
   - At startup, `documents = {}` is created as an empty Python dictionary in RAM (working memory).
2. **Health Check (`GET /health`)**:
   - A client sends an HTTP `GET` request to `/health`.
   - FastAPI matches the `@app.get("/health")` route, runs `health_check()`, and converts the returned Python dictionary `{"status": "ok"}` into JSON with HTTP status `200 OK`.
3. **Creating a Document (`POST /documents`)**:
   - A client sends an HTTP `POST` request to `/documents` with a JSON body containing `"title"` and `"text"`.
   - FastAPI passes that JSON into the Pydantic model `DocumentIn`.
   - Pydantic validates that both `title` and `text` exist and are strings (`str`). If a field is missing or invalid, FastAPI automatically stops and returns `422 Unprocessable Content` / validation error JSON without running your function body.
   - Inside `create_document()`, `uuid4().hex` generates a unique 32-character hexadecimal ID string (for example, `528199ab991e4940b43d7dee53e5c265`).
   - The app saves `{"title": document.title, "text": document.text}` in `documents[doc_id]`.
   - The endpoint returns `{"doc_id": doc_id}` with HTTP status `201 Created`.
4. **Retrieving a Document (`GET /documents/{doc_id}`)**:
   - A client sends an HTTP `GET` request to `/documents/<some-id>`.
   - FastAPI extracts `<some-id>` from the URL path and passes it as the `doc_id` parameter to `get_document(doc_id: str)`.
   - `documents.get(doc_id)` safely checks the dictionary without crashing if the key is missing.
   - If `document is None`, the function raises `HTTPException(status_code=404, detail=...)`, which FastAPI turns into a clean `404 Not Found` JSON error response.
   - Otherwise, it returns `{"doc_id": doc_id, "title": ..., "text": ...}` with HTTP `200 OK`.

---

## 2. Why In-Memory Documents Disappear After a Server Restart

- The `documents` dictionary lives only inside the **RAM (Random Access Memory)** allocated to the running Python process.
- RAM is **volatile memory**: when you stop Uvicorn (Ctrl+C or terminating the process), the operating system reclaims that process's memory and everything inside `documents` is wiped.
- When you start Uvicorn again, Python executes `main.py` from top to bottom and creates a brand-new empty dictionary `documents = {}`.
- To make data survive restarts in future checkpoints, applications store data on **disk** (for example, in a database like SQLite, MongoDB, or a vector store like ChromaDB).

---

## 3. Important Python Keywords and Library Calls Used

| Keyword / Call | What It Does in `main.py` |
|---|---|
| `from ... import ...` | Imports specific classes, functions, or objects from Python's standard library (`uuid`) or installed packages (`fastapi`, `pydantic`). |
| `class DocumentIn(BaseModel):` | Defines a data schema class inheriting from Pydantic's `BaseModel` for automatic JSON parsing and type validation. |
| `def ... -> dict[str, str]:` | Defines a Python function with type hints showing what input types it expects and what type it returns. |
| `if document is None:` | Conditional check using `is None` (the Pythonic way to test for `None`) to detect missing document IDs. |
| `raise HTTPException(...)` | Immediately stops normal function execution and tells FastAPI to return an HTTP error status code (such as `404`) and JSON detail message. |
| `return {...}` | Returns a Python dictionary, which FastAPI automatically serializes into a JSON HTTP response. |
| `FastAPI(title="DocumentAssistant")` | Creates the main ASGI web application object and sets the title shown in Swagger UI (`/docs`). |
| `@app.get(...)` / `@app.post(...)` | Python decorators that register a function as the handler for a specific HTTP method and URL path. |
| `uuid4().hex` | Generates a random Version-4 UUID and formats it as a 32-character lowercase hexadecimal string without hyphens. |
| `documents.get(doc_id)` | Safely looks up a key in a Python dictionary, returning `None` instead of raising `KeyError` if the key does not exist. |
| `status.HTTP_201_CREATED` / `status.HTTP_404_NOT_FOUND` | Readable named constants from `fastapi.status` for standard HTTP status codes. |

---

## 4. Concepts You Need to Study Later

- Python virtual environments (`.venv`), `pip`, and `requirements.txt` dependency pinning.
- Python type hints (`str`, `dict[str, str]`) and dictionaries (`.get()`, key lookup vs `KeyError`).
- How ASGI servers (`uvicorn`) run Python web frameworks (`fastapi`).
- How decorators (`@app.get`, `@app.post`) bind URL routes to Python functions.
- Request validation with Pydantic `BaseModel` and automatic `422` error responses.
- Path parameters (`/documents/{doc_id}`) vs JSON request bodies (`DocumentIn`).
- REST status codes (`200 OK`, `201 Created`, `404 Not Found`, `422 Unprocessable Content`).
- Volatile in-memory state vs persistent storage (why RAM resets on restart).
- Git basics: `main` vs feature branches, staging, committing, pushing, and Pull Requests.

---

## 5. Relevant Reference Repository Files for Future Study

In the reference repository (`https://github.com/M4h1m4/DocumentAssistant`), here are the key files to study as you progress through upcoming checkpoints (remember: use them as learning references, not to copy blindly):

- **Application entrypoints & API routing**:
  - `main.py` and `src/app/main.py` (how the app grows from a single file into a structured `src/app/` package)
  - `src/app/api.py` (organizing endpoints cleanly)
  - `src/app/schemas.py` (Pydantic request and response schemas)
  - `src/app/config.py` (environment and settings management)
- **Persistence (next step beyond in-memory dict)**:
  - `src/app/database/sqlite.py` and `src/app/database/mongo.py`
- **Document Processing & RAG Pipeline (later checkpoints)**:
  - `src/app/services/document/extractors.py` and `src/app/services/document/summarizer.py`
  - `src/app/services/embeddings/chunking.py` and `src/app/services/embeddings/embeddings.py`
  - `src/app/services/rag/vector_store.py` and `src/app/services/rag/rag.py`
- **Testing & Project Setup**:
  - `TESTING_GUIDE.md`, `scripts/test.py`, `pyproject.toml`

---

## 6. Suggested Reading Topics (HTTP, FastAPI, Pydantic, RAG)

### HTTP
- Request methods (`GET`, `POST`, `PUT`, `DELETE`) and when each is used
- HTTP headers (`Content-Type: application/json`), request bodies, and URL path parameters
- Status code families (`2xx` success, `4xx` client errors, `5xx` server errors)

### FastAPI
- FastAPI Tutorial: First Steps, Path Parameters, Request Body, Handling Errors (`HTTPException`)
- Automatic interactive docs via OpenAPI and Swagger UI (`/docs`)
- Synchronous (`def`) vs asynchronous (`async def`) route handlers in FastAPI

### Pydantic
- Defining models with `BaseModel`
- Built-in field validation and why `422` validation errors happen automatically
- Optional fields, defaults, and custom validation

### RAG (Retrieval-Augmented Generation) — Looking Ahead
- What RAG is and why LLMs need external document retrieval
- End-to-end RAG flow: Document ingestion -> Text extraction -> Chunking -> Embeddings -> Vector store -> Similarity retrieval -> Prompting an LLM with retrieved context
