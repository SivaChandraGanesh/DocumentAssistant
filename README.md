# DocumentAssistant

A beginner-friendly FastAPI backend service for ingesting, extracting, persisting, and retrieving documents in SQLite, built step by step as the foundation for a Retrieval-Augmented Generation (RAG) Document Assistant.

## Current Scope (Checkpoint 3)

- Health check endpoint (`GET /health`)
- Persistent SQLite storage (`data/documents.db`) initialized via FastAPI lifespan
- Create document from JSON (`POST /documents`)
- Upload and extract text from `.txt`, `.md`, and `.pdf` files (`POST /documents/upload`)
- List stored document metadata without full text (`GET /documents`)
- Retrieve full stored document title and text (`GET /documents/{doc_id}`)
- Interactive API documentation via Swagger UI (`/docs`)

## Prerequisites

- Python 3.11 or later
- Git

## Installation (Windows PowerShell)

1. Clone the repository and enter the project folder:

```powershell
git clone https://github.com/SivaChandraGanesh/DocumentAssistant.git
cd DocumentAssistant
```

2. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution for activation, invoke `.\.venv\Scripts\python.exe` directly without activating.

3. Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Database Storage Location

- Documents are stored persistently in SQLite at `data/documents.db` relative to the project root directory (independent of the directory from which Uvicorn is launched).
- The `data/` directory and `documents` table are created automatically when the FastAPI app starts.
- You can optionally override the database file location (useful for isolated testing) by setting the `DOCUMENT_ASSISTANT_DB_PATH` environment variable.

## Running the Application

Start the FastAPI server with Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Once running:

- API base URL: `http://127.0.0.1:8000`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## API Endpoints & Example Usage

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/documents` | Accepts JSON `{"title": "...", "text": "..."}` and stores it (`201 Created`) |
| `POST` | `/documents/upload` | Accepts `multipart/form-data` (`file`) for `.txt`, `.md`, or `.pdf` (`201 Created`) |
| `GET` | `/documents` | Lists metadata (`doc_id`, `title`, `created_at`) ordered newest-first without full text (`200 OK`) |
| `GET` | `/documents/{doc_id}` | Returns `{"doc_id": "...", "title": "...", "text": "..."}` or `404 Not Found` |

### Example: Create Document from JSON (PowerShell)

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/documents" -Method Post -ContentType "application/json" -Body '{"title":"Quick Note","text":"Stored in SQLite."}'
```

### Example: List and Retrieve Documents

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/documents"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/documents/<doc_id>"
```

## File Upload Validations (`POST /documents/upload`)

- **Supported file formats**: `.txt`, `.md`, and `.pdf` (case-insensitive extensions such as `.TXT`, `.MD`, or `.PDF`)
  - `.txt` and `.md` files must be valid UTF-8 text.
  - `.pdf` files are parsed across all pages in order using `pypdf`.
- **Maximum file size**: `5 MB` (`5 * 1024 * 1024` bytes = `5,242,880` bytes)
- **Successful response (`201 Created`)**:

```json
{
  "doc_id": "22424e33e9504a27b56a04182f3cf6d3",
  "character_count": 34
}
```

- **Error status codes**:
  - `400 Bad Request`: Empty file, invalid/missing filename, invalid UTF-8 bytes in `.txt`/`.md`, unreadable/corrupted PDF, encrypted PDF, or PDF with no extractable text (`No text found; the PDF may contain scanned images.`)
  - `413 Content Too Large`: File exceeds `5 MB`
  - `415 Unsupported Media Type`: File extension is not `.txt`, `.md`, or `.pdf`
  - `422 Unprocessable Content`: Missing required `file` upload field

## Testing with Swagger UI

1. Start Uvicorn and open `http://127.0.0.1:8000/docs`.
2. Use **POST /documents/upload** -> **Try it out** -> choose a `.txt`, `.md`, or text-based `.pdf` file (`<= 5 MB`) -> **Execute**.
3. Run **GET /documents** to verify metadata persistence (`doc_id`, `title`, `created_at`).
4. Run **GET /documents/{doc_id}** with a returned `doc_id` to retrieve the stored title and extracted text (even after stopping and restarting the server).

## PDF Extraction Limitations

- Only **text-based PDFs** are supported. Scanned PDFs (which contain images of text rather than embedded text streams) cannot be read because OCR is not implemented yet; uploading one returns HTTP `400`.
- Password-protected / encrypted PDFs are not supported and return HTTP `400`.
- Text chunking, embeddings, vector search, and LLM integration are not implemented yet.
