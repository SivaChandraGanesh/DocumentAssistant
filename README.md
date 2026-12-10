# DocumentAssistant

A beginner-friendly FastAPI backend service for storing and retrieving document text, built step by step as the foundation for a Retrieval-Augmented Generation (RAG) Document Assistant.

## Current Scope (Checkpoint 2)

- Health check endpoint (`GET /health`)
- Temporary in-memory document storage using a Python dictionary
- Create document from JSON (`POST /documents`)
- Upload and extract text from `.txt` and `.md` files (`POST /documents/upload`)
- Retrieve stored document title and text (`GET /documents/{doc_id}`)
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

If PowerShell blocks script execution for activation, you can run `.\.venv\Scripts\python.exe` directly without activating.

3. Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the Application

Start the FastAPI server with Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Once running:

- API base URL: `http://127.0.0.1:8000`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## File Upload Endpoint (`POST /documents/upload`)

- **Supported file formats**: `.txt` and `.md` (case-insensitive extensions such as `.TXT` or `.MD`, UTF-8 encoded text)
- **Maximum file size**: `5 MB` (`5 * 1024 * 1024` bytes = `5,242,880` bytes)
- **Request format**: `multipart/form-data` with form field name `file`
- **Successful response (`201 Created`)**:

```json
{
  "doc_id": "d873e8c15b024694b8c0c975c07991c9",
  "character_count": 56
}
```

The uploaded file's sanitized filename is stored as `title` and its decoded text is stored in memory, so `GET /documents/{doc_id}` returns both.

- **Error status codes**:
  - `400 Bad Request`: Empty file, invalid/missing filename, or invalid UTF-8 byte sequence
  - `413 Content Too Large`: File exceeds `5 MB`
  - `415 Unsupported Media Type`: File extension is not `.txt` or `.md`
  - `422 Unprocessable Content`: Missing required `file` upload field

## Testing File Uploads with Swagger UI

1. Start the server and open `http://127.0.0.1:8000/docs` in your browser.
2. Click **POST /documents/upload** to expand it.
3. Click **Try it out**.
4. Under **file**, click **Choose File** and select a UTF-8 `.txt` or `.md` file (`<= 5 MB`).
5. Click **Execute** to send the upload request and view the returned `doc_id` and `character_count`.
6. Copy the `doc_id` and test **GET /documents/{doc_id}** in Swagger UI to retrieve the filename and extracted text.

## Current Limitation

Documents are currently stored only in an in-memory Python dictionary (`documents`). All uploaded and JSON-created documents are cleared whenever the server stops or restarts. Persistent storage will be added in a later checkpoint.
