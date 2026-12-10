# DocumentAssistant

A beginner-friendly FastAPI backend service for storing and retrieving document text, built step by step as the foundation for a Retrieval-Augmented Generation (RAG) Document Assistant.

## Current Scope (Checkpoint 1)

- Health check endpoint (`GET /health`)
- Temporary in-memory document storage using a Python dictionary
- Create document endpoint (`POST /documents`) returning a unique `doc_id`
- Retrieve document endpoint (`GET /documents/{doc_id}`) with `404` handling for missing IDs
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

If PowerShell blocks script execution for activation, you can either run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or invoke the virtual environment Python directly via `.\.venv\Scripts\python.exe`.

3. Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the Application

Start the FastAPI server with Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Or without `--reload`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Once running:

- API base URL: `http://127.0.0.1:8000`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`
