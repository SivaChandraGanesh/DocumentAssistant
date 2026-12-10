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
