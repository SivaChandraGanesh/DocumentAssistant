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
