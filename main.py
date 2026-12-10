"""DocumentAssistant FastAPI application (Checkpoint 5).

Provides a SQLite-backed API for checking service health, creating documents
from JSON payloads, uploading validated .txt, .md, and .pdf files, chunking
and embedding document text automatically, listing metadata, retrieving
documents or chunks, and running semantic vector search.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from chunking import chunk_text
import db
import embeddings
from extract import PDFExtractionError, UnsupportedFileType, extract_text
import search

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite storage and backfill missing chunks/embeddings."""
    db.init_db()
    yield


app = FastAPI(title="DocumentAssistant", lifespan=lifespan)


class DocumentIn(BaseModel):
    """Request payload schema for creating a new document via JSON."""

    title: str
    text: str


class SearchRequest(BaseModel):
    """Request payload schema for semantic search over indexed chunks."""

    question: str
    k: int = Field(default=search.DEFAULT_TOP_K, ge=1, le=search.MAX_SEARCH_K)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        if not value.strip():
            raise ValueError("Question must not be empty or whitespace.")
        return value


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def create_document(document: DocumentIn) -> dict[str, str]:
    """Persist a JSON document, its chunks, and embeddings atomically."""
    doc_id = uuid4().hex
    chunks = chunk_text(document.text)
    try:
        chunk_vectors = (
            embeddings.embed_texts([str(chunk["text"]) for chunk in chunks])
            if chunks
            else []
        )
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    db.save_document(
        doc_id=doc_id,
        title=document.title,
        text=document.text,
        filename=None,
        chunks=chunks,
        chunk_embeddings=chunk_vectors,
        embedding_model=embeddings.MODEL_NAME,
    )
    return {"doc_id": doc_id}


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Validate, extract text, chunk, embed, and store an uploaded document."""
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
        text = await run_in_threadpool(extract_text, safe_filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be valid UTF-8 encoded text.",
        ) from exc

    doc_id = uuid4().hex
    chunks = await run_in_threadpool(chunk_text, text)
    try:
        chunk_vectors = (
            await run_in_threadpool(
                embeddings.embed_texts,
                [str(chunk["text"]) for chunk in chunks],
            )
            if chunks
            else []
        )
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    await run_in_threadpool(
        db.save_document,
        doc_id=doc_id,
        title=safe_filename,
        text=text,
        filename=safe_filename,
        chunks=chunks,
        chunk_embeddings=chunk_vectors,
        embedding_model=embeddings.MODEL_NAME,
    )
    return {
        "doc_id": doc_id,
        "character_count": len(text),
    }


@app.get("/documents")
def list_all_documents() -> list[dict[str, str]]:
    """Return document metadata (doc_id, title, created_at) without full text."""
    return db.list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, str]:
    """Retrieve a stored document by ID or raise 404 if it does not exist."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return {
        "doc_id": str(document["doc_id"]),
        "title": str(document["title"]),
        "text": str(document["text"]),
    }


@app.get("/documents/{doc_id}/chunks")
def get_document_chunks(doc_id: str) -> list[dict[str, str | int]]:
    """Return all chunks for a stored document ordered by ascending chunk_index."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return db.get_document_chunks(doc_id)


@app.post("/search")
def search_documents(
    payload: SearchRequest,
) -> dict[str, list[dict[str, str | int | float]]]:
    """Search stored document chunks semantically by cosine similarity."""
    try:
        results = search.search(question=payload.question, k=payload.k)
    except embeddings.EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Semantic search failed due to an internal indexing error.",
        ) from exc
    return {"results": results}
