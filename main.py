"""DocumentAssistant FastAPI application.

Provides a SQLite + ChromaDB + Redis Streams API for checking service health,
accepting JSON and validated .txt/.md/.pdf document uploads asynchronously
(processed by ``worker.py``), checking processing status/attempts/summaries,
deleting documents safely across stores, running semantic vector search, and
answering questions with grounded source citations.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

import db
import embeddings
from extract import SUPPORTED_EXTENSIONS
import llm
import queue_store
import rag
import search
import vector_store

logger = logging.getLogger(__name__)
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite tables without reclaiming live worker rows or processing pending uploads."""
    db.init_db(sync_vectors=False)
    try:
        if db.get_pending_deletion_ids():
            db.finalize_pending_deletions()
    except (vector_store.VectorStoreError, db.DeletionError):
        logger.warning(
            "Pending deletions could not be finalized at API startup; "
            "retry deletion or start the background worker."
        )
    try:
        yield
    finally:
        vector_store.reset_cache()


app = FastAPI(title="DocumentAssistant", lifespan=lifespan)


class DocumentIn(BaseModel):
    """Request payload schema for creating a new document via JSON."""

    title: str
    text: str


class SearchRequest(BaseModel):
    """Request payload schema for semantic search over indexed chunks."""

    question: str
    k: int = Field(default=search.DEFAULT_TOP_K, ge=1, le=search.MAX_SEARCH_K)
    doc_id: str | None = Field(
        default=None,
        description="Optional document ID to restrict search results to one document.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only search queries."""
        if not value.strip():
            raise ValueError("Question must not be empty or whitespace.")
        return value

    @field_validator("doc_id")
    @classmethod
    def doc_id_must_not_be_blank(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only document ID filters."""
        if value is not None and not value.strip():
            raise ValueError("doc_id must not be empty or whitespace.")
        return value


class AskRequest(BaseModel):
    """Request payload schema for RAG question answering with source citations."""

    question: str
    doc_id: str | None = Field(
        default=None,
        description="Optional document ID to restrict question answering to one document.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only questions."""
        if not value.strip():
            raise ValueError("Question must not be empty or whitespace.")
        return value

    @field_validator("doc_id")
    @classmethod
    def doc_id_must_not_be_blank(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only document ID filters."""
        if value is not None and not value.strip():
            raise ValueError("doc_id must not be empty or whitespace.")
        return value


def _try_enqueue(doc_id: str) -> None:
    """Enqueue ``doc_id`` on Redis Streams; retain durable SQLite pending row on outage."""
    try:
        queue_store.enqueue_document(doc_id)
    except queue_store.QueueError:
        logger.warning(
            "Redis queue unavailable while enqueueing doc_id=%s; "
            "durable pending record will be reconciled by the worker.",
            doc_id,
        )


def _document_summary_response(document: dict[str, object]) -> dict[str, object]:
    """Build standard document status, attempts, and summary payload without full text."""
    return {
        "doc_id": str(document["doc_id"]),
        "title": str(document["title"]),
        "created_at": str(document["created_at"]),
        "status": str(document["status"]),
        "attempts": int(document["attempts"]),  # type: ignore[arg-type]
        "summary": document["summary"],
        "summary_is_partial": bool(document["summary_is_partial"]),
        "processing_error": document["processing_error"],
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def create_document(document: DocumentIn) -> dict[str, object]:
    """Persist a JSON document as ``pending``, enqueue ``doc_id``, and return immediately."""
    doc_id = uuid4().hex
    db.save_document(
        doc_id=doc_id,
        title=document.title,
        text=document.text,
        filename=None,
        raw_bytes=None,
        chunks=[],
    )
    _try_enqueue(doc_id)
    return {
        "doc_id": doc_id,
        "status": "pending",
        "attempts": 0,
        "summary": None,
        "summary_is_partial": False,
        "processing_error": None,
    }


@app.post("/documents/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    """Fast-validate and durably stage an uploaded file for background worker processing.

    Validates filename, bounded size (<= 5 MiB), non-empty body, and supported
    extension (.txt, .md, .pdf). Expensive extraction (including PDF parsing),
    chunking, embedding, ChromaDB indexing, and summarization run in ``worker.py``.
    """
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

    extension = Path(safe_filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{extension or 'none'}'. "
                "Only .txt, .md, and .pdf files are supported."
            ),
        )

    doc_id = uuid4().hex
    await run_in_threadpool(
        db.save_document,
        doc_id,
        safe_filename,
        "",
        safe_filename,
        data,
        None,
        None,
        [],
    )
    await run_in_threadpool(_try_enqueue, doc_id)

    return {
        "doc_id": doc_id,
        "status": "pending",
        "attempts": 0,
        "summary": None,
        "summary_is_partial": False,
        "processing_error": None,
    }


@app.get("/documents")
def list_all_documents() -> list[dict[str, object]]:
    """Return metadata, status, attempts, and summary for active documents (no full text)."""
    return db.list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, object]:
    """Retrieve a stored document, its status, attempts, and summary by ID."""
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
        "created_at": str(document["created_at"]),
        "status": str(document["status"]),
        "attempts": int(document["attempts"]),  # type: ignore[arg-type]
        "summary": document["summary"],
        "summary_is_partial": bool(document["summary_is_partial"]),
        "processing_error": document["processing_error"],
    }


@app.get("/documents/{doc_id}/summary")
def get_document_summary(doc_id: str) -> dict[str, object]:
    """Return stored processing status, attempts, and summary without invoking LLM inference."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return _document_summary_response(document)


@app.post("/documents/{doc_id}/process")
def process_document(doc_id: str) -> Response:
    """Queue a retry for a failed/pending document or return existing ``done`` results."""
    outcome, document = db.reset_document_for_retry(doc_id)
    if outcome == "not_found":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    if outcome == "pending_delete":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is pending deletion and cannot be processed.",
        )
    if outcome == "in_progress":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document processing is already in progress.",
        )
    assert document is not None
    if outcome == "already_done":
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=_document_summary_response(document),
        )

    _try_enqueue(doc_id)
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content=_document_summary_response(document),
    )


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


@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: str) -> Response:
    """Delete a document from ChromaDB and SQLite with durable recovery intent."""
    try:
        deleted = db.delete_document(doc_id)
    except (vector_store.VectorStoreError, db.DeletionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during document deletion.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document deletion failed due to an internal server error.",
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/search")
def search_documents(
    payload: SearchRequest,
) -> dict[str, list[dict[str, str | int | float]]]:
    """Search stored document chunks semantically using ChromaDB."""
    try:
        results = search.search(
            question=payload.question,
            k=payload.k,
            doc_id=payload.doc_id,
        )
    except (
        embeddings.EmbeddingError,
        vector_store.VectorStoreError,
        db.DeletionError,
    ) as exc:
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
        logger.exception("Unexpected error during semantic search.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Semantic search failed due to an internal indexing error.",
        ) from exc
    return {"results": results}


@app.post("/ask")
def ask_documents(payload: AskRequest) -> dict[str, object]:
    """Answer a question using retrieved document chunks and source citations."""
    try:
        return rag.answer(
            question=payload.question,
            doc_id=payload.doc_id,
        )
    except (
        embeddings.EmbeddingError,
        vector_store.VectorStoreError,
        db.DeletionError,
        llm.LLMUnavailableError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (llm.LLMError, rag.CitationValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during question answering.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Question answering failed due to an internal server error.",
        ) from exc
