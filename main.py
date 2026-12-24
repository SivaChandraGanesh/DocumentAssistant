"""DocumentAssistant FastAPI application.

Provides a SQLite + ChromaDB-backed API for checking service health, creating
documents from JSON payloads, uploading validated .txt, .md, and .pdf files,
chunking and embedding text locally, storing canonical text in SQLite and
vectors in ChromaDB, deleting documents across both stores safely, running
semantic vector search with optional document filtering, and answering
questions with grounded source citations.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from chunking import chunk_text
import db
import embeddings
from extract import PDFExtractionError, UnsupportedFileType, extract_text
import llm
import rag
import search
import summary
import vector_store

logger = logging.getLogger(__name__)
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB upload limit


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite tables and synchronize pending ChromaDB vectors."""
    db.init_db()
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


def _persist_and_index_document(
    doc_id: str,
    title: str,
    text: str,
    filename: str | None,
    chunks: list[dict[str, str | int]],
    chunk_vectors: list[list[float]],
) -> None:
    """Persist canonical SQLite rows (pending), index into ChromaDB, and mark processing."""
    with db.storage_lock:
        db.save_document(
            doc_id=doc_id,
            title=title,
            text=text,
            filename=filename,
            chunks=chunks,
        )
        if chunks:
            records = [
                {
                    "doc_id": doc_id,
                    "chunk_index": chunk["chunk_index"],
                    "title": title,
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "embedding": vector,
                }
                for chunk, vector in zip(chunks, chunk_vectors)
            ]
            try:
                vector_store.upsert_chunks(records)
            except vector_store.VectorStoreError:
                db.fail_document_processing(
                    doc_id,
                    "Vector indexing failed and is pending recovery.",
                )
                raise
            db.mark_chunks_indexed(
                [(doc_id, int(chunk["chunk_index"])) for chunk in chunks]
            )

        outcome, _ = db.claim_document_for_processing(doc_id)
        if outcome != "claimed":
            logger.warning(
                "Document %s could not transition to processing (outcome=%s).",
                doc_id,
                outcome,
            )


def _summarize_claimed_document(doc_id: str, text: str) -> tuple[str, str | None, bool, str | None, int | None]:
    """Generate a local summary outside storage_lock and persist only if still active.

    Returns ``(status, summary_text, is_partial, error_message, http_error_code)``.
    ``http_error_code`` is ``None`` on success.
    """
    try:
        summary_text, is_partial = summary.generate_summary(text)
    except summary.SummaryError as exc:
        err_msg = str(exc)
        db.fail_document_processing(doc_id, err_msg)
        return "failed", None, False, err_msg, status.HTTP_400_BAD_REQUEST
    except llm.LLMUnavailableError as exc:
        err_msg = str(exc)
        db.fail_document_processing(doc_id, err_msg)
        return "failed", None, False, err_msg, status.HTTP_503_SERVICE_UNAVAILABLE
    except llm.LLMError as exc:
        err_msg = str(exc)
        db.fail_document_processing(doc_id, err_msg)
        return "failed", None, False, err_msg, status.HTTP_502_BAD_GATEWAY
    except Exception:
        logger.exception("Unexpected error during document summarization.")
        err_msg = "Summary generation failed due to an unexpected internal error."
        db.fail_document_processing(doc_id, err_msg)
        return "failed", None, False, err_msg, status.HTTP_500_INTERNAL_SERVER_ERROR

    persisted = db.complete_document_processing(
        doc_id=doc_id,
        summary_text=summary_text,
        summary_is_partial=is_partial,
    )
    if not persisted:
        return "deleted", None, False, None, status.HTTP_404_NOT_FOUND
    return "done", summary_text, is_partial, None, None


def _document_summary_response(document: dict[str, object]) -> dict[str, object]:
    """Build standard document status & summary payload without full text."""
    return {
        "doc_id": str(document["doc_id"]),
        "title": str(document["title"]),
        "created_at": str(document["created_at"]),
        "status": str(document["status"]),
        "summary": document["summary"],
        "summary_is_partial": bool(document["summary_is_partial"]),
        "processing_error": document["processing_error"],
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def create_document(document: DocumentIn) -> dict[str, object]:
    """Persist a JSON document, index its vectors, and attempt local summarization."""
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

    try:
        _persist_and_index_document(
            doc_id=doc_id,
            title=document.title,
            text=document.text,
            filename=None,
            chunks=chunks,
            chunk_vectors=chunk_vectors,
        )
    except vector_store.VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document saved to SQLite, but vector indexing failed and is pending recovery.",
        ) from exc

    proc_status, summary_text, is_partial, proc_error, _ = _summarize_claimed_document(
        doc_id=doc_id,
        text=document.text,
    )
    if proc_status == "deleted":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was deleted during processing.",
        )

    return {
        "doc_id": doc_id,
        "status": proc_status,
        "summary": summary_text,
        "summary_is_partial": is_partial,
        "processing_error": proc_error,
    }


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    """Validate, extract text, chunk, embed, store, and index an uploaded file."""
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

    try:
        await run_in_threadpool(
            _persist_and_index_document,
            doc_id,
            safe_filename,
            text,
            safe_filename,
            chunks,
            chunk_vectors,
        )
    except vector_store.VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document saved to SQLite, but vector indexing failed and is pending recovery.",
        ) from exc

    proc_status, summary_text, is_partial, proc_error, _ = await run_in_threadpool(
        _summarize_claimed_document,
        doc_id,
        text,
    )
    if proc_status == "deleted":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was deleted during processing.",
        )

    return {
        "doc_id": doc_id,
        "character_count": len(text),
        "status": proc_status,
        "summary": summary_text,
        "summary_is_partial": is_partial,
        "processing_error": proc_error,
    }


@app.get("/documents")
def list_all_documents() -> list[dict[str, object]]:
    """Return metadata, processing status, and summary for active documents (no full text)."""
    return db.list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, object]:
    """Retrieve a stored document, its status, and its summary by ID."""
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
        "summary": document["summary"],
        "summary_is_partial": bool(document["summary_is_partial"]),
        "processing_error": document["processing_error"],
    }


@app.get("/documents/{doc_id}/summary")
def get_document_summary(doc_id: str) -> dict[str, object]:
    """Return stored processing status and summary without invoking LLM inference."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return _document_summary_response(document)


@app.post("/documents/{doc_id}/process")
def process_document(doc_id: str) -> dict[str, object]:
    """Retry vector indexing (if needed) and local AI summary generation."""
    outcome, document = db.claim_document_for_processing(doc_id)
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
    if outcome == "already_done" and document is not None:
        return _document_summary_response(document)

    assert document is not None

    # Only run vector sync if SQLite/ChromaDB counts or pending flags indicate missing vectors.
    try:
        with db.storage_lock:
            pending_index = db.count_pending_vector_index()
            active_doc_chunks = db.count_active_chunks(doc_id=doc_id)
            indexed_doc_chunks = vector_store.get_indexed_count(doc_id=doc_id)
            if pending_index > 0 or active_doc_chunks != indexed_doc_chunks:
                db.sync_vector_index()
    except (embeddings.EmbeddingError, vector_store.VectorStoreError, db.DeletionError) as exc:
        err_msg = str(exc)
        db.fail_document_processing(doc_id, err_msg)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=err_msg,
        ) from exc

    proc_status, _, _, proc_error, error_code = _summarize_claimed_document(
        doc_id=doc_id,
        text=str(document["text"]),
    )
    if proc_status == "deleted":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was deleted during processing.",
        )
    if error_code is not None:
        raise HTTPException(
            status_code=error_code,
            detail=proc_error or "Document processing failed.",
        )

    updated = db.get_document(doc_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' was not found.",
        )
    return _document_summary_response(updated)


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
