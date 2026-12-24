"""Automated SQLite, ChromaDB, and FastAPI integration tests.

Uses isolated temporary SQLite and ChromaDB directories plus controlled
deterministic mock embeddings so integration tests verify persistence,
Chroma-only vector storage, recovery via local re-embedding, and HTTP endpoints.
"""

from contextlib import closing
import io
import logging
from pathlib import Path
import shutil
import sqlite3

from fastapi.testclient import TestClient
import numpy as np
import pypdf
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

import db
import embeddings
import llm
from main import app
import queue_store
import search
from tests.fake_queue import FakeRedisStream, drain_queue
import vector_store


def _build_pdf_bytes(pages_text: list[str], password: str | None = None) -> bytes:
    """Create a real in-memory PDF fixture using pypdf."""
    writer = pypdf.PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font_dict = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
            )
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_deterministic_text(length: int) -> str:
    """Create deterministic, varied text of an exact length."""
    parts: list[str] = []
    idx = 0
    while sum(len(part) for part in parts) < length:
        parts.append(f"[chunk-seg-{idx:04d}]")
        idx += 1
    return "".join(parts)[:length]


def _mock_embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Produce deterministic 384-D normalized topic vectors for fast tests."""
    results: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        vec = np.zeros(embeddings.EMBEDDING_DIMENSION, dtype=np.float64)
        if any(word in lower for word in ("machine", "learning", "neural", "training")):
            vec[0] = 1.0
        elif any(word in lower for word in ("planet", "saturn", "solar", "rings", "astronomy")):
            vec[1] = 1.0
        else:
            vec[2 + (sum(ord(ch) for ch in text) % 50)] = 1.0
        vec = vec / np.linalg.norm(vec)
        results.append(vec.tolist())
    return results


@pytest.fixture()
def isolated_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    """Isolate SQLite, ChromaDB, and queue paths with deterministic mock embeddings."""
    test_db = tmp_path / "isolated_test.db"
    test_chroma = tmp_path / "isolated_chroma"
    fake_redis = FakeRedisStream()
    monkeypatch.setenv(db.DB_PATH_ENV_VAR, str(test_db))
    monkeypatch.setenv(vector_store.CHROMA_DIR_ENV_VAR, str(test_chroma))
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed_texts)
    monkeypatch.setattr(queue_store, "_get_client", lambda client=None: client or fake_redis)
    monkeypatch.setattr(
        llm,
        "generate_chat",
        lambda messages, temperature=0.0, timeout=None: llm.ChatResult(
            text="Fake summary response.", provider="ollama", model="qwen2.5:1.5b"
        ),
    )
    vector_store.reset_cache()
    try:
        yield test_db, test_chroma
    finally:
        vector_store.reset_cache()


def _drain() -> list[tuple[str, str]]:
    return drain_queue(queue_store._get_client())


def test_init_db_creates_tables_and_chroma_collection(
    isolated_db: tuple[Path, Path],
) -> None:
    test_db, test_chroma = isolated_db
    db.init_db(sync_vectors=True)

    with closing(sqlite3.connect(test_db)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        doc_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        chunk_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
        assert {"documents", "chunks"}.issubset(tables)
        assert {"pending_delete", "attempts", "raw_bytes"}.issubset(doc_cols)
        assert chunk_cols == {
            "doc_id",
            "chunk_index",
            "text",
            "start_char",
            "end_char",
            "chroma_indexed",
        }
        assert "embedding" not in chunk_cols
        assert "embedding_model" not in chunk_cols

    assert test_chroma.exists()
    assert vector_store.get_indexed_count() == 0


def test_init_db_is_idempotent_and_preserves_existing_documents(
    isolated_db: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_db
    db.init_db(sync_vectors=True)

    with TestClient(app) as client:
        r_create = client.post(
            "/documents",
            json={
                "title": "Saturn Planet Guide",
                "text": "Saturn has bright icy rings.",
            },
        )
        assert r_create.status_code == 202
        assert r_create.json()["status"] == "pending"
        doc_id = r_create.json()["doc_id"]
        assert _drain() == [(doc_id, "done")]

    original_doc = db.get_document(doc_id)
    assert original_doc is not None
    assert vector_store.get_indexed_count() == 1

    # Re-running init_db must preserve records, skip embedding generation, and avoid duplicates.
    def _no_embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
        raise AssertionError("init_db must not regenerate embeddings on existing documents")

    monkeypatch.setattr(embeddings, "embed_texts", _no_embed)
    db.init_db(sync_vectors=True)

    assert db.get_document(doc_id) == original_doc
    assert vector_store.get_indexed_count() == 1

    # Restore mock embedder for search query verification.
    monkeypatch.setattr(embeddings, "embed_texts", _mock_embed_texts)
    with TestClient(app) as client:
        r_search = client.post(
            "/search", json={"question": "Which planet has rings?", "k": 3}
        )
        assert r_search.status_code == 200
        assert r_search.json()["results"][0]["doc_id"] == doc_id


def test_chroma_directory_loss_rebuilds_by_reembedding_sqlite_text(
    isolated_db: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, test_chroma = isolated_db
    doc_text = "Machine learning models learn patterns from training data."

    with TestClient(app) as client:
        r1 = client.post(
            "/documents",
            json={"title": "ML Guide", "text": doc_text},
        )
        assert r1.status_code == 202
        doc_id = r1.json()["doc_id"]
        assert _drain() == [(doc_id, "done")]
        assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}

    # Delete the ChromaDB folder completely while SQLite canonical text remains intact.
    vector_store.reset_cache()
    shutil.rmtree(test_chroma)
    assert not test_chroma.exists()

    embedded_inputs: list[list[str]] = []

    def _recording_embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
        embedded_inputs.append(list(texts))
        return _mock_embed_texts(texts, batch_size=batch_size)

    monkeypatch.setattr(embeddings, "embed_texts", _recording_embed)
    rebuilt = db.sync_vector_index()
    assert rebuilt == 1
    assert embedded_inputs == [[doc_text]]
    assert vector_store.get_indexed_ids() == {f"{doc_id}:0"}
    assert db.get_document(doc_id) is not None

    # A subsequent sync when ChromaDB is already consistent must NOT re-embed.
    assert db.sync_vector_index() == 0
    assert len(embedded_inputs) == 1


def test_failed_chroma_indexing_preserves_sqlite_and_recovers_on_retry(
    isolated_db: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db, _ = isolated_db
    original_upsert = vector_store.upsert_chunks

    with TestClient(app) as client:
        def _failing_upsert(*args: object, **kwargs: object) -> int:
            raise vector_store.VectorStoreError("Simulated ChromaDB outage")

        monkeypatch.setattr(vector_store, "upsert_chunks", _failing_upsert)

        r_create = client.post(
            "/documents",
            json={
                "title": "Resilient ML Doc",
                "text": "Machine learning survives vector outage.",
            },
        )
        assert r_create.status_code == 202
        saved_id = r_create.json()["doc_id"]

        # Worker attempt 1 fails transiently -> stays pending, unacked, attempts=1.
        assert _drain() == [(saved_id, "retry")]
        doc = client.get(f"/documents/{saved_id}").json()
        assert doc["status"] == "pending"
        assert doc["attempts"] == 1
        assert db.count_pending_vector_index() == 1
        assert vector_store.get_indexed_count() == 0

        # Ordinary search must NOT process/embed unindexed pending uploads.
        assert (
            client.post("/search", json={"question": "machine learning", "k": 3}).json()
            == {"results": []}
        )

        # Restore ChromaDB availability: worker retry indexes & completes cleanly.
        monkeypatch.setattr(vector_store, "upsert_chunks", original_upsert)
        assert _drain() == [(saved_id, "done")]
        r_search_ok = client.post(
            "/search", json={"question": "machine learning", "k": 3}
        )
        assert r_search_ok.status_code == 200
        results = r_search_ok.json()["results"]
        assert len(results) == 1
        assert results[0]["doc_id"] == saved_id
        assert db.count_pending_vector_index() == 0


def test_failed_chunk_insertion_rolls_back_new_document(
    isolated_db: tuple[Path, Path],
) -> None:
    db.init_db()

    bad_chunks = [
        {"chunk_index": 0, "text": "ok", "start_char": 0, "end_char": 2},
        {"chunk_index": 0, "text": "duplicate", "start_char": 0, "end_char": 9},
    ]

    with pytest.raises(sqlite3.IntegrityError):
        db.save_document(
            doc_id="atomic-fail-doc",
            title="Should Roll Back",
            text="ok duplicate",
            chunks=bad_chunks,
        )

    assert db.get_document("atomic-fail-doc") is None
    assert db.list_documents() == []
    assert db.get_document_chunks("atomic-fail-doc") == []


def test_foreign_key_enforcement_prevents_orphaned_chunks(
    isolated_db: tuple[Path, Path],
) -> None:
    db.init_db()

    with pytest.raises(sqlite3.IntegrityError):
        with db._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO chunks (doc_id, chunk_index, text, start_char, end_char)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("nonexistent-parent-id", 0, "orphan chunk", 0, 12),
            )


def test_json_txt_md_pdf_and_filtered_search_via_chromadb(
    isolated_db: tuple[Path, Path],
) -> None:
    test_db, _ = isolated_db
    json_text = _build_deterministic_text(2500)
    txt_text = "Machine learning models learn patterns from training data."
    md_text = "# Astronomy\n\nSaturn is a gas giant planet famous for its rings."
    pdf_bytes = _build_pdf_bytes(["PDF Page 1 text.", "PDF Page 2 text."])

    with TestClient(app) as client:
        r_json = client.post("/documents", json={"title": "JSON 2500", "text": json_text})
        assert r_json.status_code == 202
        json_id = r_json.json()["doc_id"]

        r_txt = client.post(
            "/documents/upload",
            files={"file": ("ml_notes.txt", txt_text.encode("utf-8"), "text/plain")},
        )
        assert r_txt.status_code == 202
        assert "character_count" not in r_txt.json()
        txt_id = r_txt.json()["doc_id"]

        r_md = client.post(
            "/documents/upload",
            files={"file": ("space.md", md_text.encode("utf-8"), "text/markdown")},
        )
        assert r_md.status_code == 202
        md_id = r_md.json()["doc_id"]

        r_pdf = client.post(
            "/documents/upload",
            files={"file": ("multi.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 202
        pdf_id = r_pdf.json()["doc_id"]

        outcomes = dict(_drain())
        assert outcomes == {
            json_id: "done",
            txt_id: "done",
            md_id: "done",
            pdf_id: "done",
        }

        c_json = client.get(f"/documents/{json_id}/chunks")
        assert c_json.status_code == 200
        assert [c["start_char"] for c in c_json.json()] == [0, 800, 1600]
        assert "embedding" not in c_json.json()[0]
        assert "embedding" not in client.get(f"/documents/{txt_id}").json()

        # Global search
        s_ml = client.post(
            "/search", json={"question": "How does machine learning work?", "k": 2}
        )
        assert s_ml.status_code == 200
        ml_results = s_ml.json()["results"]
        assert len(ml_results) == 2
        assert ml_results[0]["doc_id"] == txt_id
        assert ml_results[0]["title"] == "ml_notes.txt"
        assert "embedding" not in ml_results[0]

        # Filtered search: only returns chunks from md_id even when asking about ML
        s_filtered = client.post(
            "/search",
            json={
                "question": "How does machine learning work?",
                "k": 3,
                "doc_id": md_id,
            },
        )
        assert s_filtered.status_code == 200
        filtered_results = s_filtered.json()["results"]
        assert len(filtered_results) == 1
        assert filtered_results[0]["doc_id"] == md_id

        # Filtered search for document with no chunks returns empty list
        r_empty = client.post("/documents", json={"title": "Empty", "text": ""})
        empty_id = r_empty.json()["doc_id"]
        assert _drain() == [(empty_id, "failed")]
        s_empty = client.post(
            "/search",
            json={"question": "anything", "k": 3, "doc_id": empty_id},
        )
        assert s_empty.status_code == 200
        assert s_empty.json() == {"results": []}

        assert client.get(f"/documents/{pdf_id}/chunks").status_code == 200

    with closing(sqlite3.connect(test_db)) as conn:
        rows = conn.execute(
            "SELECT doc_id, chunk_index, chroma_indexed FROM chunks"
        ).fetchall()
        assert len(rows) == 6
        expected_ids = set()
        for doc_id_row, chunk_idx, chroma_indexed in rows:
            assert chroma_indexed == 1
            expected_ids.add(f"{doc_id_row}:{chunk_idx}")
        assert vector_store.get_indexed_ids() == expected_ids


def test_failed_embedding_generation_retries_then_fails_without_indexing(
    isolated_db: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        def _boom(texts: list[str], batch_size: int = 32) -> list[list[float]]:
            raise embeddings.EmbeddingError("Simulated model failure")

        monkeypatch.setattr(embeddings, "embed_texts", _boom)

        r_json = client.post(
            "/documents", json={"title": "Should Fail Worker", "text": "Hello world"}
        )
        assert r_json.status_code == 202
        json_id = r_json.json()["doc_id"]

        r_up = client.post(
            "/documents/upload",
            files={"file": ("fail.txt", b"Hello upload", "text/plain")},
        )
        assert r_up.status_code == 202
        up_id = r_up.json()["doc_id"]

        # Exhaust 3 attempts per doc in worker -> terminal failed, zero Chroma vectors.
        for _ in range(3):
            _drain()
        assert client.get(f"/documents/{json_id}").json()["status"] == "failed"
        assert client.get(f"/documents/{json_id}").json()["attempts"] == 3
        assert client.get(f"/documents/{up_id}").json()["status"] == "failed"
        assert client.get(f"/documents/{up_id}").json()["attempts"] == 3
        assert vector_store.get_indexed_count() == 0


def test_empty_json_document_search_validation_and_rejected_uploads(
    isolated_db: tuple[Path, Path],
) -> None:
    blank_pdf = _build_pdf_bytes([""])
    encrypted_pdf = _build_pdf_bytes(["Secret"], password="pw")

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        r_empty = client.post("/documents", json={"title": "Empty", "text": ""})
        assert r_empty.status_code == 202
        empty_id = r_empty.json()["doc_id"]
        assert _drain() == [(empty_id, "failed")]
        assert client.get(f"/documents/{empty_id}/chunks").json() == []
        assert client.get("/documents/nonexistent-doc-id/chunks").status_code == 404

        assert client.post("/search", json={"question": "", "k": 3}).status_code == 422
        assert client.post("/search", json={"question": "   ", "k": 3}).status_code == 422
        assert client.post("/search", json={"question": "valid", "k": 0}).status_code == 422
        assert client.post("/search", json={"question": "valid", "k": -2}).status_code == 422
        assert client.post("/search", json={"question": "valid", "k": 101}).status_code == 422
        assert (
            client.post(
                "/search", json={"question": "valid", "k": 3, "doc_id": "   "}
            ).status_code
            == 422
        )

        # Fast API-level rejections remain synchronous.
        assert (
            client.post(
                "/documents/upload",
                files={"file": ("empty.txt", b"", "text/plain")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/documents/upload",
                files={"file": ("image.jpg", b"jpg", "image/jpeg")},
            ).status_code
            == 415
        )
        assert (
            client.post(
                "/documents/upload",
                files={"file": ("over.txt", b"X" * (5 * 1024 * 1024 + 1), "text/plain")},
            ).status_code
            == 413
        )
        assert (
            client.post(
                "/documents/upload",
                files={"file": ("exact.txt", b"X" * (5 * 1024 * 1024), "text/plain")},
            ).status_code
            == 202
        )

        # Async extraction failures are accepted as pending and fail permanently in worker.
        bad_uploads = [
            ("bad_utf8.txt", b"\xff\xfe", "text/plain", "utf-8"),
            ("blank.pdf", blank_pdf, "application/pdf", "no text"),
            ("enc.pdf", encrypted_pdf, "application/pdf", "encrypted"),
            ("bad.pdf", b"%PDF-1.4 corrupt", "application/pdf", "unable to read pdf"),
        ]
        bad_ids: list[tuple[str, str]] = []
        for fname, payload, mime, expected_err in bad_uploads:
            resp = client.post(
                "/documents/upload",
                files={"file": (fname, payload, mime)},
            )
            assert resp.status_code == 202
            assert resp.json()["status"] == "pending"
            bad_ids.append((resp.json()["doc_id"], expected_err))

        _drain()
        for bad_id, expected_err in bad_ids:
            fetched = client.get(f"/documents/{bad_id}").json()
            assert fetched["status"] == "failed"
            assert fetched["attempts"] == 1
            assert expected_err in fetched["processing_error"].lower()


def test_search_unexpected_error_is_logged_without_leaking_details(
    isolated_db: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _unexpected_failure(*args: object, **kwargs: object) -> list[dict[str, object]]:
        raise RuntimeError("internal secret db detail")

    monkeypatch.setattr(search, "search", _unexpected_failure)

    with TestClient(app) as client:
        with caplog.at_level(logging.ERROR, logger="main"):
            response = client.post(
                "/search", json={"question": "private user query", "k": 3}
            )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Semantic search failed due to an internal indexing error."
    }
    assert "internal secret db detail" not in response.text
    assert "Traceback" not in response.text

    error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
    assert len(error_records) == 1
    assert error_records[0].exc_info is not None
    assert "internal secret db detail" in caplog.text
    assert "private user query" not in caplog.text


def test_incompatible_legacy_sqlite_schema_fails_safely_without_data_loss(
    isolated_db: tuple[Path, Path],
) -> None:
    test_db, _ = isolated_db
    with closing(sqlite3.connect(test_db)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE chunks (
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    embedding TEXT,
                    embedding_model TEXT,
                    PRIMARY KEY (doc_id, chunk_index)
                )
                """
            )
            conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                ("old-1", "Old Doc", None, "Keep legacy text intact.", "2026-12-08T00:00:00+00:00"),
            )

    with pytest.raises(db.SchemaCompatibilityError, match="Existing data was not modified"):
        db.init_db()

    # Confirm the legacy record was never altered or deleted.
    with closing(sqlite3.connect(test_db)) as conn:
        row = conn.execute("SELECT id, text FROM documents WHERE id = 'old-1'").fetchone()
    assert row == ("old-1", "Keep legacy text intact.")
